package io.github.lukacs.watchdrift

import android.content.Context
import org.json.JSONObject
import java.io.File
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.math.sin

/**
 * One recorded measurement: when (phone epoch), what the watch displayed,
 * and the offset watch-minus-phone, wrapped to [-6h, 6h) mod 12h.
 */
data class Measurement(
    val epochMillis: Long,
    val watchH: Int, val watchM: Int, val watchS: Double,
    val offsetSeconds: Double,
    val ncc: Double, val residDeg: Double, val confident: Boolean,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("epochMillis", epochMillis)
        put("watchH", watchH); put("watchM", watchM); put("watchS", watchS)
        put("offsetSeconds", offsetSeconds)
        put("ncc", ncc); put("residDeg", residDeg); put("confident", confident)
    }

    companion object {
        fun fromJson(o: JSONObject) = Measurement(
            o.getLong("epochMillis"),
            o.getInt("watchH"), o.getInt("watchM"), o.getDouble("watchS"),
            o.getDouble("offsetSeconds"),
            o.optDouble("ncc", 0.0), o.optDouble("residDeg", 0.0),
            o.optBoolean("confident", true),
        )
    }
}

/** Append-only JSONL store + drift statistics + watch calibration state.
 *  Lives in the external files dir so `adb pull` can fetch it for tuning. */
class MeasurementStore(context: Context) {

    val baseDir: File = context.getExternalFilesDir(null) ?: context.filesDir
    val capturesDir: File = File(baseDir, "captures").apply { mkdirs() }
    private val file = File(baseDir, "measurements.jsonl")
    private val rawLog = File(baseDir, "rawlog.jsonl")
    private val prefs = context.getSharedPreferences("watchdrift", Context.MODE_PRIVATE)

    init {
        // migrate from the old internal location
        val old = File(context.filesDir, "measurements.jsonl")
        if (!file.exists() && old.exists()) old.copyTo(file)
    }

    /** Log every analysis (raw reading or failure) for offline tuning. */
    fun appendRaw(obj: JSONObject) {
        try {
            rawLog.appendText(obj.toString() + "\n")
        } catch (e: Exception) { /* non-fatal */ }
    }

    fun load(): List<Measurement> {
        if (!file.exists()) return emptyList()
        return file.readLines().mapNotNull { line ->
            try {
                Measurement.fromJson(JSONObject(line))
            } catch (e: Exception) {
                null
            }
        }
    }

    fun append(m: Measurement) {
        file.appendText(m.toJson().toString() + "\n")
    }

    fun deleteLast() {
        val lines = file.takeIf { it.exists() }?.readLines() ?: return
        if (lines.isEmpty()) return
        file.writeText(lines.dropLast(1).joinToString("") { it + "\n" })
    }

    fun clearAll() {
        if (file.exists()) file.delete()
    }

    fun exportText(): String = if (file.exists()) file.readText() else ""

    // -- minute-hand phase calibration (how the watch was set) -------------

    /** Rolling circular mean of frac(minuteHandPos - s/60), persisted.
     *  Calibrated default 0.85; the EMA only nudges it (single samples are
     *  noisy, +-0.25 min) and outliers are rejected, so one bad reading can
     *  never flip the minute rounding. */
    var minutePhase: Double
        get() = prefs.getFloat("minutePhase3", 0.85f).toDouble()
        private set(v) { prefs.edit().putFloat("minutePhase3", v.toFloat()).apply() }

    fun updateMinutePhase(amDeg: Double, sSec: Double) {
        val frac = ((amDeg / 6.0 - sSec / 60.0) % 1.0 + 1.0) % 1.0
        val old = minutePhase
        // circular distance; skip outliers (> 0.25 min from current estimate)
        var dd = (frac - old).mod(1.0)
        if (dd > 0.5) dd -= 1.0
        if (kotlin.math.abs(dd) > 0.25) return
        val w = 0.1
        val x = (1 - w) * cos(old * 2 * PI) + w * cos(frac * 2 * PI)
        val y = (1 - w) * sin(old * 2 * PI) + w * sin(frac * 2 * PI)
        var mean = atan2(y, x) / (2 * PI)
        if (mean < 0) mean += 1.0
        minutePhase = mean
    }

    /** Seconds of day shown by the phone at the given epoch. */
    private fun phoneSecondsOfDay(epochMillis: Long): Double {
        val cal = java.util.Calendar.getInstance().apply { timeInMillis = epochMillis }
        return cal.get(java.util.Calendar.HOUR_OF_DAY) * 3600.0 +
            cal.get(java.util.Calendar.MINUTE) * 60.0 +
            cal.get(java.util.Calendar.SECOND) + cal.get(java.util.Calendar.MILLISECOND) / 1000.0
    }

    private fun wrapOffset(watchSec: Double, phoneSec: Double): Double {
        var off = (watchSec - phoneSec).mod(12 * 3600.0)
        if (off >= 6 * 3600.0) off -= 12 * 3600.0
        return off
    }

    /** Median offset of the recent confident history, or null. */
    fun recentReference(epochMillis: Long): Double? {
        val recent = load().filter {
            it.confident && epochMillis - it.epochMillis < 45L * 24 * 3600 * 1000
        }.takeLast(7)
        if (recent.isEmpty()) return null
        val sorted = recent.map { it.offsetSeconds }.sorted()
        return sorted[sorted.size / 2]
    }

    /**
     * Build a measurement from a watch time of day (seconds, mod 12h).
     * `markerShift` records how many 12th-of-a-dial rotations the user/auto
     * snap applied relative to the raw reading.
     */
    fun measurementFor(reading: WatchCore.Reading, epochMillis: Long,
                       watchSec: Double): Measurement {
        val w = watchSec.mod(12 * 3600.0)
        val h = (w / 3600).toInt()
        val m = ((w % 3600) / 60).toInt()
        val s = w % 60
        return Measurement(
            epochMillis, h, m, s, wrapOffset(w, phoneSecondsOfDay(epochMillis)),
            reading.ncc, reading.residDeg, reading.confident,
        )
    }

    /**
     * Snap a raw reading. Two ambiguities exist:
     *  - dial orientation can be off by whole markers (one 12th of the dial
     *    = exactly +-1h05m05s including the +-5s on the second hand);
     *  - the minute can be off by +-60s.
     * The watch is assumed to be set within a couple of minutes of the phone,
     * so the marker ambiguity is resolved against the PHONE time (a marker is
     * ~65 min -- unambiguous under that assumption). The minute ambiguity
     * needs finer-than-30s reference, so it is resolved against the recent
     * offset history when available, else against the phone.
     */
    fun snapReading(reading: WatchCore.Reading, epochMillis: Long): Double {
        val raw = reading.watchSeconds
        val phone = phoneSecondsOfDay(epochMillis)
        var bestK = 0; var bestD = Double.MAX_VALUE
        for (k in -2..2) {
            val d = kotlin.math.abs(wrapOffset(raw + k * 3905.0, phone))
            if (d < bestD - 1e-9 ||
                (d < bestD + 1e-9 && kotlin.math.abs(k) < kotlin.math.abs(bestK))) {
                bestD = d; bestK = k
            }
        }
        val t0 = raw + bestK * 3905.0
        val ref = recentReference(epochMillis) ?: 0.0
        var bestJ = 0; var bestE = Double.MAX_VALUE
        for (j in -2..2) {
            val e = kotlin.math.abs(wrapOffset(t0 + j * 60.0, phone) - ref)
            if (e < bestE - 1e-9 ||
                (e < bestE + 1e-9 && kotlin.math.abs(j) < kotlin.math.abs(bestJ))) {
                bestE = e; bestJ = j
            }
        }
        return (t0 + bestJ * 60.0).mod(12 * 3600.0)
    }

    // -- drift statistics ---------------------------------------------------

    data class Drift(val secondsPerDay: Double, val spanDays: Double, val n: Int)

    /** Least-squares drift rate over the confident measurements. */
    fun driftStats(all: List<Measurement> = load()): Drift? {
        val pts = all.filter { it.confident }
        if (pts.size < 2) return null
        val t0 = pts.first().epochMillis
        val xs = pts.map { (it.epochMillis - t0) / 86400000.0 }
        val ys = pts.map { it.offsetSeconds }
        val span = xs.last() - xs.first()
        if (span < 0.01) return null
        val mx = xs.average(); val my = ys.average()
        var num = 0.0; var den = 0.0
        for (i in xs.indices) {
            num += (xs[i] - mx) * (ys[i] - my)
            den += (xs[i] - mx) * (xs[i] - mx)
        }
        if (den == 0.0) return null
        return Drift(num / den, span, pts.size)
    }
}

fun formatOffset(off: Double): String {
    val sign = if (off >= 0) "+" else "−"
    val a = kotlin.math.abs(off)
    val h = (a / 3600).toInt(); val m = ((a % 3600) / 60).toInt(); val s = a % 60
    return when {
        h > 0 -> String.format("%s%dh %02dm %04.1fs", sign, h, m, s)
        m > 0 -> String.format("%s%dm %04.1fs", sign, m, s)
        else -> String.format("%s%.1fs", sign, s)
    }
}
