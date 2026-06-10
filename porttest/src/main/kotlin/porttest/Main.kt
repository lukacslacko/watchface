package porttest

import io.github.lukacs.watchdrift.WatchCore
import org.opencv.core.Mat
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File

fun main(args: Array<String>) {
    nu.pattern.OpenCV.loadLocally()
    val minutePhase = args.firstOrNull { it.startsWith("--phase=") }
        ?.substringAfter('=')?.toDouble() ?: 0.55
    val paths = args.filter { !it.startsWith("--") }
    for (p in paths) {
        val name = File(p).nameWithoutExtension
        val bgr = Imgcodecs.imread(p)
        if (bgr.empty()) { println("$name  READ FAIL"); continue }
        val rgb = Mat()
        Imgproc.cvtColor(bgr, rgb, Imgproc.COLOR_BGR2RGB)
        bgr.release()
        val r = try {
            WatchCore.analyzeMat(rgb, minutePhase)
        } catch (e: Exception) {
            println("$name  EXC ${e}"); rgb.release(); continue
        }
        rgb.release()
        if (r == null) { println("$name  NO DIAL"); continue }
        r.rectified?.release()
        // phone time of day: epoch-millis filename (app captures) or
        // yyyyMMdd_HHmmss (old photo set)
        val phone: Double
        if (name.all { it.isDigit() }) {
            val cal = java.util.Calendar.getInstance()
            cal.timeInMillis = name.toLong()
            phone = cal.get(java.util.Calendar.HOUR_OF_DAY) * 3600.0 +
                cal.get(java.util.Calendar.MINUTE) * 60.0 +
                cal.get(java.util.Calendar.SECOND).toDouble()
        } else {
            val hh = name.substring(9, 11).toInt()
            val mm = name.substring(11, 13).toInt()
            val ss = name.substring(13, 15).toInt()
            phone = hh * 3600.0 + mm * 60 + ss
        }
        var off = (r.watchSeconds - phone).mod(12 * 3600.0)
        if (off >= 6 * 3600) off -= 12 * 3600.0
        println(String.format(
            "%s  watch=%02d:%02d:%04.1f  off=%+8.1fs  [%s] ncc=%.2f margin=%.2f resid=%.2f%s%s",
            name, r.h, r.m, r.s, off, if (r.confident) "ok " else "LOW",
            r.ncc, r.orientMargin, r.residDeg,
            if (r.ambiguous) " AMB" else "", if (r.overlap) " OVL" else ""))
    }
}
