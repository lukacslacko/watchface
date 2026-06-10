package io.github.lukacs.watchdrift

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max

/** Offset-vs-time scatter plot with the least-squares drift line. */
class ScatterView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    var measurements: List<Measurement> = emptyList()
        set(value) { field = value; invalidate() }
    var drift: MeasurementStore.Drift? = null
        set(value) { field = value; invalidate() }

    private val axisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.GRAY; strokeWidth = 2f; textSize = 28f
    }
    private val gridPaint = Paint().apply { color = 0x22808080; strokeWidth = 1f }
    private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF3F51B5.toInt(); style = Paint.Style.FILL
    }
    private val lowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFB0BEC5.toInt(); style = Paint.Style.STROKE; strokeWidth = 3f
    }
    private val trendPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFE53935.toInt(); strokeWidth = 3f
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val pts = measurements
        if (pts.size < 2) {
            canvas.drawText(context.getString(R.string.scatter_empty),
                            24f, height / 2f, axisPaint)
            return
        }
        val left = 150f; val right = width - 24f
        val top = 24f; val bottom = height - 60f

        val t0 = pts.minOf { it.epochMillis }
        val t1 = max(pts.maxOf { it.epochMillis }, t0 + 1)
        val y0raw = pts.minOf { it.offsetSeconds }
        val y1raw = pts.maxOf { it.offsetSeconds }
        val pad = max((y1raw - y0raw) * 0.15, 2.0)
        val y0 = y0raw - pad; val y1 = y1raw + pad

        fun px(t: Long) = left + (right - left) * (t - t0).toFloat() / (t1 - t0).toFloat()
        fun py(v: Double) = (bottom - (bottom - top) * ((v - y0) / (y1 - y0))).toFloat()

        // y grid: ~4 lines on round values
        val span = y1 - y0
        val step = listOf(1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0,
                          1800.0, 3600.0).firstOrNull { span / it <= 6 } ?: 7200.0
        var gy = ceil(y0 / step) * step
        while (gy <= y1) {
            val yy = py(gy)
            canvas.drawLine(left, yy, right, yy, gridPaint)
            canvas.drawText(formatOffset(gy), 8f, yy + 9f, axisPaint)
            gy += step
        }
        // x labels: first and last date
        val df = SimpleDateFormat("MM-dd HH:mm", Locale.US)
        canvas.drawText(df.format(Date(t0)), left, height - 16f, axisPaint)
        val lbl = df.format(Date(t1))
        canvas.drawText(lbl, right - axisPaint.measureText(lbl), height - 16f, axisPaint)

        // axes
        canvas.drawLine(left, top, left, bottom, axisPaint)
        canvas.drawLine(left, bottom, right, bottom, axisPaint)

        // trend line over confident points
        drift?.let { dr ->
            val conf = pts.filter { it.confident }
            if (conf.size >= 2) {
                val ct0 = conf.first().epochMillis
                val mx = conf.map { (it.epochMillis - ct0) / 86400000.0 }.average()
                val my = conf.map { it.offsetSeconds }.average()
                fun yAt(t: Long) = my + dr.secondsPerDay * ((t - ct0) / 86400000.0 - mx)
                canvas.drawLine(px(t0), py(yAt(t0)), px(t1), py(yAt(t1)), trendPaint)
            }
        }

        for (m in pts) {
            val x = px(m.epochMillis); val y = py(m.offsetSeconds)
            if (m.confident) canvas.drawCircle(x, y, 9f, pointPaint)
            else canvas.drawCircle(x, y, 9f, lowPaint)
        }
    }
}
