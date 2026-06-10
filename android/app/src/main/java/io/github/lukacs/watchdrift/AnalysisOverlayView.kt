package io.github.lukacs.watchdrift

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import java.util.Random
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin

/**
 * Movie-style computer-vision overlay drawn on top of the frozen captured
 * photo while analysis runs: corner brackets, a sweeping scan line, blinking
 * "feature points" with link lines -- and once the detector reports the dial
 * ellipse (real data), a lock-on ring with tick marks and a rotating sweep.
 */
class AnalysisOverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    /** Dimensions of the bitmap shown underneath (fitCenter); 0 = unknown. */
    var bitmapW = 0
    var bitmapH = 0

    /** Detected dial [cx, cy, majorAxis, minorAxis, angleDeg] in bitmap coords. */
    @Volatile var dial: DoubleArray? = null

    var statusText: String = ""

    private var t0 = SystemClock.uptimeMillis()
    private var dotX = FloatArray(0)
    private var dotY = FloatArray(0)
    private var dotPhase = FloatArray(0)

    private val accent = Color.rgb(64, 255, 196)
    private val accent2 = Color.rgb(255, 64, 64)
    private val pBracket = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = accent; style = Paint.Style.STROKE; strokeWidth = 6f
    }
    private val pScan = Paint().apply { color = accent; alpha = 110; strokeWidth = 3f }
    private val pDot = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = accent }
    private val pLine = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = accent; alpha = 60; strokeWidth = 2f
    }
    private val pDial = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = accent2; style = Paint.Style.STROKE; strokeWidth = 5f
    }
    private val pText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = accent; textSize = 38f; isFakeBoldText = true
        setShadowLayer(6f, 0f, 0f, Color.BLACK)
    }

    /** Restart the animation for a fresh analysis. */
    fun restart() {
        t0 = SystemClock.uptimeMillis()
        dial = null
        val rnd = Random(t0)
        val n = 42
        dotX = FloatArray(n) { rnd.nextFloat() }
        dotY = FloatArray(n) { rnd.nextFloat() }
        dotPhase = FloatArray(n) { rnd.nextFloat() * 6.283f }
        postInvalidateOnAnimation()
    }

    private fun imageRect(): RectF {
        if (bitmapW <= 0 || bitmapH <= 0) return RectF(0f, 0f, width.toFloat(), height.toFloat())
        val s = min(width.toFloat() / bitmapW, height.toFloat() / bitmapH)
        val w = bitmapW * s; val h = bitmapH * s
        val dx = (width - w) / 2f; val dy = (height - h) / 2f
        return RectF(dx, dy, dx + w, dy + h)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (visibility != VISIBLE) return
        val t = (SystemClock.uptimeMillis() - t0).toFloat()
        val ir = imageRect()

        // corner brackets
        val bl = 0.09f * min(ir.width(), ir.height())
        val corners = arrayOf(
            floatArrayOf(ir.left, ir.top, 1f, 1f),
            floatArrayOf(ir.right, ir.top, -1f, 1f),
            floatArrayOf(ir.left, ir.bottom, 1f, -1f),
            floatArrayOf(ir.right, ir.bottom, -1f, -1f))
        for (cn in corners) {
            canvas.drawLine(cn[0], cn[1], cn[0] + cn[2] * bl, cn[1], pBracket)
            canvas.drawLine(cn[0], cn[1], cn[0], cn[1] + cn[3] * bl, pBracket)
        }

        // sweeping scan line (ping-pong)
        val period = 2400f
        var frac = (t % period) / period * 2f
        if (frac > 1f) frac = 2f - frac
        val sy = ir.top + frac * ir.height()
        canvas.drawLine(ir.left, sy, ir.right, sy, pScan)

        // blinking feature points + link lines
        val px = FloatArray(dotX.size); val py = FloatArray(dotX.size)
        for (i in dotX.indices) {
            px[i] = ir.left + dotX[i] * ir.width()
            py[i] = ir.top + dotY[i] * ir.height()
        }
        val linkMax = 0.18f * min(ir.width(), ir.height())
        for (i in dotX.indices) {
            for (j in i + 1 until min(dotX.size, i + 6)) {
                if (hypot(px[i] - px[j], py[i] - py[j]) < linkMax)
                    canvas.drawLine(px[i], py[i], px[j], py[j], pLine)
            }
        }
        for (i in dotX.indices) {
            val blink = (sin(t / 300.0 + dotPhase[i]) * 0.5 + 0.5).toFloat()
            pDot.alpha = (40 + 200 * blink).toInt()
            val r = 3f + 3f * blink
            canvas.drawCircle(px[i], py[i], r, pDot)
            canvas.drawLine(px[i] - r - 4, py[i], px[i] - r, py[i], pDot)
            canvas.drawLine(px[i] + r, py[i], px[i] + r + 4, py[i], pDot)
        }

        // real dial lock-on
        dial?.let { e ->
            val s = if (bitmapW > 0)
                min(width.toFloat() / bitmapW, height.toFloat() / bitmapH) else 1f
            val cx = ir.left + (e[0] * s).toFloat()
            val cy = ir.top + (e[1] * s).toFloat()
            val a = (e[2] * s / 2).toFloat()
            val b = (e[3] * s / 2).toFloat()
            canvas.save()
            canvas.rotate(e[4].toFloat(), cx, cy)
            canvas.drawOval(cx - a, cy - b, cx + a, cy + b, pDial)
            canvas.restore()
            // tick marks + rotating sweep on the mean circle
            val rr = (a + b) / 2f
            for (k in 0 until 12) {
                val th = k / 12.0 * 2 * Math.PI
                canvas.drawLine(
                    cx + (0.88f * rr * cos(th)).toFloat(), cy + (0.88f * rr * sin(th)).toFloat(),
                    cx + (rr * cos(th)).toFloat(), cy + (rr * sin(th)).toFloat(), pDial)
            }
            val sw = t / 1000.0 * 2 * Math.PI * 0.6
            pDial.alpha = 150
            canvas.drawLine(cx, cy,
                            cx + (0.85f * rr * cos(sw)).toFloat(),
                            cy + (0.85f * rr * sin(sw)).toFloat(), pDial)
            pDial.alpha = 255
            canvas.drawText("DIAL LOCK", cx - 90f, cy - rr - 16f, pText)
        }

        // status line with animated dots
        val dots = ".".repeat(1 + ((t / 400).toInt() % 3))
        canvas.drawText(statusText + dots, ir.left + 18f, ir.bottom - 24f, pText)

        postInvalidateOnAnimation()
    }
}
