package io.github.lukacs.watchdrift

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc

/** Android-facing wrapper around the pure-OpenCV [WatchCore] pipeline. */
object WatchReader {

    class Result(val reading: WatchCore.Reading, val preview: Bitmap?)

    fun analyze(bitmap: Bitmap, minutePhase: Double,
                onDial: ((DoubleArray) -> Unit)? = null): Result? {
        val rgba = Mat()
        Utils.bitmapToMat(bitmap, rgba)
        val img = Mat()
        Imgproc.cvtColor(rgba, img, Imgproc.COLOR_RGBA2RGB)
        rgba.release()
        try {
            val reading = WatchCore.analyzeMat(img, minutePhase, onDial) ?: return null
            val preview = reading.rectified?.let { m ->
                try {
                    val bmp = Bitmap.createBitmap(m.cols(), m.rows(),
                                                  Bitmap.Config.ARGB_8888)
                    Utils.matToBitmap(m, bmp)
                    bmp
                } catch (e: Exception) {
                    null
                } finally {
                    m.release()
                }
            }
            return Result(reading, preview)
        } finally {
            img.release()
        }
    }
}
