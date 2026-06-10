package io.github.lukacs.watchdrift

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Bundle
import android.view.View
import android.widget.ImageView
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.material.floatingactionbutton.FloatingActionButton
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var statusText: TextView
    private lateinit var shutter: FloatingActionButton
    private lateinit var analyzingOverlay: View
    private lateinit var capturedPreview: ImageView
    private lateinit var scanOverlay: AnalysisOverlayView
    private lateinit var store: MeasurementStore
    private lateinit var workers: ExecutorService
    private var imageCapture: ImageCapture? = null
    private var busy = false

    /** Token of the running analysis; bumping it discards that run. */
    @Volatile private var analysisToken = 0

    private val backCanceller = object : androidx.activity.OnBackPressedCallback(false) {
        override fun handleOnBackPressed() {
            cancelAnalysis()
        }
    }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, R.string.camera_needed, Toast.LENGTH_LONG).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, "OpenCV failed to load", Toast.LENGTH_LONG).show()
            finish(); return
        }
        store = MeasurementStore(this)
        workers = Executors.newSingleThreadExecutor()
        previewView = findViewById(R.id.previewView)
        statusText = findViewById(R.id.statusText)
        shutter = findViewById(R.id.shutterButton)
        analyzingOverlay = findViewById(R.id.analyzingOverlay)
        capturedPreview = findViewById(R.id.capturedPreview)
        scanOverlay = findViewById(R.id.scanOverlay)
        shutter.setOnClickListener { capture() }
        findViewById<View>(R.id.historyButton).setOnClickListener {
            startActivity(Intent(this, HistoryActivity::class.java))
        }
        findViewById<View>(R.id.cancelButton).setOnClickListener { cancelAnalysis() }
        onBackPressedDispatcher.addCallback(this, backCanceller)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED) startCamera()
        else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    override fun onResume() {
        super.onResume()
        updateStatus()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::workers.isInitialized) workers.shutdown()
    }

    private fun updateStatus() {
        val all = store.load()
        val drift = store.driftStats(all)
        statusText.text = when {
            all.isEmpty() -> getString(R.string.no_measurements)
            drift == null -> getString(R.string.last_offset, formatOffset(all.last().offsetSeconds))
            else -> getString(
                R.string.status_drift,
                formatOffset(all.last().offsetSeconds),
                drift.secondsPerDay, drift.spanDays, drift.n
            )
        }
    }

    private fun setBusy(b: Boolean) {
        busy = b
        shutter.isEnabled = !b
        analyzingOverlay.visibility = if (b) View.VISIBLE else View.GONE
        backCanceller.isEnabled = b
        if (b) {
            capturedPreview.setImageDrawable(null)
            scanOverlay.bitmapW = 0; scanOverlay.bitmapH = 0
            scanOverlay.statusText = getString(R.string.scan_capturing)
            scanOverlay.restart()
        }
    }

    /** Discard the in-flight analysis (Back or the Discard button). */
    private fun cancelAnalysis() {
        if (!busy) return
        analysisToken++
        setBusy(false)
        Toast.makeText(this, R.string.capture_discarded, Toast.LENGTH_SHORT).show()
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                .build()
            provider.unbindAll()
            provider.bindToLifecycle(
                this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun capture() {
        val ic = imageCapture ?: return
        if (busy) return
        setBusy(true)
        val epoch = System.currentTimeMillis()
        ic.takePicture(
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val bytes = ByteArray(image.planes[0].buffer.remaining())
                    image.planes[0].buffer.get(bytes)
                    val rotation = image.imageInfo.rotationDegrees
                    image.close()
                    workers.execute { analyze(bytes, rotation, epoch) }
                }

                override fun onError(exception: ImageCaptureException) {
                    setBusy(false)
                    Toast.makeText(this@MainActivity,
                                   exception.message ?: "capture failed",
                                   Toast.LENGTH_LONG).show()
                }
            })
    }

    private fun analyze(jpeg: ByteArray, rotationDegrees: Int, epoch: Long) {
        val token = analysisToken
        // every frame is kept for offline tuning/annotation (fetch via adb)
        val captureFile = File(store.capturesDir, "$epoch.jpg")
        try {
            captureFile.writeBytes(jpeg)
        } catch (e: Exception) { /* non-fatal */ }
        val bmp = decodeScaled(jpeg, 2400, rotationDegrees)
        // freeze the captured frame on screen so blur/glare is visible
        runOnUiThread {
            if (token == analysisToken && busy) {
                capturedPreview.setImageBitmap(bmp)
                scanOverlay.bitmapW = bmp.width
                scanOverlay.bitmapH = bmp.height
                scanOverlay.statusText = getString(R.string.scan_locating)
            }
        }
        val result = try {
            WatchReader.analyze(bmp, store.minutePhase) { ell ->
                runOnUiThread {
                    if (token == analysisToken && busy) {
                        scanOverlay.dial = ell
                        scanOverlay.statusText = getString(R.string.scan_reading)
                    }
                }
            }
        } catch (e: Exception) {
            null
        }
        if (token != analysisToken) return   // user discarded this capture
        store.appendRaw(JSONObject().apply {
            put("epochMillis", epoch)
            put("file", captureFile.name)
            put("rotation", rotationDegrees)
            val r = result?.reading
            if (r == null) put("error", "no_dial")
            else {
                put("h", r.h); put("m", r.m); put("s", r.s)
                put("amDeg", r.amDeg); put("ahDeg", r.ahDeg)
                put("secDeg", r.secDeg ?: JSONObject.NULL)
                put("ncc", r.ncc); put("margin", r.orientMargin)
                put("resid", r.residDeg)
                put("logoAgree", r.logoAgree); put("secFound", r.secFound)
                put("ambiguous", r.ambiguous); put("overlap", r.overlap)
                put("minutePhase", store.minutePhase)
            }
        })
        runOnUiThread {
            if (token != analysisToken) return@runOnUiThread
            setBusy(false)
            updateStatus()
            if (result == null) {
                Toast.makeText(this, R.string.no_dial, Toast.LENGTH_LONG).show()
            } else {
                showResult(result, epoch)
            }
        }
    }

    private fun decodeScaled(jpeg: ByteArray, maxDim: Int, rotationDegrees: Int): Bitmap {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, opts)
        var sample = 1
        while (maxOf(opts.outWidth, opts.outHeight) / (sample * 2) >= maxDim) sample *= 2
        val opts2 = BitmapFactory.Options().apply { inSampleSize = sample }
        var bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, opts2)
        if (rotationDegrees != 0) {
            val m = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        }
        return bmp
    }

    private fun fmtWatch(sec: Double): String {
        val w = sec.mod(12 * 3600.0)
        return String.format(Locale.US, "%d:%02d:%04.1f",
                             (w / 3600).toInt(), ((w % 3600) / 60).toInt(), w % 60)
    }

    /**
     * Result dialog. Dial orientation can occasionally be misread by one
     * marker (exactly +-1h05m05s), so the dialog offers the reading and its
     * two marker-neighbours; the one matching the offset history is
     * preselected. The user picks whichever matches the watch.
     */
    private fun showResult(result: WatchReader.Result, epoch: Long) {
        val reading = result.reading
        val snapped = store.snapReading(reading, epoch)
        val view = layoutInflater.inflate(R.layout.dialog_result, null)
        val tf = SimpleDateFormat("HH:mm:ss", Locale.US)
        view.findViewById<TextView>(R.id.phoneTime).text = tf.format(Date(epoch))

        val group = view.findViewById<RadioGroup>(R.id.candidateGroup)
        val offsetText = view.findViewById<TextView>(R.id.offsetText)
        // candidates: snapped reading and +-1 marker around it
        val candidates = listOf(snapped, snapped - 3905.0, snapped + 3905.0)
            .map { it.mod(12 * 3600.0) }
        var chosen = candidates[0]
        fun measureFor(t: Double) = store.measurementFor(reading, epoch, t)
        for ((i, cand) in candidates.withIndex()) {
            val rb = RadioButton(this)
            rb.id = View.generateViewId()
            rb.text = getString(
                if (i == 0) R.string.candidate_main else R.string.candidate_alt,
                fmtWatch(cand))
            rb.textSize = if (i == 0) 18f else 14f
            group.addView(rb)
            rb.setOnCheckedChangeListener { _, checked ->
                if (checked) {
                    chosen = cand
                    offsetText.text = formatOffset(measureFor(cand).offsetSeconds)
                }
            }
            if (i == 0) rb.isChecked = true
        }
        offsetText.text = formatOffset(measureFor(chosen).offsetSeconds)

        val quality = StringBuilder()
        if (!reading.confident) quality.append(getString(R.string.low_confidence))
        if (reading.overlap || reading.ambiguous)
            quality.append(' ').append(getString(R.string.hands_overlap_hint))
        view.findViewById<TextView>(R.id.qualityText).text = quality.toString().trim()
        result.preview?.let {
            view.findViewById<ImageView>(R.id.rectifiedImage).setImageBitmap(it)
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.result_title)
            .setView(view)
            .setPositiveButton(R.string.save) { _, _ ->
                store.append(measureFor(chosen))
                // calibrate the minute phase once per SAVED confident reading
                if (reading.secFound && reading.confident)
                    store.updateMinutePhase(reading.amDeg, reading.s)
                updateStatus()
            }
            .setNegativeButton(R.string.discard, null)
            .show()
    }
}
