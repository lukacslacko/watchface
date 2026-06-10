package io.github.lukacs.watchdrift

import android.content.Intent
import android.os.Bundle
import android.view.Menu
import android.view.MenuItem
import android.widget.ArrayAdapter
import android.widget.ListView
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class HistoryActivity : AppCompatActivity() {

    private lateinit var store: MeasurementStore
    private lateinit var header: TextView
    private lateinit var list: ListView
    private lateinit var scatter: ScatterView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_history)
        store = MeasurementStore(this)
        header = findViewById(R.id.driftHeader)
        list = findViewById(R.id.measurementList)
        scatter = findViewById(R.id.scatterView)
        refresh()
    }

    private fun refresh() {
        val all = store.load()
        val drift = store.driftStats(all)
        scatter.measurements = all
        scatter.drift = drift
        header.text = when {
            all.isEmpty() -> getString(R.string.no_measurements)
            drift == null -> getString(R.string.need_more_for_drift)
            else -> getString(R.string.drift_summary, drift.secondsPerDay,
                              drift.spanDays, drift.n)
        }
        val df = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        val rows = all.asReversed().mapIndexed { i, m ->
            val idxFromEnd = all.size - 1 - i
            val prev = if (idxFromEnd > 0) all[idxFromEnd - 1] else null
            val delta = prev?.let {
                val days = (m.epochMillis - it.epochMillis) / 86400000.0
                if (days > 0.02)
                    String.format(Locale.US, "  (%+.1f s/d)",
                                  (m.offsetSeconds - it.offsetSeconds) / days)
                else ""
            } ?: ""
            val flag = if (m.confident) "" else " ⚠"
            "${df.format(Date(m.epochMillis))}$flag\n" +
                String.format(Locale.US, "watch %d:%02d:%04.1f   offset %s%s",
                              m.watchH, m.watchM, m.watchS,
                              formatOffset(m.offsetSeconds), delta)
        }
        list.adapter = ArrayAdapter(this, R.layout.item_measurement, R.id.itemText, rows)
    }

    override fun onCreateOptionsMenu(menu: Menu): Boolean {
        menu.add(0, 1, 0, R.string.export_share)
        menu.add(0, 2, 0, R.string.delete_last)
        menu.add(0, 3, 0, R.string.share_photo)
        menu.add(0, 4, 0, R.string.clear_all)
        menu.add(0, 5, 0, R.string.clear_captures)
        return true
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        when (item.itemId) {
            1 -> {
                val send = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_TEXT, store.exportText())
                }
                startActivity(Intent.createChooser(send, getString(R.string.export_share)))
            }
            2 -> AlertDialog.Builder(this)
                .setMessage(R.string.delete_last_confirm)
                .setPositiveButton(android.R.string.ok) { _, _ ->
                    store.deleteLast(); refresh()
                }
                .setNegativeButton(android.R.string.cancel, null)
                .show()
            3 -> {
                val photo = store.capturesDir.listFiles { f -> f.extension == "jpg" }
                    ?.maxByOrNull { it.name }
                if (photo == null) {
                    android.widget.Toast.makeText(this, R.string.no_photo_yet,
                                                  android.widget.Toast.LENGTH_SHORT).show()
                } else {
                    val uri = androidx.core.content.FileProvider.getUriForFile(
                        this, "$packageName.fileprovider", photo)
                    val send = Intent(Intent.ACTION_SEND).apply {
                        type = "image/jpeg"
                        putExtra(Intent.EXTRA_STREAM, uri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }
                    startActivity(Intent.createChooser(send, getString(R.string.share_photo)))
                }
            }
            4 -> AlertDialog.Builder(this)
                .setMessage(R.string.clear_all_confirm)
                .setPositiveButton(android.R.string.ok) { _, _ ->
                    store.clearAll(); refresh()
                }
                .setNegativeButton(android.R.string.cancel, null)
                .show()
            5 -> {
                val files = store.capturesDir.listFiles() ?: emptyArray()
                val mb = files.sumOf { it.length() } / 1e6
                AlertDialog.Builder(this)
                    .setMessage(getString(R.string.clear_captures_confirm, files.size, mb))
                    .setPositiveButton(android.R.string.ok) { _, _ ->
                        files.forEach { it.delete() }
                    }
                    .setNegativeButton(android.R.string.cancel, null)
                    .show()
            }
            else -> return super.onOptionsItemSelected(item)
        }
        return true
    }
}
