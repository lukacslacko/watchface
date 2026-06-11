package io.github.lukacs.watchdrift

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.RotatedRect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Reads the time from a photo of a Mondaine SBB dial.
 *
 * Direct port of the validated Python prototype (prototype/{dial,ring,reader}.py).
 * Pipeline: find dial ellipse candidates -> verify/refine via the 12-marker
 * comb correlation -> rectify to a 512x512 canonical dial -> find the red
 * second hand, the center-connected hand component, dial orientation
 * (long/wide 12 marker, date window, red logo) -> solve h:m:s.
 *
 * Dial model facts (fractions of dial radius R):
 *  - 12 markers span r in [0.74, 0.94]; the 12 marker is longer (inward to
 *    ~0.60) and wider; the date window sits inward of the 3 marker.
 *  - red logo box at r ~ [0.26, 0.48], about 5 deg CCW of the 12 axis.
 *  - hour hand tip ~0.5R, minute ~0.85R, red second hand with lollipop tip.
 */
object WatchCore {

    const val CANON = 512
    const val R = CANON / 2 - 8          // 248
    const val DOWN = 1000.0
    const val NA = 720                   // polar angular bins
    const val NR = 300                   // polar radial bins
    const val RMAX = 1.12                // polar unwrap reaches RMAX * R
    // Red SBB box angle relative to the 12 axis (calibrated on annotated
    // captures; the box sits almost exactly at the 11-marker direction).
    const val LOGO_OFF_DEG = -30.0

    data class Ellipse(var cx: Double, var cy: Double,
                       var ma: Double, var mb: Double, var ang: Double)

    data class Reading(
        val h: Int, val m: Int, val s: Double,
        val amDeg: Double, val ahDeg: Double, val secDeg: Double?,
        val ncc: Double, val orientMargin: Double, val residDeg: Double,
        val logoAgree: Boolean, val secFound: Boolean,
        val ambiguous: Boolean, val overlap: Boolean,
        val rectified: Mat?,
    ) {
        val watchSeconds: Double get() = h * 3600.0 + m * 60.0 + s
        val confident: Boolean
            get() = ncc > 0.65 && residDeg < 6.0 && secFound &&
                    (logoAgree || orientMargin > 1.0)
    }

    /** Entry point. `img` is an upright RGB Mat containing the watch.
     *  `onDial` (optional) fires once the dial is located, with
     *  [cx, cy, majorAxis, minorAxis, angleDeg] in `img` pixel coords --
     *  used for live progress display. */
    fun analyzeMat(img: Mat, minutePhase: Double,
                   onDial: ((DoubleArray) -> Unit)? = null): Reading? {
        val loc = locateDial(img) ?: return null
        onDial?.invoke(doubleArrayOf(loc.ell.cx, loc.ell.cy, loc.ell.ma,
                                     loc.ell.mb, loc.ell.ang))
        return readTime(loc.rect, loc.phase, loc.ncc, minutePhase)
    }

    // ------------------------------------------------------------------
    // Stage 1: dial detection (port of dial.py + pipeline.py)
    // ------------------------------------------------------------------

    private fun redMask(rgb: Mat): Mat {
        val hsv = Mat()
        Imgproc.cvtColor(rgb, hsv, Imgproc.COLOR_RGB2HSV)
        val m1 = Mat(); val m2 = Mat()
        Core.inRange(hsv, Scalar(0.0, 70.0, 60.0), Scalar(14.0, 255.0, 255.0), m1)
        Core.inRange(hsv, Scalar(166.0, 70.0, 60.0), Scalar(180.0, 255.0, 255.0), m2)
        Core.bitwise_or(m1, m2, m1)
        hsv.release(); m2.release()
        return m1
    }

    private fun percentile(gray: Mat, pcts: DoubleArray): DoubleArray {
        val hist = IntArray(256)
        val buf = ByteArray(gray.rows() * gray.cols())
        gray.get(0, 0, buf)
        for (b in buf) hist[b.toInt() and 0xff]++
        val total = buf.size
        val out = DoubleArray(pcts.size)
        for ((k, p) in pcts.withIndex()) {
            val target = (p / 100.0 * total).toLong()
            var cum = 0L
            for (v in 0..255) {
                cum += hist[v]
                if (cum >= target) { out[k] = v.toDouble(); break }
            }
        }
        return out
    }

    private fun candidatesThreshold(gray: Mat): List<Ellipse> {
        val cands = ArrayList<Ellipse>()
        val ts = ArrayList<Double>()
        ts.addAll(percentile(gray, doubleArrayOf(97.0, 94.0, 90.0, 85.0, 80.0)).toList())
        for (t in doubleArrayOf(140.0, 160.0, 180.0, 200.0)) ts.add(t)
        val kClose = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(15.0, 15.0))
        val kOpen = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(9.0, 9.0))
        val areaMin = 0.01 * gray.rows() * gray.cols()
        for (t in ts) {
            val bw = Mat()
            Imgproc.threshold(gray, bw, t, 255.0, Imgproc.THRESH_BINARY)
            Imgproc.morphologyEx(bw, bw, Imgproc.MORPH_CLOSE, kClose)
            Imgproc.morphologyEx(bw, bw, Imgproc.MORPH_OPEN, kOpen)
            val contours = ArrayList<MatOfPoint>()
            Imgproc.findContours(bw, contours, Mat(), Imgproc.RETR_EXTERNAL,
                                 Imgproc.CHAIN_APPROX_NONE)
            for (c in contours) {
                val area = Imgproc.contourArea(c)
                if (area < areaMin || c.rows() < 20) { c.release(); continue }
                val c2f = MatOfPoint2f(*c.toArray())
                val rr = Imgproc.fitEllipse(c2f)
                c2f.release(); c.release()
                val ma = rr.size.width; val mb = rr.size.height
                if (min(ma, mb) <= 0 || max(ma, mb) / min(ma, mb) > 2.2) continue
                val fill = area / (Math.PI * ma * mb / 4.0)
                if (fill < 0.80 || fill > 1.20) continue
                cands.add(Ellipse(rr.center.x, rr.center.y, ma, mb, rr.angle))
            }
            bw.release()
        }
        return cands
    }

    private fun candidatesHough(gray: Mat): List<Ellipse> {
        val out = ArrayList<Ellipse>()
        val blur = Mat()
        Imgproc.medianBlur(gray, blur, 5)
        val circles = Mat()
        val minDim = min(gray.rows(), gray.cols()).toDouble()
        Imgproc.HoughCircles(blur, circles, Imgproc.HOUGH_GRADIENT, 1.5,
                             max(gray.rows(), gray.cols()) / 4.0, 120.0, 60.0,
                             (0.10 * minDim).toInt(), (0.60 * minDim).toInt())
        for (i in 0 until min(circles.cols(), 6)) {
            val v = circles.get(0, i) ?: continue
            out.add(Ellipse(v[0], v[1], 2 * v[2], 2 * v[2], 0.0))
        }
        blur.release(); circles.release()
        return out
    }

    private fun scoreCandidate(e: Ellipse, gray: Mat, red: Mat, dark: Mat): Double {
        val h = gray.rows(); val w = gray.cols()
        if (e.cx < 0 || e.cx >= w || e.cy < 0 || e.cy >= h) return -1.0
        if (max(e.ma, e.mb) / max(min(e.ma, e.mb), 1.0) > 2.2) return -1.0
        val mask = Mat.zeros(gray.size(), CvType.CV_8U)
        val rr = RotatedRect(Point(e.cx, e.cy), Size(0.92 * e.ma, 0.92 * e.mb), e.ang)
        Imgproc.ellipse(mask, rr, Scalar(255.0), -1)
        val n = Core.countNonZero(mask)
        if (n < 2000) { mask.release(); return -1.0 }
        val meanB = Core.mean(gray, mask).`val`[0]
        val tmp = Mat()
        Core.bitwise_and(red, mask, tmp)
        val redFrac = Core.countNonZero(tmp).toDouble() / n
        Core.bitwise_and(dark, mask, tmp)
        val darkFrac = Core.countNonZero(tmp).toDouble() / n
        tmp.release(); mask.release()
        if (meanB < 90) return -1.0
        val redTerm = min(redFrac / 0.002, 1.0)
        val darkTerm = if (darkFrac > 0.02 && darkFrac < 0.40) 1.0 else 0.2
        val areaTerm = sqrt(e.ma * e.mb) / max(h, w)
        val roundTerm = min(e.ma, e.mb) / max(e.ma, e.mb)
        return redTerm * darkTerm * areaTerm * roundTerm * (meanB / 255.0)
    }

    /** Affine-warp so the dial ellipse becomes a centered circle of radius R. */
    private fun rectify(img: Mat, e: Ellipse): Mat {
        val a = Math.toRadians(e.ang)
        val ca = cos(a); val sa = sin(a)
        // M2 = Rrot^T * S * Rrot ; Rrot = [[ca, sa], [-sa, ca]]
        val s0 = 2.0 * R / e.ma; val s1 = 2.0 * R / e.mb
        val m00 = ca * s0 * ca + sa * s1 * sa
        val m01 = ca * s0 * sa - sa * s1 * ca
        val m10 = sa * s0 * ca - ca * s1 * sa
        val m11 = sa * s0 * sa + ca * s1 * ca
        val tx = CANON / 2.0 - (m00 * e.cx + m01 * e.cy)
        val ty = CANON / 2.0 - (m10 * e.cx + m11 * e.cy)
        val M = Mat(2, 3, CvType.CV_64F)
        M.put(0, 0, m00, m01, tx, m10, m11, ty)
        val out = Mat()
        Imgproc.warpAffine(img, out, M, Size(CANON.toDouble(), CANON.toDouble()),
                           Imgproc.INTER_CUBIC)
        M.release()
        return out
    }

    /** Polar unwrap of one channel around (cx, cy); returns FloatArray[NA*NR]. */
    private fun polarMap(ch: Mat, cx: Double, cy: Double): FloatArray {
        val dst = Mat()
        // flags = 0 (WARP_POLAR_LINEAR | INTER_NEAREST) to match the prototype
        Imgproc.warpPolar(ch, dst, Size(NR.toDouble(), NA.toDouble()),
                          Point(cx, cy), R * RMAX, 0)
        val f = Mat()
        dst.convertTo(f, CvType.CV_32F)
        val arr = FloatArray(NA * NR)
        f.get(0, 0, arr)
        dst.release(); f.release()
        return arr
    }

    /** Per-radius median-normalized darkness map from a polar brightness map.
     *  Values originate from 8-bit pixels, so the median comes from a
     *  256-bin histogram (much faster than sorting each ring). */
    private fun darknessFromPolar(polar: FloatArray): FloatArray {
        val d = FloatArray(NA * NR)
        val hist = IntArray(256)
        for (j in 0 until NR) {
            java.util.Arrays.fill(hist, 0)
            for (a in 0 until NA) {
                var v = polar[a * NR + j].toInt()
                if (v < 0) v = 0; if (v > 255) v = 255
                hist[v]++
            }
            var cum = 0; var lo = -1; var hi = -1
            for (v in 0..255) {
                cum += hist[v]
                if (lo < 0 && cum >= NA / 2) lo = v
                if (cum >= NA / 2 + 1) { hi = v; break }
            }
            if (hi < 0) hi = 255
            val med = 0.5f * (lo + hi)
            for (a in 0 until NA) {
                val v = med - polar[a * NR + j]
                d[a * NR + j] = if (v > 0) v else 0f
            }
        }
        return d
    }

    private fun rbin(rfrac: Double): Int = (rfrac / RMAX * NR).toInt()

    // 12-bump comb template
    private val TPL: FloatArray by lazy {
        val t = FloatArray(NA)
        val width = 11.0
        for (k in 0 until 12) {
            val mu = k * NA / 12.0
            for (x in 0 until NA) {
                val dd = min(abs(x - mu), NA - abs(x - mu))
                t[x] += exp(-0.5 * (dd / (width / 2.355)) * (dd / (width / 2.355))).toFloat()
            }
        }
        val mean = t.sum() / NA
        for (x in 0 until NA) t[x] -= mean
        t
    }
    private val TPL_NORM: Double by lazy {
        sqrt(TPL.sumOf { (it * it).toDouble() })
    }
    private val TPL_NZ: IntArray by lazy {
        (0 until NA).filter { abs(TPL[it]) > 0.01f }.toIntArray()
    }

    /** Scan radial scale; return (ncc, scale, phaseBins).
     *  The comb template is exactly 60-bin periodic, so the correlation is
     *  computed on the mod-60 folded profile: 60x60 ops instead of 720x150,
     *  identical result (phase matters only mod 60 downstream). */
    private fun markerNcc(d: FloatArray, sLo: Double = 0.78, sHi: Double = 1.10,
                          sStep: Double = 0.01): Triple<Double, Double, Int> {
        var best = Triple(-1.0, 1.0, 0)
        var s = sLo
        val prof = FloatArray(NA)
        val folded = FloatArray(60)
        while (s <= sHi + 1e-9) {
            val j0 = (0.74 * s / RMAX * NR).toInt()
            val j1 = (0.94 * s / RMAX * NR).toInt()
            if (j1 > j0 + 3 && j1 <= NR) {
                var mean = 0.0
                for (a in 0 until NA) {
                    var acc = 0f
                    for (j in j0 until j1) acc += d[a * NR + j]
                    prof[a] = acc / (j1 - j0)
                    mean += prof[a]
                }
                mean /= NA
                var nrm = 0.0
                for (a in 0 until NA) {
                    prof[a] -= mean.toFloat()
                    nrm += (prof[a] * prof[a]).toDouble()
                }
                nrm = sqrt(nrm)
                if (nrm > 1e-3) {
                    java.util.Arrays.fill(folded, 0f)
                    for (a in 0 until NA) folded[a % 60] += prof[a]
                    var bestCorr = -1e18; var bestK = 0
                    for (k in 0 until 60) {
                        var corr = 0.0
                        for (j in 0 until 60) {
                            var idx = j + k; if (idx >= 60) idx -= 60
                            corr += folded[idx] * TPL[j]
                        }
                        if (corr > bestCorr) { bestCorr = corr; bestK = k }
                    }
                    val ncc = bestCorr / (nrm * TPL_NORM)
                    if (ncc > best.first) best = Triple(ncc, s, bestK)
                }
            }
            s += sStep
        }
        return best
    }

    private class DialLoc(val rect: Mat, val phase: Int, val ncc: Double,
                          val ell: Ellipse)

    private fun grayOf(rgb: Mat): Mat {
        val g = Mat()
        Imgproc.cvtColor(rgb, g, Imgproc.COLOR_RGB2GRAY)
        return g
    }

    /** Center/scale refinement by maximizing marker NCC (port of ring.py). */
    private fun canonicalDial(img: Mat, e0: Ellipse): Triple<Mat, Double, Int> {
        var e = e0
        for (it in 0 until 2) {
            val rect = rectify(img, e)
            val gray = grayOf(rect)
            var best = doubleArrayOf(-1.0, 0.0, 0.0, 1.0, 0.0) // ncc,dx,dy,s,phase
            fun eval(dx: Int, dy: Int) {
                val polar = polarMap(gray, CANON / 2.0 + dx, CANON / 2.0 + dy)
                val d = darknessFromPolar(polar)
                val (ncc, s, ph) = markerNcc(d)
                if (ncc > best[0]) best = doubleArrayOf(ncc, dx.toDouble(), dy.toDouble(), s, ph.toDouble())
            }
            // three-level coarse-to-fine center search (3x3 each)
            for (step in intArrayOf(8, 3, 1)) {
                val bx = best[1].toInt(); val by = best[2].toInt()
                for (dx in intArrayOf(bx - step, bx, bx + step))
                    for (dy in intArrayOf(by - step, by, by + step)) {
                        if (step != 8 && dx == bx && dy == by) continue
                        eval(dx, dy)
                    }
            }
            gray.release(); rect.release()
            val dx = best[1]; val dy = best[2]; val s = best[3]
            // push correction back into the ellipse (invert linear part)
            val a = Math.toRadians(e.ang)
            val ca = cos(a); val sa = sin(a)
            val s0 = 2.0 * R / e.ma; val s1 = 2.0 * R / e.mb
            val m00 = ca * s0 * ca + sa * s1 * sa
            val m01 = ca * s0 * sa - sa * s1 * ca
            val m10 = sa * s0 * ca - ca * s1 * sa
            val m11 = sa * s0 * sa + ca * s1 * ca
            val det = m00 * m11 - m01 * m10
            val dcx = (m11 * dx - m01 * dy) / det
            val dcy = (-m10 * dx + m00 * dy) / det
            e = Ellipse(e.cx + dcx, e.cy + dcy, e.ma * s, e.mb * s, e.ang)
            if (abs(dx) <= 1 && abs(dy) <= 1 && abs(s - 1.0) < 0.011) break
        }
        val rect = rectify(img, e)
        val gray = grayOf(rect)
        val d = darknessFromPolar(polarMap(gray, CANON / 2.0, CANON / 2.0))
        gray.release()
        val (ncc, _, ph) = markerNcc(d, 0.94, 1.06, 0.01)
        return Triple(rect, ncc, ph)
    }

    private fun locateDial(img: Mat): DialLoc? {
        val h = img.rows(); val w = img.cols()
        val scale = DOWN / max(h, w)
        val small = Mat()
        Imgproc.resize(img, small, Size(w * scale, h * scale), 0.0, 0.0, Imgproc.INTER_AREA)
        val gray = grayOf(small)
        Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)
        val red = redMask(small)
        val dark = Mat()
        Imgproc.threshold(gray, dark, 100.0, 255.0, Imgproc.THRESH_BINARY_INV)

        val cands = candidatesThreshold(gray) + candidatesHough(gray)
        // mild centrality prior: the viewfinder shows a centering cross
        val sw = gray.cols().toDouble(); val sh = gray.rows().toDouble()
        fun centrality(e: Ellipse): Double {
            val dd = hypot(e.cx - sw / 2, e.cy - sh / 2)
            val x = 2.2 * dd / max(sw, sh)
            return 1.0 / (1.0 + x * x)
        }
        val scored = cands.mapNotNull { e ->
            val s = scoreCandidate(e, gray, red, dark)
            if (s > 0) Pair(s * centrality(e), e) else null
        }.sortedByDescending { it.first }
        small.release(); gray.release(); red.release(); dark.release()

        // dedupe near-identical candidates
        val uniq = ArrayList<Pair<Double, Ellipse>>()
        for (p in scored) {
            val e = p.second
            if (uniq.all { u ->
                    hypot(e.cx - u.second.cx, e.cy - u.second.cy) > 0.1 * e.ma ||
                    abs(e.ma - u.second.ma) > 0.15 * e.ma
                }) uniq.add(p)
        }

        // cheap pre-screen: one marker correlation per candidate
        val pre = ArrayList<Pair<Double, Ellipse>>()
        for ((_, e) in uniq.take(12)) {
            val full = Ellipse(e.cx / scale, e.cy / scale, e.ma / scale, e.mb / scale, e.ang)
            try {
                val rect0 = rectify(img, full)
                val g0 = grayOf(rect0)
                val d0 = darknessFromPolar(polarMap(g0, CANON / 2.0, CANON / 2.0))
                g0.release(); rect0.release()
                val (ncc0, _, _) = markerNcc(d0)
                pre.add(Pair(ncc0, full))
            } catch (ex: Exception) {
                continue
            }
        }
        pre.sortByDescending { it.first }

        var best: DialLoc? = null
        fun refine(full: Ellipse): Boolean {
            val (rect, ncc, phase) = try {
                canonicalDial(img, full)
            } catch (ex: Exception) {
                return false
            }
            if (best == null || ncc > best!!.ncc) {
                best?.rect?.release()
                best = DialLoc(rect, phase, ncc, full)
            } else {
                rect.release()
            }
            return ncc > 0.65
        }

        val deferred = ArrayList<Ellipse>()
        for ((ncc0, full) in pre) {
            if (ncc0 < 0.22) { deferred.add(full); continue }
            if (refine(full)) break
        }
        // rescue pass: nothing convincing -> try the best deferred candidates
        if ((best == null || best!!.ncc < 0.50) && deferred.isNotEmpty()) {
            for (full in deferred.take(3)) refine(full)
        }
        if (best != null && best!!.ncc < 0.35) {
            best!!.rect.release(); return null
        }
        return best
    }

    // ------------------------------------------------------------------
    // Stage 2: reading the time (port of reader.py)
    // ------------------------------------------------------------------

    private fun angDiff(a: Double, b: Double, period: Double): Double {
        var d = (a - b) % period
        if (d < 0) d += period
        return min(d, period - d)
    }

    private fun smoothCirc(x: FloatArray, sigma: Double): FloatArray {
        val n = x.size
        val half = (3 * sigma).toInt()
        val k = DoubleArray(2 * half + 1)
        var sum = 0.0
        for (i in -half..half) {
            k[i + half] = exp(-0.5 * (i / sigma) * (i / sigma)); sum += k[i + half]
        }
        for (i in k.indices) k[i] /= sum
        val out = FloatArray(n)
        for (i in 0 until n) {
            var acc = 0.0
            for (o in -half..half) {
                var idx = (i + o) % n; if (idx < 0) idx += n
                acc += x[idx] * k[o + half]
            }
            out[i] = acc.toFloat()
        }
        return out
    }

    /** Red mask of the canonical dial as a byte array (CANON*CANON). */
    private fun redBytes(rect: Mat): Pair<Mat, ByteArray> {
        val red = redMask(rect)
        val arr = ByteArray(CANON * CANON)
        red.get(0, 0, arr)
        return Pair(red, arr)
    }

    /** Second-hand direction: polar bin toward the lollipop + blob area. */
    private fun findSecondAxis(rect: Mat, redM: Mat): Pair<Double, Int>? {
        val c = CANON / 2.0
        val arr = ByteArray(CANON * CANON)
        redM.get(0, 0, arr)
        val sel = Mat.zeros(CANON, CANON, CvType.CV_8U)
        val selArr = ByteArray(CANON * CANON)
        var count = 0
        for (y in 0 until CANON) for (x in 0 until CANON) {
            if (arr[y * CANON + x].toInt() == 0) continue
            val r = hypot(x - c, y - c)
            if (r > 0.50 * R && r < 0.82 * R) {
                selArr[y * CANON + x] = -1     // 255
                count++
            }
        }
        if (count < 30) { sel.release(); return null }
        sel.put(0, 0, selArr)
        Imgproc.morphologyEx(sel, sel, Imgproc.MORPH_CLOSE,
                             Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0)))
        val labels = Mat(); val stats = Mat(); val cents = Mat()
        val n = Imgproc.connectedComponentsWithStats(sel, labels, stats, cents)
        sel.release(); labels.release()
        if (n < 2) { stats.release(); cents.release(); return null }
        var bi = 1; var bArea = -1
        for (i in 1 until n) {
            val area = stats.get(i, Imgproc.CC_STAT_AREA)[0].toInt()
            if (area > bArea) { bArea = area; bi = i }
        }
        val cxb = cents.get(bi, 0)[0]; val cyb = cents.get(bi, 1)[0]
        stats.release(); cents.release()
        var ang = Math.toDegrees(atan2(cyb - c, cxb - c))
        if (ang < 0) ang += 360.0
        return Pair(ang / 360.0 * NA, bArea)
    }

    /** Darkness map with red removed (whitened). */
    private fun darknessMapNoRed(rect: Mat, redM: Mat): FloatArray {
        val gray = grayOf(rect)
        val redD = Mat()
        Imgproc.dilate(redM, redD, Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, Size(7.0, 7.0)))
        gray.setTo(Scalar(255.0), redD)
        redD.release()
        val polar = polarMap(gray, CANON / 2.0, CANON / 2.0)
        gray.release()
        val d = darknessFromPolar(polar)
        for (i in d.indices) {
            d[i] = if (d[i] > 18f) d[i] - 18f else 0f
        }
        return d
    }

    /**
     * Center-connected dark component (the hands), as a polar mask plus the
     * darkness inside it. The red second hand is excluded; only its thin stem
     * bridges cuts across the black hands.
     */
    class HandMaps(val pc: FloatArray, val dc: FloatArray, val redp: BooleanArray)

    private fun handMaps(rect: Mat, redM: Mat, d: FloatArray): HandMaps? {
        val gray = grayOf(rect)
        val k11 = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(11.0, 11.0))
        val fat = Mat()
        Imgproc.morphologyEx(redM, fat, Imgproc.MORPH_OPEN, k11)
        val thin = Mat()
        Core.subtract(redM, fat, thin)
        Imgproc.dilate(thin, thin, Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, Size(3.0, 3.0)))

        val c = CANON / 2.0
        val grayArr = ByteArray(CANON * CANON); gray.get(0, 0, grayArr)
        val redArr = ByteArray(CANON * CANON); redM.get(0, 0, redArr)
        val fatArr = ByteArray(CANON * CANON); fat.get(0, 0, fatArr)
        val thinArr = ByteArray(CANON * CANON); thin.get(0, 0, thinArr)
        gray.release(); fat.release(); thin.release()

        // median brightness of the dial (excluding red)
        val hist = IntArray(256); var total = 0
        for (y in 0 until CANON) for (x in 0 until CANON) {
            val i = y * CANON + x
            if (redArr[i].toInt() != 0) continue
            val r = hypot(x - c, y - c)
            if (r < 0.95 * R) { hist[grayArr[i].toInt() and 0xff]++; total++ }
        }
        var cum = 0; var med = 128
        for (v in 0..255) { cum += hist[v]; if (cum >= total / 2) { med = v; break } }
        val t = med - 45

        val bArr = ByteArray(CANON * CANON)
        for (y in 0 until CANON) for (x in 0 until CANON) {
            val i = y * CANON + x
            val r = hypot(x - c, y - c)
            var v = if ((grayArr[i].toInt() and 0xff) < t && r < 0.97 * R) 1 else 0
            if (fatArr[i].toInt() != 0) v = 0
            if (thinArr[i].toInt() != 0) v = 1
            if (r < 0.06 * R) v = 1   // pivot hub always connects the hands
            bArr[i] = v.toByte()
        }
        val B = Mat(CANON, CANON, CvType.CV_8U)
        B.put(0, 0, bArr)
        Core.multiply(B, Scalar(255.0), B)
        Imgproc.morphologyEx(B, B, Imgproc.MORPH_CLOSE,
                             Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0)))
        val labels = Mat()
        Imgproc.connectedComponents(B, labels)
        val bArr2 = ByteArray(CANON * CANON); B.get(0, 0, bArr2)
        val labArr = IntArray(CANON * CANON); labels.get(0, 0, labArr)
        B.release(); labels.release()

        // majority label inside the center disc
        val counts = HashMap<Int, Int>()
        val r0 = (0.07 * R)
        val ci = CANON / 2
        for (y in (ci - r0.toInt() - 1)..(ci + r0.toInt() + 1)) {
            for (x in (ci - r0.toInt() - 1)..(ci + r0.toInt() + 1)) {
                if (hypot(x - c, y - c) >= r0) continue
                val i = y * CANON + x
                if (bArr2[i].toInt() == 0) continue
                counts[labArr[i]] = (counts[labArr[i]] ?: 0) + 1
            }
        }
        val main = counts.maxByOrNull { it.value }?.key ?: return null
        if (main == 0) return null

        val compArr = ByteArray(CANON * CANON)
        for (i in compArr.indices) compArr[i] = if (labArr[i] == main) -1 else 0
        val comp = Mat(CANON, CANON, CvType.CV_8U)
        comp.put(0, 0, compArr)
        val pc = polarMap(comp, CANON / 2.0, CANON / 2.0)
        comp.release()
        val dc = FloatArray(NA * NR)
        for (i in dc.indices) dc[i] = if (pc[i] > 76f) d[i] else 0f   // pc>0.3*255
        for (i in pc.indices) pc[i] = if (pc[i] > 76f) 1f else 0f
        // polar mask of red-removed pixels (a black hand may hide under the
        // second hand there)
        val redD = Mat()
        Imgproc.dilate(redM, redD, Imgproc.getStructuringElement(
            Imgproc.MORPH_RECT, Size(7.0, 7.0)))
        val rp = polarMap(redD, CANON / 2.0, CANON / 2.0)
        redD.release()
        val redp = BooleanArray(NA * NR) { rp[it] > 127f }
        return HandMaps(pc, dc, redp)
    }

    private class Hand(val bin: Double, val reach: Double, val strength: Double)

    private fun findHandBins(maps: HandMaps?, ignore: BooleanArray? = null): List<Hand> {
        if (maps == null) return emptyList()
        val dcraw = maps.dc
        // hands are the darkest content of the component; a relative cut
        // drops broad soft shadows bridged into it. Reach uses the raw map.
        val nz = dcraw.filter { it > 0f }.sorted()
        val tcut = if (nz.isEmpty()) 0f
                   else 0.35f * nz[((nz.size - 1) * 95) / 100]
        val dc = FloatArray(NA * NR) { if (dcraw[it] > tcut) dcraw[it] else 0f }
        val dcm = if (ignore == null) dc else FloatArray(NA * NR) {
            if (ignore[it]) 0f else dc[it]
        }
        val j0 = rbin(0.12); val j1 = rbin(0.97)
        val E = FloatArray(NA)
        for (a in 0 until NA) {
            var acc = 0.0
            for (j in j0 until j1) acc += dcm[a * NR + j] * (j * RMAX / NR)
            E[a] = acc.toFloat()
        }
        val Es = smoothCirc(E, 3.0)
        val maxE = Es.max()
        if (maxE <= 0f) return emptyList()

        val order = (0 until NA).sortedByDescending { Es[it] }
        val peaks = ArrayList<Int>()
        for (b in order) {
            if (Es[b] < 0.15f * maxE || peaks.size == 3) break
            if (peaks.all { angDiff(b.toDouble(), it.toDouble(), NA.toDouble()) > NA * 14.0 / 360.0 })
                peaks.add(b)
        }

        // narrow window (hands are >=14 deg apart) + steep radial weight
        fun refine(b: Double, ra: Double = 0.0, rb: Double = 0.0): Double {
            val win = 10
            val ja = if (ra > 0) rbin(ra) else j0
            val jb = if (rb > 0) rbin(rb) else j1
            val bi = b.roundToInt()
            var wSum = 0.0; var woSum = 0.0
            for (o in -win..win) {
                var idx = (bi + o) % NA; if (idx < 0) idx += NA
                var wgt = 0.0
                for (j in ja until jb) {
                    val rf = j * RMAX / NR
                    wgt += dcm[idx * NR + j] * rf * rf * rf
                }
                wSum += wgt; woSum += wgt * o
            }
            var res = (b + woSum / (wSum + 1e-9)) % NA
            if (res < 0) res += NA
            return res
        }

        val gapLim = rbin(0.06)
        fun reach(b: Double): Double {
            val bi = b.roundToInt()
            var last = rbin(0.18); var gap = 0
            for (j in rbin(0.18) until rbin(0.73)) {
                var skip = false; var dark = false
                for (o in -2..2) {
                    var idx = (bi + o) % NA; if (idx < 0) idx += NA
                    if (ignore != null && ignore[idx * NR + j]) skip = true
                    if (maps.redp[idx * NR + j]) skip = true
                    if (dcraw[idx * NR + j] > 8f) dark = true
                }
                if (skip) continue
                if (dark) { last = j; gap = 0 } else {
                    gap++
                    if (gap > gapLim) break
                }
            }
            return last.toDouble() / NR * RMAX
        }

        var out = peaks.map { b ->
            val rb = refine(b.toDouble())
            Hand(rb, reach(rb), Es[b].toDouble())
        }
            .filter { it.reach > 0.30 }
            .sortedByDescending { it.strength }
            .take(2)
        // second pass: re-refine each hand over its own radial span, away
        // from the pivot wedge / the other hand's base
        out = out.map { h ->
            val a = if (h.reach > 0.64) refine(h.bin, 0.34, 0.95)
                    else refine(h.bin, 0.15, 0.60)
            Hand(a, h.reach, h.strength)
        }
        return out
    }

    private fun dateSectorMask(bin12: Double): BooleanArray {
        val m = BooleanArray(NA * NR)
        val jA = rbin(0.50); val jB = rbin(0.72)
        for (a in 0 until NA) {
            var th = (a - bin12) % NA; if (th < 0) th += NA
            val deg = th * 360.0 / NA
            if (deg >= 72.0 && deg < 108.0) {
                for (j in jA until jB) m[a * NR + j] = true
            }
        }
        return m
    }

    private class Orientation(val bin12: Double, val margin: Double, val logoAgree: Boolean)

    /** The red SBB box as a COMPACT connected blob in the logo annulus.
     *  Compactness rejects red glare streaks on the crystal. Returns
     *  (angleBins, strength) with strength in the old profile units. */
    private fun findLogoBlob(redM: Mat, secBin: Double?): Pair<Int, Double> {
        val red = redM.clone()
        val c = CANON / 2.0
        if (secBin != null) {
            // erase the second hand's stem/tail so the box can't merge with it
            val th = secBin * 2.0 * Math.PI / NA
            for (sgn in doubleArrayOf(1.0, -1.0)) {
                val x2 = (c + sgn * 0.95 * R * cos(th)).toInt()
                val y2 = (c + sgn * 0.95 * R * sin(th)).toInt()
                Imgproc.line(red, Point(c, c), Point(x2.toDouble(), y2.toDouble()),
                             Scalar(0.0), 14)
            }
        }
        val labels = Mat(); val stats = Mat(); val cents = Mat()
        val n = Imgproc.connectedComponentsWithStats(red, labels, stats, cents)
        red.release(); labels.release()
        var bestAng = 0; var bestS = 0.0
        for (i in 1 until n) {
            val area = stats.get(i, Imgproc.CC_STAT_AREA)[0]
            if (area < 60 || area > 2500) continue
            val cx = cents.get(i, 0)[0]; val cy = cents.get(i, 1)[0]
            val r = hypot(cx - c, cy - c)
            if (r < 0.26 * R || r > 0.50 * R) continue
            val w = stats.get(i, Imgproc.CC_STAT_WIDTH)[0]
            val h = stats.get(i, Imgproc.CC_STAT_HEIGHT)[0]
            if (hypot(w, h) > 0.26 * R) continue   // streaks/hands: elongated
            var ang = Math.toDegrees(atan2(cy - c, cx - c)) % 360.0
            if (ang < 0) ang += 360.0
            val b = ang / 360.0 * NA
            if (secBin != null) {
                if (angDiff(b, secBin, NA.toDouble()) < NA * 7.0 / 360.0 ||
                    angDiff(b, secBin + NA / 2.0, NA.toDouble()) < NA * 7.0 / 360.0)
                    continue
            }
            val s = area / 4.0
            if (s > bestS) { bestS = s; bestAng = (b.roundToInt()) % NA }
        }
        stats.release(); cents.release()
        return Pair(bestAng, bestS)
    }

    private fun findOrientation(rect: Mat, redM: Mat, d: FloatArray, phaseBins: Int,
                                secBin: Double?, hands: List<Hand>): Orientation {
        // marker-band and inner-extension angular profiles
        val p0 = rbin(0.74); val p1 = rbin(0.94)
        val x0 = rbin(0.60); val x1 = rbin(0.715)
        val P = FloatArray(NA); val X = FloatArray(NA)
        for (a in 0 until NA) {
            var acc = 0f
            for (j in p0 until p1) acc += d[a * NR + j]
            P[a] = acc / (p1 - p0)
            acc = 0f
            for (j in x0 until x1) acc += d[a * NR + j]
            X[a] = acc / (x1 - x0)
        }
        val contam = BooleanArray(NA)
        for (hd in hands) {
            if (hd.reach > 0.55) {
                for (a in 0 until NA)
                    if (angDiff(a.toDouble(), hd.bin, NA.toDouble()) <= NA * 9.0 / 360.0)
                        contam[a] = true
            }
        }
        val blocked = BooleanArray(12)
        val widths = DoubleArray(12); val exts = DoubleArray(12)
        for (i in 0 until 12) {
            val cBin = ((phaseBins + i * NA / 12) % NA).toDouble()
            for (hd in hands) {
                if (hd.reach > 0.55 && angDiff(cBin, hd.bin, NA.toDouble()) < NA * 13.0 / 360.0)
                    blocked[i] = true
            }
            if (secBin != null && angDiff(cBin, secBin, NA.toDouble()) < NA * 6.0 / 360.0)
                blocked[i] = true
            // width: bins above half of local max within +-15
            var locMax = 0f
            for (o in -15..15) {
                var idx = (cBin.toInt() + o) % NA; if (idx < 0) idx += NA
                if (P[idx] > locMax) locMax = P[idx]
            }
            var wCount = 0
            if (locMax > 0) {
                for (o in -15..15) {
                    var idx = (cBin.toInt() + o) % NA; if (idx < 0) idx += NA
                    if (P[idx] > 0.5f * locMax) wCount++
                }
            }
            widths[i] = wCount.toDouble()
            // inner extension, hand-contaminated bins excluded
            var acc = 0.0; var cnt = 0
            for (o in -8..8) {
                var idx = (cBin.toInt() + o) % NA; if (idx < 0) idx += NA
                if (contam[idx]) continue
                acc += X[idx]; cnt++
            }
            if (cnt < 6) { blocked[i] = true; exts[i] = 0.0 }
            else exts[i] = acc / cnt
        }

        // red SBB box as a compact connected blob (rejects glare streaks)
        val (logoAng, logoStrength) = findLogoBlob(redM, secBin)

        // dial-print text: MONDAINE block toward 12, AUTOMATIC toward 6
        val t12a = rbin(0.40); val t12b = rbin(0.56)
        val t6a = rbin(0.33); val t6b = rbin(0.50)
        val T12 = FloatArray(NA); val T6 = FloatArray(NA)
        for (a in 0 until NA) {
            var acc = 0f
            for (j in t12a until t12b) acc += d[a * NR + j]
            T12[a] = acc / (t12b - t12a)
            acc = 0f
            for (j in t6a until t6b) acc += d[a * NR + j]
            T6[a] = acc / (t6b - t6a)
        }
        val text12 = DoubleArray(12); val text6 = DoubleArray(12)
        val w12lim = NA * 25 / 360; val w6lim = NA * 22 / 360
        for (i in 0 until 12) {
            val cBin = (phaseBins + i * NA / 12) % NA
            var a12 = 0.0; var n12 = 0
            for (o in -w12lim..w12lim) {
                var idx = (cBin + o) % NA; if (idx < 0) idx += NA
                if (contam[idx]) continue
                a12 += T12[idx]; n12++
            }
            text12[i] = if (n12 > NA * 20 / 360) a12 / n12 else 0.0
            val c6 = (cBin + NA / 2) % NA
            var a6 = 0.0; var n6 = 0
            for (o in -w6lim..w6lim) {
                var idx = (c6 + o) % NA; if (idx < 0) idx += NA
                if (contam[idx]) continue
                a6 += T6[idx]; n6++
            }
            text6[i] = if (n6 > NA * 18 / 360) a6 / n6 else 0.0
        }

        fun norm(v: DoubleArray): DoubleArray {
            val ok = (0 until 12).filter { !blocked[it] }.map { v[it] }
                .ifEmpty { v.toList() }.sorted()
            val med = ok[ok.size / 2]
            val rng = ok.max() - med + 1e-6
            return DoubleArray(12) { min(max((v[it] - med) / rng, 0.0), 1.0) }
        }
        val wn = norm(widths); val en = norm(exts)
        val tn12 = norm(text12); val tn6 = norm(text6)
        var wLogo = 2.0 * min(logoStrength / 30.0, 1.0)
        wLogo += 1.5 * min(max(logoStrength - 40.0, 0.0) / 40.0, 1.0)

        val scores = DoubleArray(12)
        for (h12 in 0 until 12) {
            var sc = 0.0
            if (!blocked[h12]) sc += 1.0 * en[h12] + 0.5 * wn[h12]
            val i3 = (h12 + 3) % 12
            if (!blocked[i3]) sc += 0.8 * en[i3]
            sc += 0.5 * tn12[h12] + 0.5 * tn6[h12]
            if (logoStrength > 5.0) {
                val c12 = ((phaseBins + h12 * NA / 12) % NA).toDouble()
                var target = (c12 + LOGO_OFF_DEG / 360.0 * NA) % NA
                if (target < 0) target += NA
                val ddDeg = angDiff(logoAng.toDouble(), target, NA.toDouble()) * 360.0 / NA
                sc += max(0.0, 1.0 - ddDeg / 12.0) * wLogo
            }
            scores[h12] = sc
        }
        var h12 = 0
        for (i in 1 until 12) if (scores[i] > scores[h12]) h12 = i
        val sorted = scores.sorted()
        val margin = sorted[11] - sorted[10]
        val bin12 = ((phaseBins + h12 * NA / 12) % NA).toDouble()
        var target = (bin12 + LOGO_OFF_DEG / 360.0 * NA) % NA
        if (target < 0) target += NA
        val logoAgree = logoStrength > 15.0 &&
                angDiff(logoAng.toDouble(), target, NA.toDouble()) * 360.0 / NA < 8.0
        return Orientation(bin12, margin, logoAgree)
    }

    private fun clockAngle(binTheta: Double, bin12: Double): Double {
        var d = (binTheta - bin12) % NA
        if (d < 0) d += NA
        return d * 360.0 / NA
    }

    private fun readTime(rect: Mat, phaseBins: Int, ncc: Double,
                         minutePhase: Double): Reading? {
        val (redM, _) = redBytes(rect)
        try {
            val d = darknessMapNoRed(rect, redM)
            val sec = findSecondAxis(rect, redM)
            val maps = handMaps(rect, redM, d)
            var hands = findHandBins(maps)
            val orient = findOrientation(rect, redM, d, phaseBins, sec?.first, hands)
            if (maps != null) {
                hands = findHandBins(maps, dateSectorMask(orient.bin12))
            }
            if (hands.isEmpty()) return null

            val s: Double? = sec?.let { clockAngle(it.first, orient.bin12) / 6.0 }
            // circular: 0.85 means the hand sits 0.15 min BEHIND the mark
            val mph = ((minutePhase + 0.5).mod(1.0)) - 0.5

            fun solve(am: Double, ah: Double): DoubleArray {
                val m: Int; val ss: Double
                if (s != null) {
                    m = (Math.floorMod((am / 6.0 - s / 60.0 - mph).roundToInt(), 60))
                    ss = s
                } else {
                    m = Math.floorMod((am / 6.0).toInt(), 60); ss = 0.0
                }
                val h = Math.floorMod((ah / 30.0 - (m + ss / 60.0) / 60.0).roundToInt(), 12)
                val resid = angDiff(ah, (h + (m + ss / 60.0) / 60.0) * 30.0, 360.0)
                return doubleArrayOf(h.toDouble(), m.toDouble(), ss, resid)
            }

            var ambiguous = false; var overlap = false
            val best: DoubleArray; val bam: Double; val bah: Double
            if (hands.size == 1) {
                val a = clockAngle(hands[0].bin, orient.bin12)
                best = solve(a, a); bam = a; bah = a
            } else {
                val longH = hands.filter { it.reach > 0.64 }
                val shortH = hands.filter { it.reach <= 0.64 }
                if (longH.size == 1 && shortH.size == 1) {
                    bam = clockAngle(longH[0].bin, orient.bin12)
                    bah = clockAngle(shortH[0].bin, orient.bin12)
                    best = solve(bam, bah)
                } else {
                    // minute hand is reliably the stronger peak
                    val am1 = clockAngle(hands[0].bin, orient.bin12)
                    val ah1 = clockAngle(hands[1].bin, orient.bin12)
                    var b = solve(am1, ah1); var bm = am1; var bh = ah1
                    val r3 = solve(am1, am1)
                    if (r3[3] + 2.0 < b[3]) {
                        b = r3; bm = am1; bh = am1; overlap = true
                    }
                    ambiguous = true
                    best = b; bam = bm; bah = bh
                }
            }
            return Reading(
                h = best[0].toInt(), m = best[1].toInt(), s = best[2],
                amDeg = bam, ahDeg = bah,
                secDeg = s?.times(6.0),
                ncc = ncc, orientMargin = orient.margin, residDeg = best[3],
                logoAgree = orient.logoAgree, secFound = sec != null,
                ambiguous = ambiguous, overlap = overlap,
                rectified = rect.clone(),
            )
        } finally {
            redM.release()
            rect.release()
        }
    }
}
