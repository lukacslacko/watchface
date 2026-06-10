"""Marker-ring analysis on a rectified dial: verification + center/scale
refinement by maximizing the 12-marker comb correlation."""
import cv2
import numpy as np

from dial import CANON, R, rectify

NA = 720    # angular bins
NR = 300    # radial bins
RMAX = 1.12 # polar unwrap reaches RMAX * R
# hour markers nominally span this radius range (fraction of dial radius)
MARK0, MARK1 = 0.74, 0.94


def polar_darkness(rect, cx=None, cy=None):
    """Polar unwrap around (cx,cy); per-radius-normalized darkness (NA x NR)."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    if cx is None:
        cx = cy = CANON / 2.0
    polar = cv2.warpPolar(gray, (NR, NA), (cx, cy), R * RMAX,
                          cv2.WARP_POLAR_LINEAR)
    polar = polar.astype(np.float32)
    med = np.median(polar, axis=0, keepdims=True)
    d = med - polar
    np.clip(d, 0, None, out=d)
    return polar, d


def _comb_template(width_bins=11):
    t = np.zeros(NA, np.float32)
    x = np.arange(NA)
    for k in range(12):
        mu = k * NA / 12.0
        dd = np.minimum(np.abs(x - mu), NA - np.abs(x - mu))
        t += np.exp(-0.5 * (dd / (width_bins / 2.355)) ** 2)
    return t - t.mean()


_TPL = _comb_template()
_TPL_F = np.conj(np.fft.rfft(_TPL))
_TPL_N = np.linalg.norm(_TPL)


def marker_ncc(d, s_lo=0.78, s_hi=1.10, s_step=0.01):
    """Scan radial scale; return (ncc, scale, phase_bins)."""
    best = (-1.0, 1.0, 0)
    for s in np.arange(s_lo, s_hi + 1e-9, s_step):
        j0 = int(MARK0 * s / RMAX * NR)
        j1 = int(MARK1 * s / RMAX * NR)
        if j1 <= j0 + 3 or j1 > NR:
            continue
        prof = d[:, j0:j1].mean(axis=1)
        p = prof - prof.mean()
        nrm = np.linalg.norm(p)
        if nrm < 1e-3:
            continue
        corr = np.fft.irfft(np.fft.rfft(p) * _TPL_F, NA)
        k = int(np.argmax(corr))
        ncc = float(corr[k] / (nrm * _TPL_N))
        if ncc > best[0]:
            best = (ncc, float(s), k)
    return best


def _eval(rect, dx, dy):
    _, d = polar_darkness(rect, CANON / 2 + dx, CANON / 2 + dy)
    return marker_ncc(d)


def canonical_dial(img, ell, debug=False):
    """Refine ellipse center/scale by maximizing marker NCC.
    Returns (rect, ell, ncc, scale, phase_bins)."""
    for it in range(2):
        rect = rectify(img, ell)
        # coarse-to-fine center search in canonical space
        best = (-1, 0.0, 0.0, 1.0, 0)   # ncc, dx, dy, s, phase
        for dx in range(-12, 13, 6):
            for dy in range(-12, 13, 6):
                ncc, s, ph = _eval(rect, dx, dy)
                if ncc > best[0]:
                    best = (ncc, dx, dy, s, ph)
        _, bx, by, _, _ = best
        for dx in range(bx - 4, bx + 5, 2):
            for dy in range(by - 4, by + 5, 2):
                ncc, s, ph = _eval(rect, dx, dy)
                if ncc > best[0]:
                    best = (ncc, dx, dy, s, ph)
        ncc, dx, dy, s, ph = best
        if debug:
            print(f"  it{it}: ncc={ncc:.3f} d=({dx},{dy}) s={s:.3f}")
        # push correction back into the ellipse
        (cx, cy), (MA, ma), ang = ell
        a = np.deg2rad(ang)
        Rr = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        S = np.diag([2.0 * R / MA, 2.0 * R / ma])
        Minv = np.linalg.inv(Rr.T @ S @ Rr)
        dc = Minv @ np.array([dx, dy], dtype=float)
        ell = (cx + dc[0], cy + dc[1]), (MA * s, ma * s), ang
        if abs(dx) <= 1 and abs(dy) <= 1 and abs(s - 1) < 0.011:
            break
    rect = rectify(img, ell)
    _, d = polar_darkness(rect)
    ncc, s, ph = marker_ncc(d, 0.94, 1.06, 0.01)
    return rect, ell, ncc, s, ph
