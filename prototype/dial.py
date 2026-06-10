"""Stage 1: find the watch dial in a photo and rectify it to a canonical circle."""
import cv2
import numpy as np

CANON = 512          # size of rectified dial image
R = CANON // 2 - 8   # dial radius in canonical image
DOWN = 1000.0        # working size for detection


def _red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 90, 70), (12, 255, 255))
    m2 = cv2.inRange(hsv, (168, 90, 70), (180, 255, 255))
    return m1 | m2


def _candidates_threshold(gray, small):
    """Ellipse candidates from bright-blob contours at several thresholds."""
    cands = []
    ts = [np.percentile(gray, p) for p in (97, 94, 90, 85, 80)]
    ts += [t for t in (140, 160, 180, 200) if t < gray.max()]
    for t in ts:
        _, bw = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 0.01 * small.shape[0] * small.shape[1] or len(c) < 20:
                continue
            ell = cv2.fitEllipse(c)
            (cx, cy), (MA, ma), ang = ell
            if min(MA, ma) == 0 or max(MA, ma) / min(MA, ma) > 2.2:
                continue
            fill = area / (np.pi * MA * ma / 4.0)
            if fill < 0.80 or fill > 1.20:
                continue
            cands.append(ell)
    return cands


def _candidates_hough(gray, small):
    cands = []
    h, w = gray.shape
    blur = cv2.medianBlur(gray, 5)
    circ = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.5,
                            minDist=max(h, w) // 4, param1=120, param2=60,
                            minRadius=int(0.10 * min(h, w)),
                            maxRadius=int(0.60 * min(h, w)))
    if circ is not None:
        for cx, cy, r in circ[0][:6]:
            cands.append(((float(cx), float(cy)), (2 * float(r), 2 * float(r)), 0.0))
    return cands


def _score(ell, gray, red, dark):
    """Score a candidate dial ellipse by interior appearance."""
    (cx, cy), (MA, ma), ang = ell
    h, w = gray.shape
    if not (0 <= cx < w and 0 <= cy < h):
        return -1
    if max(MA, ma) / max(min(MA, ma), 1) > 2.2:
        return -1
    mask = np.zeros(gray.shape, np.uint8)
    # interior only (avoid bezel): shrink to 92%
    cv2.ellipse(mask, ((cx, cy), (0.92 * MA, 0.92 * ma), ang), 255, -1)
    n = cv2.countNonZero(mask)
    if n < 2000:
        return -1
    mean_b = cv2.mean(gray, mask)[0]                      # dial is bright
    red_frac = cv2.countNonZero(red & mask) / n           # second hand + logo
    dark_frac = cv2.countNonZero(dark & mask) / n         # hands + markers
    if mean_b < 90:
        return -1
    # red: tiny but must exist (>=0.1%); dark bars: 3%..30% of dial
    red_term = min(red_frac / 0.002, 1.0)
    dark_term = 1.0 if 0.02 < dark_frac < 0.40 else 0.2
    area_term = np.sqrt(MA * ma) / max(h, w)              # prefer big
    round_term = min(MA, ma) / max(MA, ma)
    return red_term * dark_term * area_term * round_term * (mean_b / 255.0)


def marker_strength(rect):
    """How strongly the rectified image shows 12 hour-markers at 30deg spacing
    near the rim. Returns (strength, profile). Used to verify a rectification."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    c = CANON / 2
    polar = cv2.warpPolar(gray, (256, 720), (c, c), R * 1.05,
                          cv2.WARP_POLAR_LINEAR)  # rows=angle(720), cols=radius
    # radius band of the hour markers (fractions of R, measured empirically)
    r0, r1 = int(0.74 / 1.05 * 256), int(0.95 / 1.05 * 256)
    band = polar[:, r0:r1].astype(np.float32)
    prof = band.mean(axis=1)            # brightness vs angle (720 bins)
    prof = prof.max() - prof            # darkness
    prof = prof - prof.mean()
    f = np.fft.rfft(prof)
    mag = np.abs(f)
    # energy at 12 cycles/rev (and harmonic 24) vs total
    sig = mag[12] + 0.5 * mag[24]
    noise = np.median(mag[1:60]) + 1e-6
    return sig / noise, prof


def find_dial_ellipse(img, top_k=12):
    """Return ellipse of the dial in `img` coords, or None.
    Candidates are ranked by appearance, then verified by marker ring."""
    h, w = img.shape[:2]
    scale = DOWN / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    red = _red_mask(small)
    dark = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)[1]

    cands = _candidates_threshold(gray, small) + _candidates_hough(gray, small)
    scored = [(s, e) for e in cands if (s := _score(e, gray, red, dark)) > 0]
    scored.sort(key=lambda x: -x[0])
    best, best_ms = None, 0.0
    for s, ell in scored[:top_k]:
        (cx, cy), (MA, ma), ang = ell
        full = (cx / scale, cy / scale), (MA / scale, ma / scale), ang
        full = refine_ellipse(img, full)
        ms, _ = marker_strength(rectify(img, full))
        if ms > best_ms:
            best, best_ms = full, ms
        if ms > 25:      # clearly the dial; stop early
            break
    if best is None or best_ms < 8:
        return None
    return best


def rectify(img, ell, canon=CANON, rr=R):
    """Affine-warp so the dial ellipse becomes a centered circle of radius rr."""
    (cx, cy), (MA, ma), ang = ell
    a = np.deg2rad(ang)
    Rrot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    S = np.diag([2.0 * rr / MA, 2.0 * rr / ma])
    M2 = Rrot.T @ S @ Rrot
    M = np.zeros((2, 3))
    M[:, :2] = M2
    M[:, 2] = np.array([canon / 2, canon / 2]) - M2 @ np.array([cx, cy])
    return cv2.warpAffine(img, M, (canon, canon), flags=cv2.INTER_CUBIC)


def refine_ellipse(img, ell):
    """One refinement pass: rectify, re-find the dial boundary, compose."""
    rect = rectify(img, ell)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    # the dial edge should be near radius R; find bright-region contour again
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c0 = CANON / 2
    bestc, bestd = None, 1e9
    for c in cnts:
        if cv2.contourArea(c) < 0.3 * np.pi * R * R or len(c) < 20:
            continue
        e = cv2.fitEllipse(c)
        d = np.hypot(e[0][0] - c0, e[0][1] - c0)
        if d < bestd:
            bestc, bestd = e, d
    if bestc is None or bestd > 0.2 * R:
        return ell
    # compose: new ellipse in rect coords -> back to img coords
    (cx, cy), (MA, ma), ang = ell
    a = np.deg2rad(ang)
    Rrot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    S = np.diag([2.0 * R / MA, 2.0 * R / ma])
    M2 = Rrot.T @ S @ Rrot
    Minv = np.linalg.inv(M2)
    t = np.array([CANON / 2, CANON / 2]) - M2 @ np.array([cx, cy])
    (rx, ry), (rMA, rma), rang = bestc
    # transform refined ellipse center back
    cen = Minv @ (np.array([rx, ry]) - t)
    # transform axes: approximate by mapping two endpoint vectors
    ra = np.deg2rad(rang)
    v1 = Minv @ (np.array([np.cos(ra), np.sin(ra)]) * rMA / 2)
    v2 = Minv @ (np.array([-np.sin(ra), np.cos(ra)]) * rma / 2)
    # new conic axes from v1,v2 (they may be non-orthogonal; use SVD)
    A = np.column_stack([v1, v2])
    U, sv, _ = np.linalg.svd(A)
    nMA, nma = 2 * sv[0], 2 * sv[1]
    nang = np.rad2deg(np.arctan2(U[1, 0], U[0, 0]))
    return (cen[0], cen[1]), (nMA, nma), nang


def get_rectified(img):
    ell = find_dial_ellipse(img)   # candidates already refined+verified
    if ell is None:
        return None
    return rectify(img, ell)


if __name__ == "__main__":
    import sys, os
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        name = os.path.splitext(os.path.basename(path))[0]
        out = get_rectified(img)
        if out is None:
            print(f"{name}: NO DIAL")
            continue
        cv2.imwrite(f"/tmp/rect_{name}.jpg", out)
        print(f"{name}: ok")
