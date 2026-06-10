"""Read the time from a canonical rectified Mondaine dial.

Dial model (canonical 512x512, center C=256, dial radius R), verified on
real photos:
 - 12 hour markers spanning r ~ [0.74,0.94]R at every position; the marker
   at 12 is LONGER (extends inward to ~0.60R) and slightly wider.
 - date window sits INWARD of the 3 o'clock marker (r ~ [0.55,0.72]R).
 - MONDAINE / red-box logo block toward 12, red box at r ~ [0.30,0.45]R,
   about 5 degrees CCW of the 12 axis.
 - hour hand: wide baton, tip ~0.50R; minute hand: baton with a short
   counterweight tail, tip ~0.75-0.9R; second hand: thin red with lollipop
   disc centered ~0.65R and a red tail.

warpPolar angle increases clockwise on screen (y down), same as clock motion,
so polar-bin angle maps linearly to clock position once 12 is known."""
import cv2
import numpy as np

from dial import CANON, R
import ring

# Red SBB box angle relative to the 12 axis. Calibrated on 13 annotated
# 2026 captures (-29 +- 2) and re-measured on the 2023 set (-31 +- 2 once the
# one-marker orientation error there was corrected): the box sits almost
# exactly at the 11-marker direction.
LOGO_OFF_DEG = -30.0


def _ang_diff(a, b, period):
    d = (a - b) % period
    return min(d, period - d)


def red_mask_rect(rect):
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 70, 60), (14, 255, 255))
    m2 = cv2.inRange(hsv, (166, 70, 60), (180, 255, 255))
    return m1 | m2


def polar_map(img1ch):
    c = CANON / 2.0
    return cv2.warpPolar(img1ch, (ring.NR, ring.NA), (c, c), R * ring.RMAX,
                         cv2.WARP_POLAR_LINEAR)


def _rbin(rfrac):
    return int(rfrac / ring.RMAX * ring.NR)


def _smooth_circ(x, sigma_bins):
    n = len(x)
    k = cv2.getGaussianKernel(int(6 * sigma_bins) | 1, sigma_bins).ravel()
    k = k.astype(np.float32)
    return np.convolve(np.tile(x, 3), k, 'same')[n:2 * n]


def find_second_axis(rect):
    """Polar angle bin of the second hand (toward lollipop) + blob area."""
    red = red_mask_rect(rect)
    yy, xx = np.nonzero(red)
    if len(xx) < 30:
        return None, 0
    c = CANON / 2.0
    r = np.hypot(xx - c, yy - c)
    sel = (r > 0.50 * R) & (r < 0.82 * R)
    if sel.sum() < 30:
        return None, 0
    m = np.zeros(red.shape, np.uint8)
    m[yy[sel], xx[sel]] = 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[i, cv2.CC_STAT_AREA])
    cxb, cyb = cent[i]
    ang = np.degrees(np.arctan2(cyb - c, cxb - c)) % 360.0
    return ang / 360.0 * ring.NA, area


def darkness_map(rect):
    """Polar darkness with red (second hand, logo) removed."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    red = cv2.dilate(red_mask_rect(rect), np.ones((7, 7), np.uint8))
    g = gray.copy()
    g[red > 0] = 255
    pg = polar_map(g).astype(np.float32)
    med = np.median(pg, axis=0, keepdims=True)
    d = np.clip(med - pg, 0, None)
    return np.clip(d - 18, 0, None)


def hand_component(rect):
    """Binary cartesian mask of the dark component connected to the center
    pivot -- the hour+minute hands (plus whatever dark print they touch).
    Static text/markers/date are not connected to the center. The red second
    hand is dark in grayscale too, so it is excluded explicitly; only its
    thin stem is kept as a bridge where it crosses the black hands."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    red = red_mask_rect(rect)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fat = cv2.morphologyEx(red, cv2.MORPH_OPEN, k)       # lollipop disc
    thin = cv2.dilate(cv2.subtract(red, fat), np.ones((3, 3), np.uint8))
    c = int(CANON / 2)
    ys, xs = np.mgrid[0:CANON, 0:CANON]
    rr = np.hypot(xs - c, ys - c)
    dial_px = gray[(rr < 0.95 * R) & (red == 0)]
    t = np.median(dial_px) - 45
    B = ((gray < t) & (rr < 0.97 * R)).astype(np.uint8)
    B[fat > 0] = 0                       # lollipop is not a bridge
    B[thin > 0] = 1                      # stem bridges cuts across hands
    B[rr < 0.06 * R] = 1                 # the pivot hub always connects the
                                         # hands (it may be red and "fat")
    B = cv2.morphologyEx(B, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(B)
    disc = (rr < 0.07 * R) & (B > 0)
    if not disc.any():
        return None
    vals, cnts = np.unique(lab[disc], return_counts=True)
    main = vals[np.argmax(cnts)]
    if main == 0:
        return None
    return (lab == main).astype(np.uint8)


def hand_maps(rect, d):
    """(pc, dc, redp): polar component mask, red-free darkness inside it,
    and the polar mask of red-removed pixels (second hand) -- cells where a
    black hand may be hidden under the second hand."""
    C = hand_component(rect)
    if C is None:
        return None, None, None
    pc = polar_map(C * 255).astype(np.float32) / 255.0
    dc = d * (pc > 0.3)        # d is red-whitened: stem itself has no weight
    red = cv2.dilate(red_mask_rect(rect), np.ones((7, 7), np.uint8))
    redp = polar_map(red).astype(np.float32) > 127
    return pc, dc, redp


def find_hand_bins(pc, dc, diag=None, ignore=None, skip=None):
    """Hour/minute hand directions in polar bins, from the center-connected
    dark component. `ignore`: boolean polar mask of cells to disregard
    entirely (neither evidence nor gap), e.g. the date window sector.
    Returns list of (bin, reach, strength); reach is measured inside
    [0.12R, 0.73R] (below the marker ring) with a gap rule, so the minute
    hand reads ~0.73 and the hour hand ~0.5 regardless of what dark print
    either touches."""
    NA = ring.NA
    if dc is None:
        return []
    # hands are the darkest content of the component; a relative cut drops
    # broad soft shadows that can bridge into the component. Reach is still
    # measured on the raw map (the cut may punch gaps along a hand).
    dcraw = dc
    nz = dc[dc > 0]
    tcut = 0.35 * np.percentile(nz, 95) if len(nz) else 0.0
    dc = dc * (dc > tcut)
    dcm = dc.copy()
    if ignore is not None:
        dcm[ignore] = 0
    rbins = np.arange(ring.NR, dtype=np.float32)
    rfrac = rbins * ring.RMAX / ring.NR
    j0, j1 = _rbin(0.12), _rbin(0.97)
    E = (dcm[:, j0:j1] * rfrac[j0:j1]).sum(axis=1)
    Es = _smooth_circ(E, 3)
    if Es.max() <= 0:
        return []

    order = np.argsort(Es)[::-1]
    peaks = []
    for b in order:
        if Es[b] < 0.15 * Es[order[0]] or len(peaks) == 3:
            break
        if all(_ang_diff(b, p, NA) > NA * 14 // 360 for p in peaks):
            peaks.append(int(b))

    r3w = rfrac ** 3   # steep radial weight: emphasizes the tip, suppresses
                       # the shared wedge near the pivot where hands merge

    def refine(b, ra=None, rb=None):
        win = 10       # narrow: hands are >=14 deg apart, avoid the neighbor
        ja = _rbin(ra) if ra else j0
        jb = _rbin(rb) if rb else j1
        rel = (np.arange(-win, win + 1) + int(round(b))) % NA
        W = (dcm[rel, ja:jb] * r3w[ja:jb]).sum(axis=1)
        off = np.arange(-win, win + 1)
        return (b + (W * off).sum() / (W.sum() + 1e-9)) % NA

    gap_lim = _rbin(0.06)

    def reach(b):
        rel = [(int(round(b)) + o) % NA for o in range(-2, 3)]
        ray = (dcraw[rel, :] > 8).max(axis=0)
        sk = (ignore[rel, :].max(axis=0) if ignore is not None
              else np.zeros(ring.NR, bool))
        if skip is not None:
            # red-removed cells (second hand overlay): neither dark nor a gap
            sk = sk | skip[rel, :].max(axis=0)
        last = _rbin(0.18)
        gap = 0
        for j in range(_rbin(0.18), _rbin(0.73)):
            if sk[j]:
                continue
            if ray[j]:
                last, gap = j, 0
            else:
                gap += 1
                if gap > gap_lim:
                    break
        return last / ring.NR * ring.RMAX

    out = [(refine(b), reach(b), float(Es[b])) for b in peaks]
    out = [h for h in out if h[1] > 0.30]   # drop counterweight tails
    out.sort(key=lambda t: -t[2])
    out = out[:2]
    # second pass: re-refine each hand over its own radial span, away from
    # the pivot wedge / the other hand's base (cuts minute-angle noise)
    out = [(refine(b, 0.34, 0.95) if r > 0.64 else refine(b, 0.15, 0.60),
            r, s) for b, r, s in out]
    if diag is not None:
        diag['hands_raw'] = [(round(a * 360 / NA, 1), round(r, 2), round(s, 1))
                             for a, r, s in out]
    return out


def date_sector_mask(bin12):
    """Boolean polar mask of the date window sector (inward of the 3 marker),
    where black date digits could masquerade as hand evidence."""
    NA = ring.NA
    m = np.zeros((NA, ring.NR), bool)
    th = (np.arange(NA) - bin12) % NA * 360.0 / NA
    rows = ((th - 72.0) % 360.0) < 36.0          # clock 72..108 deg
    m[np.ix_(rows, np.arange(_rbin(0.50), _rbin(0.72)))] = True
    return m


def find_logo_blob(rect, sec_bin):
    """The red SBB box as a COMPACT connected blob in the logo annulus.
    Compactness rejects red glare streaks on the crystal (radially elongated)
    that fooled the previous angular-profile method. Returns
    (angle_bins, strength); strength scaled to match the old profile units."""
    NA = ring.NA
    red = red_mask_rect(rect).copy()
    c = CANON / 2.0
    if sec_bin is not None:
        # erase the second hand's stem/tail line so the box does not merge
        # with it into one (rejected) component
        th = sec_bin * 2 * np.pi / NA
        for sgn in (1.0, -1.0):
            x2 = int(c + sgn * 0.95 * R * np.cos(th))
            y2 = int(c + sgn * 0.95 * R * np.sin(th))
            cv2.line(red, (int(c), int(c)), (x2, y2), 0, 14)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(red)
    best_ang, best_s = 0, 0.0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not 60 <= area <= 2500:
            continue
        cx, cy = cent[i]
        r = np.hypot(cx - c, cy - c)
        if not 0.26 * R <= r <= 0.50 * R:
            continue
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if np.hypot(w, h) > 0.26 * R:      # streaks/hands are elongated
            continue
        ang = np.degrees(np.arctan2(cy - c, cx - c)) % 360.0
        b = ang / 360.0 * NA
        if sec_bin is not None:
            if (_ang_diff(b, sec_bin, NA) < NA * 7 // 360 or
                    _ang_diff(b, sec_bin + NA / 2, NA) < NA * 7 // 360):
                continue                    # second hand stem/tail
        s = area / 4.0
        if s > best_s:
            best_ang, best_s = int(round(b)) % NA, s
    return best_ang, best_s


def find_orientation(rect, d, phase_bins, sec_bin, hand_bins, diag=None):
    """Which comb position is 12? Cues: long+wide 12 marker, red logo at
    LOGO_OFF_DEG from the 12 axis. Hand directions are excluded from marker
    measurements. Returns bin12."""
    NA = ring.NA
    P = d[:, _rbin(0.74):_rbin(0.94)].mean(axis=1)     # marker band
    X = d[:, _rbin(0.60):_rbin(0.715)].mean(axis=1)    # inner-extension band
    T12 = d[:, _rbin(0.40):_rbin(0.56)].mean(axis=1)   # MONDAINE text band
    T6 = d[:, _rbin(0.33):_rbin(0.50)].mean(axis=1)    # AUTOMATIC text band
    idx = np.arange(NA)
    blocked = np.zeros(12, bool)
    # bins contaminated by a long hand (minute; the hour hand stops ~0.5R)
    contam = np.zeros(NA, bool)
    for hb, reach, _ in hand_bins:
        if reach > 0.55:
            contam[(np.minimum(np.abs(idx - hb), NA - np.abs(idx - hb))
                    <= NA * 9 // 360)] = True
    for i in range(12):
        c = (phase_bins + i * NA // 12) % NA
        for hb, reach, _ in hand_bins:
            if reach > 0.55 and _ang_diff(c, hb, NA) < NA * 13 // 360:
                blocked[i] = True
        if sec_bin is not None and _ang_diff(c, sec_bin, NA) < NA * 6 // 360:
            blocked[i] = True

    widths = np.zeros(12)
    exts = np.zeros(12)
    for i in range(12):
        c = (phase_bins + i * NA // 12) % NA
        win = (np.minimum(np.abs(idx - c), NA - np.abs(idx - c)) <= 15)
        loc = P[win]
        widths[i] = (loc > 0.5 * loc.max()).sum() if loc.max() > 0 else 0
        win8 = (np.minimum(np.abs(idx - c), NA - np.abs(idx - c)) <= 8) & ~contam
        if win8.sum() < 6:
            blocked[i] = True
            exts[i] = 0.0
        else:
            exts[i] = X[win8].mean()

    # dial-print text: MONDAINE block toward 12, AUTOMATIC toward 6
    text12 = np.zeros(12)
    text6 = np.zeros(12)
    for i in range(12):
        c = (phase_bins + i * NA // 12) % NA
        w12 = (np.minimum(np.abs(idx - c), NA - np.abs(idx - c))
               <= NA * 25 // 360) & ~contam
        c6 = (c + NA // 2) % NA
        w6 = (np.minimum(np.abs(idx - c6), NA - np.abs(idx - c6))
              <= NA * 22 // 360) & ~contam
        text12[i] = T12[w12].mean() if w12.sum() > NA * 20 // 360 else 0.0
        text6[i] = T6[w6].mean() if w6.sum() > NA * 18 // 360 else 0.0

    logo_ang, logo_strength = find_logo_blob(rect, sec_bin)

    def norm(v):
        ok = v[~blocked]
        if len(ok) < 6:
            ok = v
        med = np.median(ok)
        rng = ok.max() - med + 1e-6
        return np.clip((v - med) / rng, 0, 1.0)

    wn, en = norm(widths), norm(exts)
    tn12, tn6 = norm(text12), norm(text6)
    # the logo is the most reliable cue when clearly present: scale weight
    w_logo = 2.0 * min(logo_strength / 30.0, 1.0)
    w_logo += 1.5 * min(max(logo_strength - 40.0, 0.0) / 40.0, 1.0)
    scores = np.zeros(12)
    for h12 in range(12):
        sc = 0.0
        if not blocked[h12]:
            sc += 1.0 * en[h12] + 0.5 * wn[h12]
        i3 = (h12 + 3) % 12
        if not blocked[i3]:
            sc += 0.8 * en[i3]          # date digits inward of the 3 marker
        sc += 0.5 * tn12[h12] + 0.5 * tn6[h12]   # dial text at 12 and 6
        if logo_strength > 5.0:
            c12 = (phase_bins + h12 * NA // 12) % NA
            target = (c12 + LOGO_OFF_DEG / 360.0 * NA) % NA
            dd_deg = _ang_diff(logo_ang, target, NA) * 360.0 / NA
            sc += max(0.0, 1.0 - dd_deg / 12.0) * w_logo
        scores[h12] = sc
    h12 = int(np.argmax(scores))
    srt = np.sort(scores)
    margin = float(srt[-1] - srt[-2])
    c12 = (phase_bins + h12 * NA // 12) % NA
    target = (c12 + LOGO_OFF_DEG / 360.0 * NA) % NA
    logo_agree = bool(logo_strength > 15.0
                      and _ang_diff(logo_ang, target, NA) * 360.0 / NA < 8.0)
    if diag is not None:
        diag['orient'] = dict(
            widths=widths.tolist(), exts=[round(float(e), 1) for e in exts],
            blocked=blocked.tolist(), logo_ang=logo_ang,
            logo_strength=round(logo_strength, 1),
            scores=[round(float(s), 2) for s in scores], h12=h12)
        diag['orient_margin'] = round(margin, 2)
        diag['logo_agree'] = logo_agree
    return (phase_bins + h12 * NA // 12) % NA


def clock_angle(bin_theta, bin12):
    return ((bin_theta - bin12) % ring.NA) * 360.0 / ring.NA


def read_time(rect, phase_bins, diag_out=None, minute_phase=0.0):
    """Returns (h, m, s) with h in 0..11, or None.

    minute_phase: calibrated offset (in minutes, 0..1) of the minute hand
    relative to the second hand -- how the watch was set. The minute hand of
    this watch sits at (m + s/60 + minute_phase) * 6 degrees."""
    diag = {}
    d = darkness_map(rect)
    sec_bin, sec_area = find_second_axis(rect)
    diag['sec_area'] = sec_area
    pc, dc, redp = hand_maps(rect, d)
    hands = find_hand_bins(pc, dc, diag, skip=redp)       # coarse
    bin12 = find_orientation(rect, d, phase_bins, sec_bin, hands, diag)
    if dc is not None:
        hands = find_hand_bins(pc, dc, diag, skip=redp,
                               ignore=date_sector_mask(bin12))  # date-safe
    if diag_out is not None:
        diag_out.update(diag)
    if not hands:
        return None
    s = clock_angle(sec_bin, bin12) / 6.0 if sec_bin is not None else None

    # the phase is circular: 0.85 means the hand sits 0.15 min BEHIND the
    # mark, so wrap to [-0.5, 0.5) before subtracting
    mph = ((minute_phase + 0.5) % 1.0) - 0.5

    def solve(am, ah):
        """Time from minute/hour clock angles (+ known seconds)."""
        if s is not None:
            m = int(round(am / 6.0 - s / 60.0 - mph)) % 60
            ss = s
        else:
            m, ss = int(am / 6.0) % 60, 0.0
        h = int(round(ah / 30.0 - (m + ss / 60.0) / 60.0)) % 12
        resid = _ang_diff(ah, (h + (m + ss / 60.0) / 60.0) * 30.0, 360.0)
        return h, m, ss, resid

    if len(hands) == 1:
        a = clock_angle(hands[0][0], bin12)
        h, m, ss, resid = solve(a, a)
        diag['raw'] = dict(am=round(a, 2), ah=round(a, 2),
                           s=round(s, 2) if s is not None else None)
    else:
        # reach inside [0.18R, 0.73R]: minute hand ~0.73, hour hand ~0.5.
        # One long + one short -> deterministic assignment. Otherwise fall
        # back to residual arbitration, including an "overlapping hands"
        # hypothesis (strongest peak is both hands, other peak is junk).
        long_h = [hh for hh in hands if hh[1] > 0.64]
        short_h = [hh for hh in hands if hh[1] <= 0.64]
        if len(long_h) == 1 and len(short_h) == 1:
            bam = clock_angle(long_h[0][0], bin12)
            bah = clock_angle(short_h[0][0], bin12)
            best = solve(bam, bah)
        else:
            # reach inconclusive: the minute hand is reliably the stronger
            # peak (longer baton = more radius-weighted dark mass)
            am1 = clock_angle(hands[0][0], bin12)
            ah1 = clock_angle(hands[1][0], bin12)
            best, bam, bah = solve(am1, ah1), am1, ah1
            r3 = solve(am1, am1)        # strongest peak is both hands
            if r3[3] + 2.0 < best[3]:
                best, bam, bah = r3, am1, am1
                diag['overlap'] = True
            diag['ambiguous'] = True
        h, m, ss, resid = best
        diag['raw'] = dict(am=round(bam, 2), ah=round(bah, 2),
                           s=round(s, 2) if s is not None else None)
    diag['hour_resid_deg'] = round(resid, 2)
    if diag_out is not None:
        diag_out.update(diag)
    return h, m, ss


if __name__ == "__main__":
    import sys, os
    import pipeline
    for path in sys.argv[1:]:
        if path.startswith('-'):
            continue
        img = cv2.imread(path)
        name = os.path.splitext(os.path.basename(path))[0]
        loc = pipeline.locate_dial(img)
        if loc is None:
            print(f"{name}: NO DIAL")
            continue
        rect, ell, ncc, phase = loc
        diag = {}
        t = read_time(rect, phase, diag)
        if t is None:
            print(f"{name}: dial ok (ncc={ncc:.2f}) but hands not found {diag}")
            continue
        h, m, s = t
        print(f"{name}: {h:02d}:{m:02d}:{s:04.1f}  ncc={ncc:.2f} "
              f"resid={diag['hour_resid_deg']}"
              + (f"  diag={diag}" if '-v' in sys.argv else ''))
