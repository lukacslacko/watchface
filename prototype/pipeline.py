"""Find + verify + canonicalize the dial. Entry point: locate_dial(img)."""
import cv2
import numpy as np

import dial
import ring


def locate_dial(img, top_k=12, debug=False):
    """Returns (rect, ell, ncc, phase) for the best verified dial, or None."""
    h, w = img.shape[:2]
    scale = dial.DOWN / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    red = dial._red_mask(small)
    dark = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)[1]

    cands = dial._candidates_threshold(gray, small) + dial._candidates_hough(gray, small)
    # mild centrality prior: the app shows a centering cross, and watch
    # photos in general put the dial near the middle of the frame
    sh, sw = gray.shape

    def centrality(e):
        d = np.hypot(e[0][0] - sw / 2, e[0][1] - sh / 2)
        return 1.0 / (1.0 + (2.2 * d / max(sh, sw)) ** 2)

    scored = [(s * centrality(e), e) for e in cands
              if (s := dial._score(e, gray, red, dark)) > 0]
    scored.sort(key=lambda x: -x[0])
    # dedupe near-identical candidates
    uniq = []
    for s, e in scored:
        if all(np.hypot(e[0][0] - u[1][0][0], e[0][1] - u[1][0][1]) > 0.1 * e[1][0]
               or abs(e[1][0] - u[1][1][0]) > 0.15 * e[1][0] for u in uniq):
            uniq.append((s, e))

    # cheap pre-screen: one marker correlation per candidate; junk dies here
    pre = []
    for s, e in uniq[:top_k]:
        full = (e[0][0] / scale, e[0][1] / scale), (e[1][0] / scale, e[1][1] / scale), e[2]
        try:
            rect0 = dial.rectify(img, full)
            _, d0 = ring.polar_darkness(rect0)
            ncc0, _, _ = ring.marker_ncc(d0)
        except Exception:
            continue
        if debug:
            print(f"  prescreen score={s:.3f} axes={e[1][0]:.0f}x{e[1][1]:.0f} ncc0={ncc0:.3f}")
        pre.append((ncc0, full))
    pre.sort(key=lambda x: -x[0])

    def refine(full):
        try:
            return ring.canonical_dial(img, full, debug=debug)
        except Exception:
            return None

    best = None
    deferred = []
    for ncc0, full in pre:
        if ncc0 < 0.22:
            deferred.append(full)
            continue
        r = refine(full)
        if r is None:
            continue
        rect, ell, ncc, rs, phase = r
        if best is None or ncc > best[2]:
            best = (rect, ell, ncc, phase)
        if ncc > 0.65:
            break
    # rescue pass: nothing convincing -> refine the top deferred candidates
    if (best is None or best[2] < 0.50) and deferred:
        for full in deferred[:3]:
            r = refine(full)
            if r is None:
                continue
            rect, ell, ncc, rs, phase = r
            if best is None or ncc > best[2]:
                best = (rect, ell, ncc, phase)
    if best is None or best[2] < 0.35:
        return None
    return best


if __name__ == "__main__":
    import sys, os
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        name = os.path.splitext(os.path.basename(path))[0]
        r = locate_dial(img, debug=("-v" in sys.argv))
        if r is None:
            print(f"{name}: NO DIAL")
            continue
        rect, ell, ncc, phase = r
        cv2.imwrite(f"/tmp/rect_{name}.jpg", rect)
        print(f"{name}: ncc={ncc:.3f}")
