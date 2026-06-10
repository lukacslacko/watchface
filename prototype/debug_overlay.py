"""Visual debugging: overlay detected 12-axis, hands and second hand."""
import os
import sys

import cv2
import numpy as np

import dial
import ring
import reader
import pipeline


def overlay(path):
    name = os.path.splitext(os.path.basename(path))[0]
    img = cv2.imread(path)
    loc = pipeline.locate_dial(img)
    if loc is None:
        return None, f"{name}: NO DIAL"
    rect, ell, ncc, phase = loc
    diag = {}
    t = reader.read_time(rect, phase, diag)
    d = reader.darkness_map(rect)
    sec_bin, _ = reader.find_second_axis(rect)
    pc, dc, redp = reader.hand_maps(rect, d)
    hands = reader.find_hand_bins(pc, dc, skip=redp)
    bin12 = reader.find_orientation(rect, d, phase, sec_bin, hands)

    vis = rect.copy()
    c = dial.CANON / 2
    R = dial.R

    def ray(bin_a, rfrac, color, w):
        th = bin_a * 2 * np.pi / ring.NA
        cv2.line(vis, (int(c), int(c)),
                 (int(c + rfrac * R * np.cos(th)), int(c + rfrac * R * np.sin(th))),
                 color, w)

    ray(bin12, 1.0, (255, 128, 0), 2)                    # 12 axis: blue-ish
    for hb, reach, s in hands:
        ray(hb, reach, (0, 255, 0), 1)
        cv2.putText(vis, f"{reach:.2f}", (int(c + 0.5 * R * np.cos(hb * 2 * np.pi / ring.NA)) + 4,
                    int(c + 0.5 * R * np.sin(hb * 2 * np.pi / ring.NA))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    if sec_bin is not None:
        ray(sec_bin, 0.85, (0, 0, 255), 1)
    label = f"{name[9:]}"
    if t:
        label += f" {t[0]:02d}:{t[1]:02d}:{t[2]:04.1f}"
    cv2.putText(vis, label, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return vis, f"{name}: {t} ncc={ncc:.2f} diag={diag.get('orient_margin')}"


if __name__ == "__main__":
    tiles = []
    for p in sys.argv[1:]:
        v, msg = overlay(p)
        print(msg)
        if v is not None:
            tiles.append(cv2.resize(v, (256, 256)))
    if tiles:
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        grid = np.zeros((rows * 256, cols * 256, 3), np.uint8)
        for i, tt in enumerate(tiles):
            r, cc = divmod(i, cols)
            grid[r * 256:(r + 1) * 256, cc * 256:(cc + 1) * 256] = tt
        cv2.imwrite('/tmp/debug_grid.jpg', grid)
        print("wrote /tmp/debug_grid.jpg")
