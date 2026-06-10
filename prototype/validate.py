"""Run the full pipeline on all images; report watch time and offset vs the
filename (phone) timestamp. Offset is computed mod 12h, mapped to [-6h, 6h).

Two passes: first read everything, estimate the watch's minute-hand phase
(how far between minute marks the minute hand sits at second=0; a property of
how the watch was last set), then recompute minutes with that phase."""
import glob
import os
import sys

import cv2
import numpy as np

import pipeline
import reader


def circular_mean_frac(vals):
    """Mean of values in [0,1) treated as angles."""
    a = np.array(vals) * 2 * np.pi
    return (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / (2 * np.pi)) % 1.0


def confident(rec):
    return (rec['ncc'] > 0.65 and rec.get('resid', 99) < 6
            and rec['raw'].get('s') is not None
            and (rec.get('logo_agree') or rec.get('margin', 0) > 1.0))


def main(paths):
    recs = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        hh, mm, ss = int(name[9:11]), int(name[11:13]), int(name[13:15])
        img = cv2.imread(path)
        loc = pipeline.locate_dial(img)
        if loc is None:
            recs.append(dict(name=name, fail='NO DIAL'))
            continue
        rect, ell, ncc, phase = loc
        diag = {}
        t = reader.read_time(rect, phase, diag)
        if t is None:
            recs.append(dict(name=name, fail='NO HANDS', ncc=ncc))
            continue
        recs.append(dict(name=name, phone=hh * 3600 + mm * 60 + ss, ncc=ncc,
                         raw=diag['raw'], margin=diag.get('orient_margin', 0),
                         logo_agree=diag.get('logo_agree', False),
                         resid=diag.get('hour_resid_deg', 99),
                         swap=diag.get('swapped', False)))

    # pass 1: minute phase from confident readings
    fracs = [(r['raw']['am'] / 6.0 - r['raw']['s'] / 60.0) % 1.0
             for r in recs if 'raw' in r and confident(r)]
    mphase = circular_mean_frac(fracs) if fracs else 0.0
    print(f"# minute_phase = {mphase:.3f} min (from {len(fracs)} confident readings)\n")

    # pass 2: recompute m and h with calibrated phase
    for r in recs:
        if 'fail' in r:
            print(f"{r['name']}  {r['fail']}")
            continue
        am, ah, s = r['raw']['am'], r['raw']['ah'], r['raw']['s']
        if s is None:
            s = 0.0
        # wrap phase difference to [-0.5, 0.5)
        mf = am / 6.0 - s / 60.0 - mphase
        m = int(round(mf)) % 60
        h = int(round(ah / 30.0 - (m + s / 60.0) / 60.0)) % 12
        watch = h * 3600 + m * 60 + s
        off = (watch - r['phone']) % (12 * 3600)
        if off >= 6 * 3600:
            off -= 12 * 3600
        flag = 'ok ' if confident(r) else 'LOW'
        print(f"{r['name']}  watch={h:02d}:{m:02d}:{s:04.1f}  off={off:+8.1f}s"
              f"  [{flag}] ncc={r['ncc']:.2f} margin={r['margin']}"
              f" resid={r['resid']}{' SWAP' if r['swap'] else ''}")


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob("images/2023*.jpg"))
    main(paths)
