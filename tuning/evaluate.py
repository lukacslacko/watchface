#!/usr/bin/env python
"""Evaluate the prototype pipeline against annotated ground truth.

Usage: ../venv/bin/python evaluate.py   (from tuning/)
Prints per-image errors and a summary; writes debug overlays for failures.
"""
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prototype"))

import pipeline as pl
import reader as rd


def main():
    ann = {}
    for line in open(os.path.join(HERE, "annotations.jsonl")):
        o = json.loads(line)
        ann[o["file"]] = o

    rows = []
    for name in sorted(ann):
        a = ann[name]
        if a.get("unreadable"):
            continue
        path = os.path.join(HERE, "data", "captures", name)
        if not os.path.exists(path):
            continue
        img = cv2.imread(path)
        loc = pl.locate_dial(img)
        if loc is None:
            print(f"{name}  NO DIAL  (true {a['h']}:{a['m']:02d}:{a['s']:04.1f})")
            rows.append(dict(name=name, fail=True))
            continue
        rect, ell, ncc, phase = loc
        diag = {}
        t = rd.read_time(rect, phase, diag, minute_phase=0.85)
        if t is None:
            print(f"{name}  NO HANDS  (true {a['h']}:{a['m']:02d}:{a['s']:04.1f})")
            rows.append(dict(name=name, fail=True))
            continue
        h, m, s = t
        read_sec = h * 3600 + m * 60 + s
        true_sec = (a["h"] % 12) * 3600 + a["m"] * 60 + a["s"]
        err = (read_sec - true_sec) % (12 * 3600)
        if err >= 6 * 3600:
            err -= 12 * 3600
        # decompose: marker error k, then minute, then seconds
        k = round(err / 3905.0)
        rem = err - k * 3905.0
        jm = round(rem / 60.0)
        es = rem - jm * 60.0
        o = diag.get("orient", {})
        print(f"{name}  read {h}:{m:02d}:{s:04.1f}  true {a['h']%12}:{a['m']:02d}:"
              f"{a['s']:04.1f}  err={err:+8.1f}s  k={k:+d} m={jm:+d} ds={es:+5.2f}s"
              f"  ncc={ncc:.2f} margin={diag.get('orient_margin')}"
              f" resid={diag.get('hour_resid_deg')}"
              f"{' AMB' if diag.get('ambiguous') else ''}"
              f"{' OVL' if diag.get('overlap') else ''}"
              f"{' SWAP' if diag.get('swapped') else ''}")
        if "-v" in sys.argv:
            print("   orient:", {kk: o.get(kk) for kk in
                                 ("h12", "scores", "logo_ang", "logo_strength",
                                  "widths", "exts", "blocked")})
            print("   hands:", diag.get("hands_raw"), "raw:", diag.get("raw"))
        rows.append(dict(name=name, k=k, jm=jm, es=es, err=err))

    ok = [r for r in rows if not r.get("fail")]
    good = [r for r in ok if r["k"] == 0 and r["jm"] == 0]
    print(f"\n{len(good)}/{len(rows)} exact (orientation+minute);"
          f" marker errors: {[r['k'] for r in ok if r['k']]}")
    if good:
        import statistics
        ds = [r["es"] for r in good]
        print(f"second-hand error over exact reads: "
              f"mean {statistics.mean(ds):+.2f}s  stdev "
              f"{statistics.pstdev(ds):.2f}s  max |{max(abs(d) for d in ds):.2f}|s")


if __name__ == "__main__":
    main()
