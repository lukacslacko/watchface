# WatchDrift — track how fast/slow your watch runs from photos

Photograph your Mondaine SBB watch with the Android app; it reads the exact
displayed time (to the second) offline, compares it with the phone clock, and
logs the offset over time so the drift rate (seconds/day) can be measured.

## Layout

- `prototype/` — Python/OpenCV reference pipeline, developed and validated
  against the 57 photos in `images/`.
  - `dial.py` — dial ellipse detection + affine rectification to a canonical
    512×512 dial.
  - `ring.py` — 12-marker comb correlation: verifies a candidate really is the
    dial and refines center/scale by maximizing the marker NCC.
  - `reader.py` — reads the time from the canonical dial.
  - `validate.py` — runs everything against `images/`, comparing with the
    filename timestamps; prints per-image offsets.
  - `debug_overlay.py` — draws detected 12-axis/hands for visual debugging.
- `android/` — the app (Kotlin, CameraX, OpenCV 4.10 from Maven Central).
  `WatchCore.kt` is a line-by-line port of the prototype.
- `porttest/` — desktop JVM harness that compiles the *same* `WatchCore.kt`
  against desktop OpenCV and runs it over `images/`, to prove the port matches
  the Python reference.

## Algorithm

1. **Find the dial**: bright-blob threshold sweep + Hough circles propose
   ellipse candidates; each is scored by interior appearance (brightness, red
   second-hand pixels, dark bar fraction).
2. **Verify + refine**: the candidate is affine-rectified to a circle; a comb
   template of the 12 hour markers is correlated against the polar darkness
   profile. Grid search on the center and a radial-scale scan maximize the
   marker NCC — this both rejects false dials and calibrates center/scale.
3. **Second hand**: red HSV mask; the lollipop blob in the 0.50–0.82 R annulus
   gives the seconds to ~±1 s.
4. **Hour/minute hands**: the only dark structures *connected to the center
   pivot* (connected component, with the red stem bridging cuts) — dial text,
   date digits and markers don't touch the center. Hand angles come from an
   r²-weighted angular centroid (sub-degree); minute vs hour is decided by
   radial reach (capped below the marker ring), falling back to peak strength.
5. **Orientation (where is 12?)**: the 12-marker is longer/wider than the
   others, the date window sits inward of the 3-marker, and the red logo box
   sits ~5° CCW of the 12 axis. Cues are fused with hand-contaminated marker
   positions excluded.
6. **Solve**: seconds from the second hand; minute = round(minuteAngle/6 −
   s/60 − minutePhase) where *minutePhase* is the calibrated offset of the
   minute hand vs the second hand (a property of how the watch was last set);
   hour from the hour hand, cross-checked against the minute (residual is a
   confidence signal).

## Validation results (the May–July 2023 photo set)

The watch was ~1h05m ahead of the phone. Confident readings agree to **±1.5 s**
within sessions; session offsets:

| date  | offset (watch − phone) |
|-------|------------------------|
| 05-29 | +3886.5 s |
| 05-30 | +3895 s |
| 05-31 | +3901 s |
| 06-26 | +3896 s |
| 07-13 | +3950 s |

i.e. ≈ +8 s/day while worn at the end of May. Glare-heavy or extremely oblique
shots are rejected or flagged low-confidence rather than mis-read.

## Building the app

```sh
cd android
JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home" \
ANDROID_HOME=~/Library/Android/sdk \
gradle assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
adb install app/build/outputs/apk/debug/app-debug.apk
```

Usage: point the camera at the watch (flat, filling the frame, no glare),
tap the shutter. The app shows the rectified dial, the detected watch time,
the phone time and the offset; save it to the log. The History screen shows
all measurements, the per-interval rate, a least-squares drift in s/day, and
can export the JSONL log. The ±60 s minute ambiguity near rounding boundaries
is resolved automatically by snapping to recent offset history (the watch
can't jump a minute between nearby measurements).

## Tuning loop (annotating real captures)

The app saves every analyzed photo plus a raw-reading log on the phone
(`Android/data/io.github.lukacs.watchdrift/files/`). To collect ground truth:

```sh
cd tuning
./fetch.sh                       # adb pull photos + logs -> tuning/data/
../venv/bin/python annotate.py   # open http://localhost:8765
```

The annotation UI shows each photo (click to zoom) with the pipeline's
rectified dial and prefilled reading; correct it to the true displayed time
and Save. Annotations land in `tuning/annotations.jsonl`, ready to drive
algorithm tuning against `tuning/data/captures/`.

## Running the prototype / port test

```sh
python3 -m venv venv && venv/bin/pip install opencv-python-headless numpy
cd prototype && ../venv/bin/python validate.py ../images/2023*.jpg

cd porttest
JAVA_HOME=... gradle run --args="$(ls ../images/2023*.jpg | tr '\n' ' ')"
```
