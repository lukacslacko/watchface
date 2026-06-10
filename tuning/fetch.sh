#!/bin/sh
# Fetch captured watch photos + logs from the phone for annotation/tuning.
# Requires adb with the phone connected and USB debugging enabled.
set -e
cd "$(dirname "$0")"

PKG=io.github.lukacs.watchdrift
REMOTE="/sdcard/Android/data/$PKG/files"

mkdir -p data
echo "Pulling captures..."
adb pull "$REMOTE/captures" data/ || echo "  (no captures yet?)"
echo "Pulling logs..."
adb pull "$REMOTE/rawlog.jsonl" data/ 2>/dev/null || echo "  (no rawlog yet)"
adb pull "$REMOTE/measurements.jsonl" data/ 2>/dev/null || echo "  (no measurements yet)"

N=$(ls data/captures/*.jpg 2>/dev/null | wc -l | tr -d ' ')
echo "Done. $N photos in tuning/data/captures."
echo "Annotate with:  ../venv/bin/python annotate.py"
