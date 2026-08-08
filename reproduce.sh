#!/usr/bin/env bash
# End-to-end reproduction. ~25 min on 1 CPU. Checkpoints are skip-if-exists.
set -e
cd "$(dirname "$0")"
sha256sum -c PREREG.lock 2>/dev/null | head -1 || true
mkdir -p results figures
python3 src/run.py AB
python3 src/run.py AD
python3 src/multi.py MB
for i in 0 1 2 3 4 5 6 7; do python3 src/multi.py MC $i; done
for i in 0 1 2 3 4 5 6 7; do python3 src/run.py AC $i; done
python3 src/analyze.py
python3 src/analyze_multi.py
python3 src/figures.py
python3 src/fig_multi.py
