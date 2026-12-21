#!/bin/sh
# Train the 3 seeds of the main model one after the other (one GPU). Re-running resumes unfinished runs.
cd "$(dirname "$0")"
for s in 0 1 2; do ${PYTHON:-python} train.py --config configs/transformer.yaml --seed $s --resume || exit 1; done
