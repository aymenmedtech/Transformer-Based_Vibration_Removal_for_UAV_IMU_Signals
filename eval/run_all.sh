#!/usr/bin/env bash
# Regenerates every result, table and figure of Hana's part. ROOT = the project root, by default the repository
# this folder is in (src/, checkpoints/, data/processed/ with the shards from scripts/build_data.py and quat_960.npy).
set -e
ROOT=$(cd "${1:-$(dirname "$0")/..}" && pwd)
cd "$(dirname "$0")/scripts"
# cnn_ae_deliverable2_best.pt = Deliverable 2 cnn_ae_best.pt (tables only, reported as cnn_ae_d2); cnn_ae_seed42.pt / bigru_seed42.pt = Selima's final models
CK="checkpoints/cnn_ae_seed42.pt checkpoints/transformer_seed0.pt checkpoints/transformer_seed1.pt checkpoints/transformer_seed2.pt"
BIGRU=""; [ -f "$ROOT/checkpoints/bigru_seed42.pt" ] && BIGRU="checkpoints/bigru_seed42.pt"
python evaluate.py --root "$ROOT" --method no_filter --method classical $CK checkpoints/cnn_ae_deliverable2_best.pt $BIGRU
python merge_results.py
python overlap_analysis.py
python drone_test.py --root "$ROOT" $CK $BIGRU
