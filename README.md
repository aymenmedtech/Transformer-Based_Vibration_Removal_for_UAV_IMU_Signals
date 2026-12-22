# Transformer-Based Vibration Removal for UAV IMU Signals

This repository contains the CS495 project pipeline: prepared flight and vibration
inputs, paired-window generation, a Transformer denoiser and fault head, comparison
models, training artifacts, and an offline Streamlit demo.

## Project layout

```text
app.py                         Offline Streamlit demo; CPU checkpoint inference
DEMO.md                        Step-by-step guide for presenting the project
configs/                       Shared contract and Transformer/ablation configs
data/processed/                Prepared inputs and generated shards (local data)
docs/architecture_and_training.md
eval/                           Hana's evaluation and drone test: scripts, results, report tables and figures
notebooks/                     Final Deliverable 2 and comparison notebooks
checkpoints/                   Transformer seeds and available baseline checkpoints
results/                        Training curves, evaluation summaries, and baseline results
scripts/build_data.py           Rebuild paired train/validation/test datasets
scripts/quick_eval.py           Protocol-checked denoising and attitude-drift evaluation
scripts/plot_curves.py          Recreate the training-curve figure
src/                            Data, injection, vibration, loss, and model implementations
tests/                          Focused offline-demo tests
train.py                        Shared model training with resume and smoke-test options
```

The large source recordings and generated shards are local data, not source code.
The prepared clean IMU arrays and vibration library are staged under
`data/processed/`; the reference metadata from Deliverable 2 is in
`data/processed/reference/`. The prior overlapping-frequency generated shards are
preserved under `data/processed/legacy_frequency_overlap_v1/`. Raw source archives
remain outside this repository.

## Setup

Use a Python version supported by the pinned PyTorch build (the Colab runtime used
for training is compatible). Install the pinned environment:

```powershell
python -m pip install -r requirements.txt
```

Run the offline demo and focused tests:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
python -m unittest discover -s tests -v
```

The demo works without internet or a GPU. Without a checkpoint it uses synthetic
signals and a clearly labeled low-pass baseline; uploading one of the Transformer
checkpoints runs the trained model on CPU.

## Rebuild and train

From the repository root, rebuild the paired dataset, run the one-epoch pipeline
smoke test, and train one seed:

```powershell
python scripts/build_data.py
python train.py --config configs/transformer.yaml --smoke
python train.py --config configs/transformer.yaml --seed 0 --resume
```

Training expects the 960 Hz clean signal, clip mask, vibration library, and source
roles in `data/processed/`. `build_data.py` checks stable window metadata and
normalization against the saved Deliverable 2 references, validates that the persisted
block split is a complete, disjoint partition, and writes a protocol manifest only after
a successful build. It writes the train/validation and three test sets there; these
generated shards are intentionally not committed.

The current data protocol keeps generator fundamentals disjoint: nominal train
frequencies are 50/80/110 Hz and test frequencies are 65/95/130 Hz, each with ±5%
jitter. The previous ±20% ranges overlapped. All checked-in checkpoints
(`transformer_seed0-2`, `cnn_ae_seed42`, `bigru_seed42`, and the two ablations
`transformer_nofreq_seed0` and `transformer_nofault_seed0`) were retrained on this
corrected protocol (version 2), and every table in `results/` and `eval/` was
regenerated from them. `cnn_ae_deliverable2_best.pt` is the Deliverable 2 model, kept
for reference only.

Main results on version 2 (SNR gain in dB, higher is better; Transformer is the mean of 3 seeds):

| Test set | Notch + low-pass | CNN AE | BiGRU | Transformer | Transformer, no freq. loss | Transformer, no fault head |
|---|---|---|---|---|---|---|
| test_main (all cases) | 6.4 | 12.0 | 16.1 | 15.3 ± 0.0 | 13.6 | 16.3 |
| test_unseen_freq (65/95/130 Hz) | 14.1 | 17.8 | 20.5 | 23.9 ± 0.1 | 19.7 | 25.4 |
| test_unseen_source (fan + held-out bearing) | 3.7 | 9.6 | 12.2 | 13.0 ± 0.1 | 11.5 | 14.1 |

Fault-class F1 on test_main: Transformer 0.79 ± 0.02, BiGRU 0.53. Full tables:
`eval/tables/`, `results/quick_summary.csv` (Transformer), `results/ablation_summary.csv`.

The available model registry supports `transformer`, `cnn_ae`, and `bigru`; matching
shared-training configs are in `configs/`, while the Transformer ablation configs remove
the frequency loss or fault head. The comparison notebook documents the original
comparison runs. Train the baselines with `python train.py --config configs/cnn_ae.yaml`
or `python train.py --config configs/bigru.yaml`. Evaluate compatible checkpoints and
recreate Transformer curves with:

```powershell
python scripts/quick_eval.py checkpoints/transformer_seed0.pt checkpoints/transformer_seed1.pt checkpoints/transformer_seed2.pt
python scripts/plot_curves.py transformer
```

`quick_eval.py` safely loads compatible checkpoints and requires matching dataset
protocol metadata. It reports physical-unit RMSE, SNR gain, per-class Fault F1,
fault-boundary error (100 ms matching tolerance), and continuous attitude drift against
ground-truth quaternions at 1/10/80-second horizons. Continuous inference uses overlap-add
over an 80-second contiguous test segment at 5 dB SNR for each held-out nominal frequency.

The report's architecture/training section is in `docs/architecture_and_training.md`.
The final data-preparation and comparison notebooks are under `notebooks/`.
