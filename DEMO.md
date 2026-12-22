# Presenting the project (demo guide)

Everything below runs on a normal laptop, without a GPU or internet once installed.

## 1. Get the code and install (once, the day before)

```powershell
git clone https://github.com/aymenmedtech/Transformer-Based_Vibration_Removal_for_UAV_IMU_Signals.git
cd Transformer-Based_Vibration_Removal_for_UAV_IMU_Signals
python -m pip install -r requirements.txt
```

(Python 3.10 to 3.12. If `python` is not found on Windows, use `py` instead.)

## 2. The live demo (main thing to show)

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

A browser tab opens at http://127.0.0.1:8501.

1. In the left panel, under **Optional model checkpoint**, click *Browse files* and pick
   `checkpoints/transformer_seed0.pt`. A green "Loaded CPU checkpoint" message appears.
2. Change **Vibration scenario** (Time-varying, Spectral overlap, Broadband, Real-source) and show:
   - top left: shaken vs cleaned signal against the true motion,
   - top right: the frequency plot, where the vibration peaks disappear,
   - bottom left: the Normal/Fault timeline,
   - bottom right: tilt drift with each signal.
3. To compare, upload `checkpoints/bigru_seed42.pt` or `checkpoints/cnn_ae_seed42.pt`.
   Without any checkpoint the app shows a simple low-pass filter, clearly labeled as such.

## 3. The tests (proves the code checks itself)

```powershell
python -m unittest discover -s tests -v
```

13 tests, all pass in under a second.

## 4. Where the results are (to open if the professor asks)

| What | File |
|---|---|
| SNR gain, all models, all test sets | `eval/tables/table_snr_gain.md` |
| Errors in real units | `eval/tables/table_rmse.md` |
| Fault detection | `eval/tables/table_fault.md` |
| Drone tilt test | `eval/tables/drone_drift.md`, `eval/figures/drone_drift.png` |
| Ablations (no frequency loss, no fault head) | `results/ablation_summary.csv` |
| Training curves | `figures/curves_transformer.png` |
| Report | `Report/main.tex` / `Report/main.pdf` |

All models were retrained on the corrected data (±5% frequency drift, so the test
frequencies 65/95/130 Hz are truly unseen). Key numbers: Transformer 15.3 dB on the main
test (BiGRU 16.1, filter 6.4), 23.9 dB on unseen frequencies, Fault F1 0.79 (BiGRU 0.53).

## 5. Re-running everything (only if asked; needs the data files in `data/processed/`)

```powershell
python scripts/build_data.py                                        # rebuild the datasets
python train.py --config configs/transformer.yaml --seed 0          # about 7 min on a GPU
python scripts/quick_eval.py checkpoints/transformer_seed0.pt       # evaluation
bash eval/run_all.sh                                                # all of Hana's tables and figures
```
