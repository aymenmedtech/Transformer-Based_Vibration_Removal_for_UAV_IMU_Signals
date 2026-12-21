"""Training curves of the 3 seeds: python scripts/plot_curves.py [run_name] -> figures/curves_{run_name}.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
run = sys.argv[1] if len(sys.argv) > 1 else "transformer"
files = sorted((ROOT / "results").glob(f"curves_{run}_seed*.csv"))
files = [f for f in files if "smoke" not in f.name]
fig, axs = plt.subplots(1, 4, figsize=(16, 3.4))
for f in files:
    d = pd.read_csv(f); s = f.stem.split("_seed")[-1]
    axs[0].plot(d.epoch, d.train_loss, "--", alpha=.6, label=f"train s{s}"); axs[0].plot(d.epoch, d.val_loss, label=f"val s{s}")
    for ax, k in zip(axs[1:], ["time", "freq", "fault"]):
        ax.plot(d.epoch, d[f"train_{k}"], "--", alpha=.6); ax.plot(d.epoch, d[f"val_{k}"], label=f"seed {s}")
for ax, t in zip(axs, ["total loss", "time MSE (normalized)", "STFT log-mag L1", "Fault cross-entropy"]):
    ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
axs[0].legend(fontsize=7); axs[0].set_yscale("log"); axs[1].set_yscale("log")
plt.tight_layout(); (ROOT / "figures").mkdir(exist_ok=True)
out = ROOT / "figures" / f"curves_{run}.png"; plt.savefig(out, dpi=130); print("saved", out)
