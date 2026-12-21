"""Overlap analysis (the key figure): where does each method break?

Every test window gets one number, the vibration-to-motion ratio INSIDE the motion band (1-20 Hz):
    R = 10 log10( power of the vibration in 1-20 Hz / power of the clean motion in 1-20 Hz ), mean over 6 channels.
R << 0 dB: the vibration sits far from the motion (easy, a low-pass works).  R > 0 dB: the vibration is
stronger than the motion in the motion's own band (overlap; only partly separable).
Windows of all three test sets are pooled, binned by R, and for each method we plot the median of
  (a) SNR gain (dB of vibration removed, higher = better) and
  (b) the error left inside the motion band, relative to the motion there (lower = better; 0 dB = as large as the motion).

    python overlap_analysis.py [--out ..]     (needs results/windows/*.csv from evaluate.py)
Writes figures/overlap_analysis.png and tables/overlap_bins.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
import plotstyle as S

EDGES = np.arange(-60, 41, 10)
MIN_N = 20


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(C.OUT_DEFAULT)); a = ap.parse_args()
    out = Path(a.out)
    d = pd.concat([pd.read_csv(f) for f in sorted((out / "results" / "windows").glob("*.csv"))], ignore_index=True)
    d = d[d.model != "cnn_ae_d2"]          # superseded by Selima's final CNN (kept in the tables only)
    # one value per (model, window): seeds of the same model are averaged first
    w = d.groupby(["model", "test_set", "window_id"], as_index=False).agg(
        R=("inband_vib_to_motion_db", "first"), case=("group", "first"),
        gain=("snr_gain_db", "mean"), err=("inband_err_to_motion_db", "mean"), n_seeds=("seed", "nunique"))
    w["bin"] = pd.cut(w.R.clip(EDGES[0] + 1e-6, EDGES[-1] - 1e-6), EDGES)   # the few windows beyond the ends join the end bins
    tab = w.groupby(["model", "bin"], observed=True).agg(
        n=("gain", "size"), gain_median=("gain", "median"), gain_q25=("gain", lambda s: s.quantile(.25)),
        gain_q75=("gain", lambda s: s.quantile(.75)), err_median=("err", "median"),
        err_q25=("err", lambda s: s.quantile(.25)), err_q75=("err", lambda s: s.quantile(.75))).reset_index()
    tab["bin_mid_db"] = tab.bin.apply(lambda b: b.mid).astype(float)
    tab = tab[tab.n >= MIN_N]
    (out / "tables").mkdir(exist_ok=True)
    tab.to_csv(out / "tables" / "overlap_bins.csv", index=False, float_format="%.3g")
    cases = w[w.model == w.model.iloc[0]].groupby(["bin", "case"], observed=True).size().unstack(fill_value=0)
    cases.to_csv(out / "tables" / "overlap_bin_case_counts.csv")

    plt = S.setup()
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 8.4), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 1.3]))
    models = S.order(tab.model.unique())
    for m in models:
        t = tab[tab.model == m]
        for ax, key in [(axs[0], "gain"), (axs[1], "err")]:
            ax.plot(t.bin_mid_db, t[f"{key}_median"], color=S.COLOR.get(m, "k"), marker="o", ms=4, label=S.LABEL.get(m, m),
                    zorder=3 if m == "transformer" else 2)
            if m in ("transformer", "notch_lowpass"):
                ax.fill_between(t.bin_mid_db, t[f"{key}_q25"], t[f"{key}_q75"], color=S.COLOR[m], alpha=0.12, lw=0)
        # direct label at the right end
        last = t.iloc[-1]
        axs[0].annotate(S.LABEL.get(m, m), (last.bin_mid_db, last.gain_median), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#191919")
    axs[0].set_ylabel("SNR gain, median (dB)\nhigher = more vibration removed")
    axs[0].axhline(0, color="#666666", lw=0.8)
    axs[0].set_title("Where each method breaks: results binned by vibration-to-motion ratio in the motion band (1–20 Hz)",
                     fontsize=9.5, loc="left")
    axs[1].set_ylabel("error left in 1–20 Hz vs motion,\nmedian (dB), lower = better")
    axs[1].axhline(0, color="#666666", lw=0.8, ls="--")
    axs[1].text(EDGES[0] + 1, -1.5, "0 dB: error as large as the motion itself", fontsize=7.5, color="#666666", va="top")
    axs[1].legend(loc="upper left", fontsize=8, bbox_to_anchor=(0, 1.02))
    # counts per case
    bottom = np.zeros(len(cases))
    mids = np.array([b.mid for b in cases.index])
    greys = ["#d9d9d9", "#b3b3b3", "#8c8c8c", "#666666", "#404040", "#262626"]
    for i, c in enumerate(C.order_groups(cases.columns)):
        axs[2].bar(mids, cases[c].values, 8.6, bottom=bottom, color=greys[i % len(greys)], label=c, edgecolor="white", lw=1)
        bottom += cases[c].values
    axs[2].set_ylabel("windows")
    axs[2].legend(ncol=1, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.15), title="test case", title_fontsize=7)
    axs[2].set_xlabel("vibration-to-motion ratio inside 1–20 Hz (dB)   ← vibration far from motion | vibration overlaps motion →")
    axs[2].set_xticks(EDGES)
    fig.savefig(out / "figures" / "overlap_analysis.png")
    print(tab.pivot(index="bin_mid_db", columns="model", values="gain_median").round(1))
    print(tab.pivot(index="bin_mid_db", columns="model", values="err_median").round(1))

    # crossover: first bin where the Transformer's in-band error reaches the motion level (0 dB)
    t = tab[tab.model == "transformer"]
    above = t[t.err_median >= 0]
    if len(above):
        print(f"Transformer in-band error reaches the motion level from the bin centred at {above.bin_mid_db.iloc[0]:.0f} dB")


if __name__ == "__main__":
    main()
