"""Merges every results/{model}_seed{S}.csv into one file and builds the report tables.

    python merge_results.py [--out ..]
Writes:
    results/all_results.csv                  every run, every test set and case
    tables/summary_mean_std.csv              mean and std over seeds, per model / test set / case
    tables/table_snr_gain.{csv,md,tex}       SNR gain (dB) per case, one column per method (main report table)
    tables/table_rmse.{csv,md,tex}           RMSE accel / gyro (real units) per case
    tables/table_fault.{csv,md,tex}          Fault F1 and boundary error (models with a Fault head)
Every table in the report is regenerated from the results files by this script.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

ORDER = ["no_filter", "notch_lowpass", "cnn_ae_d2", "cnn_ae", "bigru", "transformer_nofreq", "transformer_nofault", "transformer"]
LABEL = {"no_filter": "No filter", "notch_lowpass": "Notch + low-pass", "cnn_ae_d2": "CNN AE (D2, MSE only)", "cnn_ae": "CNN AE", "bigru": "BiGRU",
         "transformer_nofreq": "Transformer (no freq. loss)", "transformer_nofault": "Transformer (no Fault head)",
         "transformer": "Transformer"}
ROWS = [("test_main", "time_varying"), ("test_main", "overlap"), ("test_main", "broadband"), ("test_main", "real_source"),
        ("test_main", "ALL"), ("test_unseen_freq", "time_varying"), ("test_unseen_source", "real_source (fan)"),
        ("test_unseen_source", "real_source (mendeley)"), ("test_unseen_source", "ALL")]


def models_in(df):
    ms = list(df.model.unique())
    return sorted(ms, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))


def fmt(mean, std, n, d=1):
    if np.isnan(mean):
        return "–"
    return f"{mean:.{d}f} ± {std:.{d}f}" if n > 1 else f"{mean:.{d}f}"


def pivot(summ, col, models, d=1):
    out = []
    for ts, case in ROWS:
        r = {"test set": ts, "case": case}
        for m in models:
            s = summ[(summ.model == m) & (summ.test_set == ts) & (summ.case == case)]
            r[LABEL.get(m, m)] = fmt(s[col + "_mean"].iloc[0], s[col + "_std"].iloc[0], s.n_runs.iloc[0], d) if len(s) and col + "_mean" in s else "–"
        out.append(r)
    return pd.DataFrame(out)


def write(df, out, stem, caption):
    df.to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.md").write_text(f"**{caption}**\n\n" + df.to_markdown(index=False, disable_numparse=True) + "\n")
    tex = df.to_latex(index=False, escape=True, column_format="ll" + "c" * (df.shape[1] - 2))
    tex = tex.replace("±", r"$\pm$").replace("–", "--")
    (out / f"{stem}.tex").write_text(f"% {caption}\n" + tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    a = ap.parse_args()
    out = Path(a.out); res = out / "results"; tab = out / "tables"; tab.mkdir(exist_ok=True)
    files = sorted(f for f in res.glob("*_seed*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(res / "all_results.csv", index=False, float_format="%.5g")
    print(f"merged {len(files)} runs: {sorted(df.run.unique())}")

    # sanity check from the task sheet: two runs with identical numbers = the same checkpoint loaded twice
    fp = df[df.case == "ALL"].pivot_table(index="run", columns="test_set", values="pred_fingerprint")
    dup = fp[fp.duplicated(keep=False)]
    if len(dup):
        print("WARNING identical predictions for runs:", list(dup.index))
    else:
        print("check: no two runs give identical outputs")

    num = [c for c in df.columns if c not in ("model", "seed", "run", "test_set", "case", "pred_fingerprint")
           and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(["model", "test_set", "case"], sort=False)
    summ = g[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.insert(3, "n_runs", g.size().values)
    summ.to_csv(tab / "summary_mean_std.csv", index=False, float_format="%.5g")

    models = models_in(df)
    write(pivot(summ, "snr_gain_db", models), tab, "table_snr_gain",
          "SNR gain in dB (higher is better). Mean ± std over seeds where a model has several.")
    rm = pivot(summ, "rmse_acc_mps2", models, 2)
    rg = pivot(summ, "rmse_gyro_radps", models, 2)
    both = rm[["test set", "case"]].copy()
    for m in models:
        L = LABEL.get(m, m)
        both[L] = [f"{x} / {y}" for x, y in zip(rm[L], rg[L])]
    write(both, tab, "table_rmse", "RMSE, accelerometer (m/s²) / gyroscope (rad/s), real units (lower is better).")
    fm = [m for m in models if "f1_fault_mean" in summ and summ[summ.model == m].f1_fault_mean.notna().any()]
    if fm:
        rows = []
        for ts, case in ROWS:
            for m in fm:
                s = summ[(summ.model == m) & (summ.test_set == ts) & (summ.case == case)]
                if not len(s):
                    continue
                s = s.iloc[0]; n = s.n_runs
                rows.append({"test set": ts, "case": case, "model": LABEL.get(m, m),
                             "F1 Normal": fmt(s.f1_normal_mean, s.f1_normal_std, n, 2),
                             "F1 Fault": fmt(s.f1_fault_mean, s.f1_fault_std, n, 2),
                             "boundary error, median (ms)": fmt(s.boundary_err_median_ms_mean, s.boundary_err_median_ms_std, n, 0),
                             "boundaries found within 100 ms": fmt(s.boundary_hit_rate_mean, s.boundary_hit_rate_std, n, 2)})
        write(pd.DataFrame(rows), tab, "table_fault",
              "Fault segmentation. Boundary error only exists where the true label changes inside a window "
              "(generator faults); real-source windows carry one label for the whole window.")
    print((tab / "table_snr_gain.md").read_text())


if __name__ == "__main__":
    main()


def figure_snr(out):
    """figures/snr_gain_by_case.png: SNR gain per test set / case, one bar per method (seed spread as error bar)."""
    import plotstyle as S
    summ = pd.read_csv(out / "tables" / "summary_mean_std.csv")
    rows = [r for r in ROWS if r[1] != "ALL"]
    models = [m for m in S.order(summ.model.unique()) if m not in ("no_filter", "cnn_ae_d2")]
    plt = S.setup()
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    wb = 0.8 / len(models)
    for j, m in enumerate(models):
        v, e = [], []
        for ts, case in rows:
            s = summ[(summ.model == m) & (summ.test_set == ts) & (summ.case == case)]
            v.append(s.snr_gain_db_mean.iloc[0] if len(s) else np.nan)
            e.append(s.snr_gain_db_std.iloc[0] if len(s) and s.n_runs.iloc[0] > 1 else 0)
        ax.bar(np.arange(len(rows)) + (j - (len(models) - 1) / 2) * wb, v, wb * 0.92, yerr=e, capsize=2,
               color=S.COLOR.get(m, "k"), label=S.LABEL.get(m, m), error_kw=dict(lw=0.8, ecolor="#191919"))
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{c.replace('real_source (', 'real: ').rstrip(')')}\n{ts.replace('test_', '')}" for ts, c in rows], fontsize=7.5)
    ax.set_ylabel("SNR gain (dB), higher = better")
    ax.set_title("Vibration removed per test case (main, unseen frequency, unseen source)", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "snr_gain_by_case.png"); plt.close(fig)


if __name__ == "__main__":
    figure_snr(Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else C.OUT_DEFAULT)
