"""evaluate.py - the team's official evaluation (Hana).

Loads any checkpoint in the team format (or the built-in reference methods), runs it on the three test sets,
converts the output back to real units (m/s^2, rad/s) and writes one results file per run:

    results/{model}_seed{S}.csv            one row per (test set, case): RMSE, SNR gain, Fault F1, boundary error
    results/windows/{model}_seed{S}.csv    one row per test window (used by overlap_analysis.py)

Usage (from anywhere):
    python evaluate.py --root ../youssef_handover checkpoints/transformer_seed0.pt [more .pt ...]
    python evaluate.py --root ../youssef_handover --method classical      # FFT-notch + low-pass reference
    python evaluate.py --root ../youssef_handover --method no_filter      # corrupted input as is (0 dB by definition)
Relative checkpoint paths are resolved against --root. Each run writes its own file, so two Colab
sessions never overwrite each other (team rule 4). merge_results.py combines them.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common as C


def evaluate_predictions(tag, model, seed, data, preds):
    """data: {set: (xin, xt, y, meta)}, preds: {set: (xhat, fault_pred or None)} -> (summary df, per-window df)."""
    rows, wrows = [], []
    for name, (xin, xt, y, m) in data.items():
        xhat, pred = preds[name]
        g_win = C.window_snr_gain_db(xhat, xin, xt)
        ratio = C.inband_ratio_db(xin, xt)
        err_w = np.sqrt(np.mean((xhat.astype(np.float64) - xt) ** 2, axis=1))       # [N,6] per channel
        wdf = pd.DataFrame(dict(model=model, seed=seed, test_set=name, window_id=m.window_id, case=m.case, group=m.group,
                                source_id=m.source_id, snr_in_db=m.snr_db, inband_vib_to_motion_db=ratio,
                                vibband_vib_to_motion_db=C.inband_ratio_db(xin, xt, C.VIB_BAND_HZ),
                                snr_gain_db=g_win,
                                inband_err_to_motion_db=C.inband_error_to_motion_db(xhat, xt),
                                rmse_acc_mps2=np.sqrt((err_w[:, :3] ** 2).mean(1)),
                                rmse_gyro_radps=np.sqrt((err_w[:, 3:] ** 2).mean(1))))
        if pred is not None:
            wdf["fault_acc"] = (pred == y).mean(1)
        wrows.append(wdf)
        for grp in C.order_groups(m.group.unique()) + ["ALL"]:
            idx = np.arange(len(m)) if grp == "ALL" else np.flatnonzero(m.group.values == grp)
            r = dict(model=model, seed=seed, run=tag, test_set=name, case=grp, n_windows=len(idx),
                     rmse_acc_mps2=C.rmse(xhat[idx, :, :3], xt[idx, :, :3]),
                     rmse_gyro_radps=C.rmse(xhat[idx, :, 3:], xt[idx, :, 3:]),
                     rmse_acc_in_mps2=C.rmse(xin[idx, :, :3], xt[idx, :, :3]),
                     rmse_gyro_in_radps=C.rmse(xin[idx, :, 3:], xt[idx, :, 3:]),
                     snr_gain_db=C.snr_gain_db(xhat[idx], xin[idx], xt[idx]),
                     snr_gain_median_window_db=float(np.median(g_win[idx])),
                     frac_windows_worse_than_input=float(np.mean(g_win[idx] < 0)))
            if pred is not None:
                p, t = pred[idx], y[idx]
                errs, n_false = C.boundary_errors(p, t)
                found = errs[np.isfinite(errs)]
                r.update(f1_normal=C.f1(p, t, 0), f1_fault=C.f1(p, t, 1),
                         f1_macro=float(np.nanmean([C.f1(p, t, 0), C.f1(p, t, 1)])),
                         fault_share_true=float(t.mean()), fault_share_pred=float(p.mean()),
                         n_true_boundaries=len(errs),
                         boundary_err_median_ms=float(np.median(found)) if len(found) else np.nan,
                         boundary_err_mean_ms=float(np.mean(found)) if len(found) else np.nan,
                         boundary_hit_rate=float(np.mean(np.nan_to_num(errs, nan=np.inf) <= C.HIT_MS)) if len(errs) else np.nan,
                         false_boundaries_in_normal_windows=int(n_false))
            r["pred_fingerprint"] = float(np.round(np.mean(np.abs(xhat[idx])), 6))   # identical numbers = same checkpoint
            rows.append(r)
    return pd.DataFrame(rows), pd.concat(wrows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--root", required=True, help="project root with src/, data/processed/, checkpoints/")
    ap.add_argument("--method", action="append", default=[], choices=["classical", "no_filter"])
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out)
    (out / "results" / "windows").mkdir(parents=True, exist_ok=True)
    data = {n: C.load_set(root, n) for n in C.TEST_SETS}
    print({n: len(d[0]) for n, d in data.items()}, "windows")

    jobs = [("method", m) for m in a.method] + [("ckpt", p) for p in a.checkpoints]
    for kind, what in jobs:
        t0 = time.time()
        if kind == "method":
            model, seed = ("notch_lowpass" if what == "classical" else "no_filter"), 0
            fn = C.classical_batch if what == "classical" else (lambda x: x.copy())
            preds = {n: (fn(d[0]), None) for n, d in data.items()}
        else:
            p = Path(what)
            p = p if p.is_absolute() or p.exists() else root / p
            ld = C.load_checkpoint(p, root)
            model, seed = ld.name, ld.seed
            preds = {n: C.predict(ld, d[0], threads=a.threads) for n, d in data.items()}
        tag = f"{model}_seed{seed}"
        summ, win = evaluate_predictions(tag, model, seed, data, preds)
        summ.to_csv(out / "results" / f"{tag}.csv", index=False, float_format="%.5g")
        win.to_csv(out / "results" / "windows" / f"{tag}.csv", index=False, float_format="%.5g")
        cols = ["test_set", "case", "rmse_acc_mps2", "rmse_gyro_radps", "snr_gain_db"] + \
               [c for c in ["f1_fault", "boundary_err_median_ms"] if c in summ]
        print(f"\n=== {tag}  ({time.time() - t0:.0f} s)\n" + summ[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
