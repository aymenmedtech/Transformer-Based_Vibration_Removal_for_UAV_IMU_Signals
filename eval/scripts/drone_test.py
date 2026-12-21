"""Drone test (closed loop): does cleaning the gyro help the drone keep track of its tilt?

A flight controller gets its attitude by integrating the gyro. Any vibration left in the gyro is integrated
too and turns into attitude drift. We take the longest stretch of the test split with no clipped samples
(blocks 1 and 2 = 120 s of real flight, never used in training), shake it with the team's inject(), clean it
with each method, integrate the gyro from the true starting attitude and compare with the true attitude.

Signals compared: corrupted, notch + low-pass, CNN AE, Transformer (each seed), clean target (clean motion +
the same BMI270 sensor noise: the best any denoiser can do).
Conditions: each vibration case alone, a mixed flight (cases rotate window by window), and the unseen fan source.
Each condition is repeated with 3 vibration seeds and integrated from 5 start times (0, 10, 20, 30, 39 s).
Diagnostic: "{model}_meanfix" = the model output with its per-window mean replaced by the input's per-window mean.
Vibration is zero-mean, so the input's mean is an unbiased estimate of the motion's mean; this isolates how much
drift comes from a constant offset (bias) that the denoiser adds. It is a post-processing check, not a trained model.
Metric: tilt error = angle between the estimated and the true body z axis (roll/pitch error, yaw ignored),
plus full attitude error, after 1 s, 10 s and 80 s.

Integration is the same rotation-based integration as the clean-signal drift check (Clean_Drone_Signal.ipynb):
R[k] = R[k-1] * Exp(gyro[k] / fs), body gyro, quaternions [x, y, z, w] body->world.

    python drone_test.py --root ../youssef_handover checkpoints/cnn_ae_seed42.pt checkpoints/transformer_seed{0,1,2}.pt
Writes results/drone_runs.csv, tables/drone_drift.{csv,md,tex}, figures/drone_drift.png, figures/drone_example.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

import common as C
import plotstyle as S

HORIZONS = (1, 10, 80)
START_OFFSETS_S = (0, 10, 20, 30, 39)
SEGMENT_BLOCKS = (1, 2)                      # contiguous test blocks with zero clipped samples
VIB_SEEDS = (0, 1, 2)
CONDITIONS = ["time_varying", "overlap", "broadband", "real_source", "mixed", "fan (unseen source)"]


def build_segment(root):
    C.add_src(root)
    import vibration as V
    from inject import add_sensor_noise, inject, load_config
    proc = Path(root) / "data" / "processed"
    cfg = load_config()
    x_clean = np.load(proc / "clean_body_960.npy").astype(np.float32)
    clip = np.load(proc / "clip_mask_960.npy").astype(bool)
    quat = np.load(proc / "quat_960.npy").astype(np.float64)
    x_target = add_sensor_noise(x_clean, np.random.default_rng(cfg["seed"]), cfg)   # identical to build_data.py
    block = cfg["split_block_seconds"] * C.FS
    s0, s1 = SEGMENT_BLOCKS[0] * block, (SEGMENT_BLOCKS[-1] + 1) * block
    n_win = (s1 - s0) // C.W
    s1 = s0 + n_win * C.W
    assert not clip[s0:s1].any(), "segment contains clipped samples"
    rms = np.load(proc / "norm_stats.npz")["rms"]
    return dict(x_target=x_target[s0:s1], quat=quat[s0:s1], n_win=n_win, s0=s0, inject=inject,
                lib=V.VibrationLibrary(root), train_rms=rms)


class ForcedSource:
    def __init__(self, lib, source): self.lib, self.source = lib, source
    def sample(self, case, n, rng, role): return self.lib.sample(case, n, rng, role, source=self.source)
    def list_sources(self, role): return self.lib.list_sources(role)


def corrupt(seg, condition, vib_seed):
    """Window by window (exactly the windows the models see), like the test sets were made."""
    xt = seg["x_target"]; out = np.empty_like(xt); cases = []
    for i in range(seg["n_win"]):
        rng = np.random.default_rng([vib_seed, CONDITIONS.index(condition), i])
        sl = slice(i * C.W, (i + 1) * C.W)
        if condition == "mixed":
            case, lib, role = C.CASE_ORDER[i % 4], seg["lib"], "train"
        elif condition.startswith("fan"):
            case, lib, role = "real_source", ForcedSource(seg["lib"], "fan"), "test"
        else:
            case, lib, role = condition, seg["lib"], "train"
        xc, *_ = seg["inject"](xt[sl].copy(), case, lib, rng, role, train_rms=seg["train_rms"])
        out[sl] = xc; cases.append(case)
    return out


def cumulative_rotations(gyro):
    """P[k] = Exp(g[1]/fs) ... Exp(g[k]/fs), P[0] = I  (sample k is the step k-1 -> k)."""
    inc = Rot.from_rotvec(gyro[1:].astype(np.float64) / C.FS).as_matrix()
    P = np.empty((len(gyro), 3, 3)); P[0] = np.eye(3)
    for k in range(len(inc)):
        P[k + 1] = P[k] @ inc[k]
    return P


def drift(P, quat, start, idx):
    """Attitude estimated from `start` (true initial attitude) evaluated at absolute indices idx.
    Returns tilt error and full attitude error in degrees."""
    R0 = Rot.from_quat(quat[start]).as_matrix()
    est = R0 @ np.linalg.inv(P[start]) @ P[idx]                      # R_gt[start] * P(start -> t)
    gt = Rot.from_quat(quat[idx]).as_matrix()
    tilt = np.degrees(np.arccos(np.clip(np.sum(est[..., :, 2] * gt[..., :, 2], -1), -1, 1)))
    att = np.degrees(Rot.from_matrix(np.swapaxes(est, -1, -2) @ gt).magnitude())
    return tilt, att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out)
    for d in ("results", "tables", "figures"):
        (out / d).mkdir(exist_ok=True)
    seg = build_segment(root)
    N = seg["n_win"] * C.W
    print(f"segment: blocks {SEGMENT_BLOCKS}, {N / C.FS:.1f} s, {seg['n_win']} windows")
    models = [C.load_checkpoint(p if Path(p).is_absolute() or Path(p).exists() else root / p, root) for p in a.checkpoints]
    xt = seg["x_target"]; quat = seg["quat"]
    tgrid = np.arange(0, 80.01, 0.25)
    rows, curves = [], []
    P_clean = cumulative_rotations(xt[:, 3:])
    example = None
    for cond in CONDITIONS:
        for vs in VIB_SEEDS:
            xc = corrupt(seg, cond, vs)
            win = xc.reshape(seg["n_win"], C.W, 6)
            sig = {"no_filter": xc, "notch_lowpass": C.classical_batch(win).reshape(N, 6)}
            for ld in models:
                xh = C.predict(ld, win)[0]
                sig[ld.tag] = xh.reshape(N, 6)
                # post-hoc diagnostic (NOT part of the trained model): vibration has no DC, so keep the input's
                # per-window mean and take only the shape from the model -> shows how much drift is model bias
                sig[f"{ld.name}_meanfix_seed{ld.seed}"] = (xh - xh.mean(1, keepdims=True) + win.mean(1, keepdims=True)).reshape(N, 6)
            sig["clean"] = xt
            if cond == "overlap" and vs == 0:
                example = {k: v for k, v in sig.items()}
            for name, x in sig.items():
                P = P_clean if name == "clean" else cumulative_rotations(x[:, 3:])
                model = name.split("_seed")[0]; seed = int(name.split("_seed")[1]) if "_seed" in name else 0
                gyro_rmse = float(np.sqrt(np.mean((x[:, 3:].astype(np.float64) - xt[:, 3:]) ** 2)))
                for off in START_OFFSETS_S:
                    st = int(off * C.FS)
                    idx = st + np.round(np.array(HORIZONS) * C.FS).astype(int)
                    tilt, att = drift(P, quat, st, np.minimum(idx, N - 1))
                    for h, te, ae in zip(HORIZONS, tilt, att):
                        rows.append(dict(condition=cond, vib_seed=vs, start_s=off, signal=name, model=model, seed=seed,
                                         horizon_s=h, tilt_err_deg=te, att_err_deg=ae, gyro_rmse_radps=gyro_rmse))
                    ti = st + np.round(tgrid * C.FS).astype(int)
                    tc, _ = drift(P, quat, st, np.minimum(ti, N - 1))
                    curves.append(pd.DataFrame(dict(condition=cond, model=model, t_s=tgrid, tilt_err_deg=tc)))
            print(f"{cond:22s} vib seed {vs} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "results" / "drone_runs.csv", index=False, float_format="%.5g")
    curves = pd.concat(curves).groupby(["condition", "model", "t_s"], as_index=False).tilt_err_deg.median()
    curves.to_csv(out / "results" / "drone_curves.csv", index=False, float_format="%.5g")

    # table: median tilt error over (vibration seeds x starts x model seeds), per condition, model and horizon
    order = S.order(df.model.unique())
    tab = df.groupby(["condition", "model", "horizon_s"]).tilt_err_deg.median().unstack("horizon_s")
    tab.columns = [f"tilt err {h} s (deg)" for h in tab.columns]
    att = df.groupby(["condition", "model", "horizon_s"]).att_err_deg.median().unstack("horizon_s")
    tab["attitude err 80 s (deg)"] = att[80]
    tab["gyro RMSE (rad/s)"] = df.groupby(["condition", "model"]).gyro_rmse_radps.mean()
    tab = tab.reset_index()
    tab["model"] = pd.Categorical(tab.model, order); tab["condition"] = pd.Categorical(tab.condition, CONDITIONS)
    tab = tab.sort_values(["condition", "model"])
    tab.to_csv(out / "tables" / "drone_drift.csv", index=False, float_format="%.4g")
    t2 = tab.copy(); t2["model"] = t2.model.map(lambda m: S.LABEL.get(m, m))
    (out / "tables" / "drone_drift.md").write_text(
        "**Drone test: median tilt error (deg) after integrating the gyro from the true starting attitude. "
        "Median over 3 vibration seeds x 5 start times (x 3 model seeds for the Transformer).**\n\n"
        + t2.round(3).to_markdown(index=False) + "\n")
    (out / "tables" / "drone_drift.tex").write_text(t2.round(3).to_latex(index=False, escape=True))
    print(t2.round(3).to_string(index=False))

    # figure 1: tilt error vs time, one panel per condition
    plt = S.setup()
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    for ax, cond in zip(axs.ravel(), CONDITIONS):
        c = curves[curves.condition == cond]
        for m in order:
            cm = c[c.model == m]
            ax.plot(cm.t_s, cm.tilt_err_deg, color=S.COLOR.get(m, "k"), lw=1.6 if m != "clean" else 1.2,
                    ls="--" if m == "clean" else "-", label=S.LABEL.get(m, m))
        ax.set_yscale("log"); ax.set_title(cond, fontsize=9, loc="left")
        for h in HORIZONS:
            ax.axvline(h, color="#cccccc", lw=0.6, zorder=0)
    for ax in axs[1]: ax.set_xlabel("time since start (s)")
    for ax in axs[:, 0]: ax.set_ylabel("tilt error (deg, log scale)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.suptitle("Drone test: tilt drift from integrating the gyro (median over vibration seeds and start times)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    fig.savefig(out / "figures" / "drone_drift.png"); plt.close(fig)

    # figure 2: bar chart of the 80 s tilt error
    fig, ax = plt.subplots(figsize=(9, 3.4))
    wbar = 0.8 / len(order)
    for j, m in enumerate(order):
        v = [tab[(tab.condition == c) & (tab.model == m)]["tilt err 80 s (deg)"].iloc[0] for c in CONDITIONS]
        ax.bar(np.arange(len(CONDITIONS)) + (j - (len(order) - 1) / 2) * wbar, v, wbar * 0.92,
               color=S.COLOR.get(m, "k"), label=S.LABEL.get(m, m), edgecolor="white", lw=0.5)
    ax.set_yscale("log"); ax.set_xticks(range(len(CONDITIONS))); ax.set_xticklabels(CONDITIONS, fontsize=8)
    ax.set_ylabel("tilt error after 80 s (deg, log)")
    ax.legend(fontsize=7.5, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Tilt error after 80 s of gyro integration", fontsize=10, loc="left")
    fig.savefig(out / "figures" / "drone_drift_80s.png"); plt.close(fig)

    # figure 3: what the gyro looks like (overlap condition, 2 s)
    if example:
        sl = slice(int(20 * C.FS), int(22 * C.FS)); t = np.arange(sl.stop - sl.start) / C.FS
        fig, ax = plt.subplots(figsize=(9, 3.2))
        tr = [k for k in example if k.startswith("transformer")][:1]
        for k in ["no_filter", "notch_lowpass", *tr, "clean"]:
            m = k.split("_seed")[0]
            ax.plot(t, example[k][sl, 3], color=S.COLOR.get(m, "k"), lw=1.0 if k == "no_filter" else 1.5,
                    ls="--" if k == "clean" else "-", label=S.LABEL.get(m, m).replace(" (3 seeds)", ", seed 0"),
                    alpha=0.6 if k == "no_filter" else 1)
        ax.set_xlabel("time (s)"); ax.set_ylabel("gyro x (rad/s)")
        ax.set_title("Overlap condition, 2 s of the drone test: gyro x before and after cleaning", fontsize=10, loc="left")
        ax.legend(fontsize=7.5, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.2))
        fig.savefig(out / "figures" / "drone_example.png"); plt.close(fig)


if __name__ == "__main__":
    main()
