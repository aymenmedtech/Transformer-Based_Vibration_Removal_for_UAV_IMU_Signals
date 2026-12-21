"""Evaluate denoising, fault-boundary, and continuous attitude-drift metrics.

    python scripts/quick_eval.py checkpoints/transformer_seed0.pt [more checkpoints...]
Writes per-checkpoint test-set metrics, an aggregate summary, and continuous 1/10/80 s
attitude-drift results. Boundary matching tolerance is 100 ms.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_dataset_protocol, load_raw
from src.inject import add_sensor_noise, fractional_delay, load_config
from src.models import build_model
from src.vibration import VibrationLibrary

TEST_SETS = ["test_main", "test_unseen_freq", "test_unseen_source"]
CASE_ORDER = ["time_varying", "overlap", "broadband", "real_source"]
WINDOW_SIZE = 1024
WINDOW_STRIDE = 512
BOUNDARY_TOLERANCE_SAMPLES = 96
BOUNDARY_TOLERANCE_SECONDS = 0.1
DRIFT_HORIZONS_SECONDS = (1, 10, 80)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_ckpt(path, expected_protocol_version):
    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:
        numpy_core = getattr(np, "core")
    allowed_globals = [numpy_core.multiarray._reconstruct, np.ndarray, np.dtype]
    float32_dtype = getattr(getattr(np, "dtypes", None), "Float32DType", None)
    if float32_dtype is not None:
        allowed_globals.append(float32_dtype)
    try:
        with torch.serialization.safe_globals(allowed_globals):
            st = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, ValueError, RuntimeError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"could not safely read checkpoint {path}: {exc}") from exc
    if not isinstance(st, dict):
        raise ValueError(f"{path} does not contain a checkpoint dictionary")
    if st.get("data_protocol_version") != expected_protocol_version:
        raise ValueError(
            f"{path} is a legacy checkpoint without matching dataset protocol metadata; "
            "retrain it on the current generated dataset before evaluation"
        )
    model_name = st.get("model_name", st.get("model_class"))
    model_kwargs = st.get("model_kwargs", {})
    weights = st.get("model", st.get("state_dict", st.get("model_state_dict")))
    stats = st.get("norm_stats", st.get("normalization"))
    mean = st.get("norm_mean")
    std = st.get("norm_std")
    if stats is not None:
        if not isinstance(stats, dict):
            raise ValueError(f"{path} normalization statistics must be a dictionary")
        mean = stats.get("mean", mean)
        std = stats.get("std", std)
    if (not model_name or not isinstance(model_kwargs, dict) or weights is None
            or mean is None or std is None):
        raise ValueError(f"{path} is missing the model name, weights, or normalization statistics")
    m = build_model(model_name, **model_kwargs)
    m.load_state_dict(weights)
    m.eval().to(DEV)
    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    std = np.asarray(std, dtype=np.float32).reshape(-1)
    if mean.shape != (6,) or std.shape != (6,):
        raise ValueError(f"{path} normalization statistics must each contain six channels")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError(f"{path} normalization statistics must be finite with positive standard deviations")
    return m, mean, std


@torch.no_grad()
def predict(model, xin, mean, std, bs=128):
    xs, ls = [], []
    for i in range(0, len(xin), bs):
        x = torch.from_numpy(((xin[i:i + bs] - mean) / std).astype(np.float32)).to(DEV)
        xh, lg = model(x)
        xs.append(xh.float().cpu().numpy()); ls.append(None if lg is None else lg.float().argmax(-1).cpu().numpy())
    xhat = np.concatenate(xs) * std + mean
    return xhat, (None if ls[0] is None else np.concatenate(ls))


def f1(pred, y, c):
    tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def boundary_metrics(
    pred,
    truth,
    tolerance_samples=BOUNDARY_TOLERANCE_SAMPLES,
    sample_rate=960,
):
    """Match within-window label transitions; report matched-boundary MAE and detection scores."""
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("boundary inputs must have matching [windows, samples] shapes")
    errors = []
    predicted_count = true_count = matched_count = 0
    for pred_window, true_window in zip(pred, truth):
        pred_edges = np.flatnonzero(pred_window[1:] != pred_window[:-1]) + 1
        true_edges = np.flatnonzero(true_window[1:] != true_window[:-1]) + 1
        predicted_count += len(pred_edges)
        true_count += len(true_edges)
        if not len(pred_edges) or not len(true_edges):
            continue
        distances = np.abs(pred_edges[:, None] - true_edges[None, :])
        pred_indices, true_indices = linear_sum_assignment(distances)
        matched = distances[pred_indices, true_indices] <= tolerance_samples
        errors.extend(distances[pred_indices[matched], true_indices[matched]].tolist())
        matched_count += int(matched.sum())

    has_boundaries = predicted_count > 0 or true_count > 0
    precision = matched_count / predicted_count if predicted_count else 0.0
    recall = matched_count / true_count if true_count else 0.0
    return {
        "boundary_mae_samples": float(np.mean(errors)) if errors else float("nan"),
        "boundary_mae_seconds": (
            float(np.mean(errors)) / sample_rate if errors else float("nan")
        ),
        "boundary_precision_100ms": precision if has_boundaries else float("nan"),
        "boundary_recall_100ms": recall if has_boundaries else float("nan"),
        "boundary_f1_100ms": (
            2 * precision * recall / (precision + recall)
            if precision + recall else (0.0 if has_boundaries else float("nan"))
        ),
    }


def metrics(xhat, xin, xt):
    return dict(rmse_acc_mps2=float(np.sqrt(np.mean((xhat[..., :3] - xt[..., :3]) ** 2))),
                rmse_gyro_radps=float(np.sqrt(np.mean((xhat[..., 3:] - xt[..., 3:]) ** 2))),
                snr_gain_db=float(10 * np.log10(np.sum((xin - xt) ** 2) / max(np.sum((xhat - xt) ** 2), 1e-20))))


@torch.no_grad()
def predict_continuous(model, xin, mean, std, bs=128):
    """Predict overlapping windows and average them back into one continuous signal."""
    xin = np.asarray(xin, dtype=np.float32)
    if xin.ndim != 2 or xin.shape[1] != 6 or len(xin) < WINDOW_SIZE:
        raise ValueError(f"continuous input must have shape [N,6] with N >= {WINDOW_SIZE}")
    starts = list(range(0, len(xin) - WINDOW_SIZE + 1, WINDOW_STRIDE))
    final_start = len(xin) - WINDOW_SIZE
    if starts[-1] != final_start:
        starts.append(final_start)
    windows = np.stack([xin[s:s + WINDOW_SIZE] for s in starts])
    total = np.zeros_like(xin, dtype=np.float64)
    count = np.zeros((len(xin), 1), dtype=np.float64)
    for i in range(0, len(windows), bs):
        x = torch.from_numpy(((windows[i:i + bs] - mean) / std).astype(np.float32)).to(DEV)
        xhat, _ = model(x)
        xhat = xhat.float().cpu().numpy() * std + mean
        for offset, start in enumerate(starts[i:i + bs]):
            total[start:start + WINDOW_SIZE] += xhat[offset]
            count[start:start + WINDOW_SIZE] += 1
    if np.any(count == 0):
        raise RuntimeError("overlap-add left uncovered samples in continuous inference")
    return (total / count).astype(np.float32)


def attitude_drift(gyro, quaternion, sample_rate, horizons=DRIFT_HORIZONS_SECONDS):
    """Integrate body gyro from ground-truth initial attitude and compare to ground truth."""
    gyro = np.asarray(gyro, dtype=np.float64)
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if gyro.ndim != 2 or gyro.shape[1] != 3 or quaternion.shape != (len(gyro), 4):
        raise ValueError("gyro and quaternion must have shapes [N,3] and [N,4]")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    increments = Rotation.from_rotvec(gyro[1:] / sample_rate)
    estimated = [Rotation.from_quat(quaternion[0])]
    for increment in increments:
        estimated.append(estimated[-1] * increment)
    estimated = Rotation.concatenate(estimated)
    ground_truth = Rotation.from_quat(quaternion)
    errors = {}
    for horizon in horizons:
        index = int(round(horizon * sample_rate))
        if index >= len(gyro):
            raise ValueError(f"continuous segment is too short for the {horizon}s horizon")
        errors[horizon] = float(
            np.degrees((estimated[index].inv() * ground_truth[index]).magnitude())
        )
    return errors


def choose_continuous_test_start(protocol, duration_samples):
    """Find a contiguous run of test blocks long enough for the longest drift horizon."""
    block_samples = int(protocol["block_samples"])
    gap_samples = int(protocol["gap_samples"])
    test_blocks = set(protocol["test_blocks"])
    for first in sorted(test_blocks):
        last = first
        while last + 1 in test_blocks:
            last += 1
        start = first * block_samples + gap_samples
        end = (last + 1) * block_samples - gap_samples
        if end - start >= duration_samples:
            return start
    raise ValueError(
        "the test split has no contiguous segment long enough for the requested attitude-drift horizon"
    )


def continuous_drift_rows(model, checkpoint, mean, std, proc, contract, protocol):
    sample_rate = int(contract["fs_hz"])
    length = max(DRIFT_HORIZONS_SECONDS) * sample_rate + 1
    start = choose_continuous_test_start(protocol, length)
    clean_all = np.load(proc / "clean_body_960.npy", mmap_mode="r")
    quaternion_all = np.load(proc / "quat_960.npy", mmap_mode="r")
    clean = np.asarray(clean_all[start:start + length], dtype=np.float32)
    quaternion = np.asarray(quaternion_all[start:start + length], dtype=np.float64)
    if len(clean) != length or len(quaternion) != length:
        raise ValueError("selected continuous test segment extends beyond the prepared arrays")

    target = add_sensor_noise(clean, np.random.default_rng(int(contract["seed"])))
    train_rms = np.load(proc / "norm_stats.npz")["rms"].astype(np.float64)
    lib = VibrationLibrary(ROOT)
    results = []
    for nominal in contract["gen_freq_test_hz"]:
        rng = np.random.default_rng(int(contract["seed"]) + int(nominal) * 1000)
        pad = int(contract.get("delay", {}).get("pad_samples", 16))
        vibration, _, _, source_id = lib.sample(
            "time_varying", length + pad, rng, "test", source=f"gen:f{nominal}"
        )
        vibration = np.asarray(vibration, dtype=np.float64)
        vibration -= vibration[pad:pad + length].mean()
        vibration /= np.sqrt(np.mean(vibration[pad:pad + length] ** 2)) + 1e-12

        gain_low, gain_high = (float(value) for value in contract["axis_gain_range"])
        delay_low, delay_high = (float(value) for value in contract["axis_delay_ms_range"])
        gains = rng.uniform(gain_low, gain_high, size=6) * rng.choice([-1.0, 1.0], 6)
        delays_ms = rng.uniform(delay_low, delay_high, size=6)
        delayed = fractional_delay(
            vibration, delays_ms * sample_rate / 1000.0, pad, length
        )
        delayed /= np.sqrt(np.mean(delayed**2, axis=0, keepdims=True)) + 1e-12
        window_rms = np.sqrt(np.mean(target.astype(np.float64) ** 2, axis=0))
        floor = contract["snr_rule"]["floor_fraction_of_train_rms"] * train_rms
        reference = np.maximum(window_rms, floor)
        snr_db = float(contract["continuous_eval_snr_db"])
        vibration_rms = reference * 10.0 ** (-snr_db / 20.0) * np.abs(gains)
        axes = delayed * (np.sign(gains) * vibration_rms)[None, :]
        corrupted = (target.astype(np.float64) + axes).astype(np.float32)
        reconstructed = predict_continuous(model, corrupted, mean, std)

        row = {
            "checkpoint": checkpoint,
            "test_set": "continuous_unseen_frequency",
            "source_id": source_id,
            "nominal_frequency_hz": nominal,
            "snr_db": snr_db,
            "start_sample": start,
        }
        for label, signal in (("corrupted", corrupted), ("target", target), ("denoised", reconstructed)):
            errors = attitude_drift(signal[:, 3:6], quaternion, sample_rate)
            for horizon, error in errors.items():
                row[f"{label}_drift_deg_{horizon}s"] = error
        results.append(row)
    return results


def main(paths):
    proc = ROOT / "data" / "processed"
    contract = load_config(ROOT)
    protocol = load_dataset_protocol(proc)
    if protocol["version"] != contract["data_protocol_version"]:
        raise ValueError(
            f"dataset protocol {protocol['version']} does not match contract "
            f"{contract['data_protocol_version']}; rebuild the dataset"
        )
    if protocol.get("generator_frequency_jitter_fraction") != contract["gen_freq_jitter_fraction"]:
        raise ValueError("dataset generator-frequency protocol does not match configs/contract.yaml")
    if protocol.get("continuous_eval_snr_db") != contract["continuous_eval_snr_db"]:
        raise ValueError("continuous evaluation SNR does not match configs/contract.yaml")
    data = {n: load_raw(proc, n) for n in TEST_SETS}
    allrows = []
    for p in paths:
        p = Path(p); model, mean, std = load_ckpt(p, protocol["version"]); rows = []
        for name, (xin, xt, y, m) in data.items():
            xhat, pred = predict(model, xin, mean, std)
            groups = sorted(m.group.unique(), key=lambda g: (CASE_ORDER.index(g.split(" ")[0]), g)) + ["ALL"]
            for grp in groups:
                idx = np.arange(len(m)) if grp == "ALL" else np.where(m.group.values == grp)[0]
                r = dict(checkpoint=p.stem, test_set=name, case=grp, n_windows=len(idx), **metrics(xhat[idx], xin[idx], xt[idx]))
                if pred is not None:
                    r.update(f1_normal=f1(pred[idx], y[idx], 0), f1_fault=f1(pred[idx], y[idx], 1))
                    r.update(boundary_metrics(
                        pred[idx],
                        y[idx],
                        tolerance_samples=round(BOUNDARY_TOLERANCE_SECONDS * contract["fs_hz"]),
                        sample_rate=contract["fs_hz"],
                    ))
                rows.append(r)
        df = pd.DataFrame(rows); df.round(4).to_csv(ROOT / "results" / f"quick_{p.stem}.csv", index=False)
        allrows.append(df); print(df.round(3).to_string(index=False))
        drift = pd.DataFrame(
            continuous_drift_rows(model, p.stem, mean, std, proc, contract, protocol)
        )
        drift.round(4).to_csv(ROOT / "results" / f"continuous_drift_{p.stem}.csv", index=False)
        print("\ncontinuous attitude drift:\n", drift.round(3).to_string(index=False))
    full = pd.concat(allrows)
    num = [c for c in full.columns if c not in ("checkpoint", "test_set", "case", "n_windows")]
    summ = full.groupby(["test_set", "case"], sort=False)[num].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(ROOT / "results" / "quick_summary.csv")
    print("\nmean over checkpoints:\n", summ.to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
