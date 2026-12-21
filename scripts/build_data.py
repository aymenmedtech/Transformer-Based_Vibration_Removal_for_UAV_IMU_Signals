"""Rebuild the paired dataset (shards + meta.csv) exactly as Part 4 of CS495_Deliverable2_Final.ipynb does.

Usage:  python scripts/build_data.py            (run from the project root)
Writes data/processed/norm_stats.npz and data/processed/<set>/shard_*.npz + meta.csv.
The code is copied from notebook cells 80-91 with no change to seeds or logic, so the result matches the
team's reference metadata in data/processed/reference/ row for row.
"""
import json, sys, time
from pathlib import Path

import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vibration as V
from src.inject import add_sensor_noise, inject, load_config
from src.splits import validate_splits

CT = yaml.safe_load((ROOT / "configs" / "contract.yaml").read_text())
FS, W, S, SEED, GAP = CT["fs_hz"], CT["window"], CT["stride"], CT["seed"], CT["split_gap_samples"]
BLOCK = CT["split_block_seconds"] * FS
CASE_NAMES = sorted(CT["cases"], key=CT["cases"].get)
CH = CT["channels"]
PROC = ROOT / "data" / "processed"
cfg = load_config(ROOT)
V.validate_generator_frequency_holdout(CT)

x_clean = np.load(PROC / "clean_body_960.npy").astype(np.float32)
clip_mask = np.load(PROC / "clip_mask_960.npy").astype(bool)
T = len(x_clean)
if x_clean.ndim != 2 or x_clean.shape[1] != len(CH):
    raise ValueError(f"clean_body_960.npy must have shape [samples,{len(CH)}], got {x_clean.shape}")
if clip_mask.shape != (T,):
    raise ValueError(f"clip_mask_960.npy must have shape [{T}], got {clip_mask.shape}")
if not np.isfinite(x_clean).all():
    raise ValueError("clean_body_960.npy contains non-finite values")

# ---- 4.1 split (never rewritten once it exists)
splits_path = ROOT / "splits.json"
n_blocks = T // BLOCK
if splits_path.exists():
    SPL = json.loads(splits_path.read_text())
else:
    perm = np.random.default_rng(SEED).permutation(n_blocks).tolist()
    n_val = max(1, round(CT["split_ratio"]["val"] * n_blocks))
    n_test = max(1, round(CT["split_ratio"]["test"] * n_blocks))
    n_train = n_blocks - n_val - n_test
    SPL = dict(seed=SEED, fs_hz=FS, block_samples=BLOCK, gap_samples=GAP, n_blocks=n_blocks, total_samples=T,
               train=sorted(perm[:n_train]), val=sorted(perm[n_train:n_train + n_val]), test=sorted(perm[n_train + n_val:]))
    validate_splits(SPL, seed=SEED, fs_hz=FS, block_samples=BLOCK, gap_samples=GAP, total_samples=T)
    splits_path.write_text(json.dumps(SPL, indent=2))
validate_splits(SPL, seed=SEED, fs_hz=FS, block_samples=BLOCK, gap_samples=GAP, total_samples=T)
print({k: SPL[k] for k in ["train", "val", "test"]})

# ---- 4.2 windows
csum = np.concatenate([[0], np.cumsum(clip_mask.astype(np.int64))])
def enumerate_windows(split):
    kept = []
    for b in SPL[split]:
        b0, b1 = b * BLOCK, (b + 1) * BLOCK
        for s in range(b0, b1 - W + 1, S):
            if s < b0 + GAP or s + W > b1 - GAP: continue
            if csum[s + W] - csum[s] > 0: continue
            kept.append((b, s))
    return kept
WINDOWS = {sp: enumerate_windows(sp) for sp in ["train", "val", "test"]}
print({k: len(v) for k, v in WINDOWS.items()})

# ---- 4.3 normalization (train clean signal only)
train_mask = np.zeros(T, bool)
for b in SPL["train"]: train_mask[b * BLOCK:(b + 1) * BLOCK] = True
use = train_mask & ~clip_mask
if not use.any():
    raise ValueError("the train split contains no unclipped samples for normalization")
MEAN = x_clean[use].mean(0).astype(np.float32)
STD = np.maximum(x_clean[use].std(0), 1e-6).astype(np.float32)
TRAIN_RMS = np.sqrt((x_clean[use].astype(np.float64) ** 2).mean(0))
np.savez(PROC / "norm_stats.npz", mean=MEAN, std=STD, rms=TRAIN_RMS.astype(np.float32), channels=np.array(CH))
x_target = add_sensor_noise(x_clean, np.random.default_rng(SEED), cfg)
if not np.isfinite(x_target).all():
    raise ValueError("sensor-noise target contains non-finite values")

# ---- 4.4 build sets
class ForcedSource:
    def __init__(self, lib, source): self.lib, self.source = lib, source
    def sample(self, case, n, rng, role): return self.lib.sample(case, n, rng, role, source=self.source)
    def list_sources(self, role): return self.lib.list_sources(role)

V.build_library(ROOT, force=False, verbose=False)
lib = V.VibrationLibrary(ROOT)
role_overlaps = V.recording_overlap(lib.roles)
if any(role_overlaps.values()):
    raise ValueError(f"recording sources leak across data roles: {role_overlaps}")
SET_SPEC = {
    "train":              dict(blocks="train", role="train", cases=CASE_NAMES),
    "val":                dict(blocks="val",   role="val",   cases=CASE_NAMES),
    "test_main":          dict(blocks="test",  role="train", cases=CASE_NAMES),
    "test_unseen_freq":   dict(blocks="test",  role="test",  cases=["time_varying"]),
    "test_unseen_source": dict(blocks="test",  role="test",  cases=["real_source"]),
}
SET_ID = {k: i for i, k in enumerate(SET_SPEC)}
SHARD = 2000
META_COLS = ["window_id", "split", "block_id", "t_start", "case", "snr_db", "source_id", "f0_min", "f0_max", "seed"]
protocol_path = PROC / "dataset_manifest.json"
if protocol_path.exists():
    protocol_path.unlink()

def build_set(name):
    spec = SET_SPEC[name]; wins = WINDOWS[spec["blocks"]]
    out = PROC / name; out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("shard_*.npz"): f.unlink()
    rows, buf, k = [], dict(x_corrupt=[], x_clean=[], y_state=[]), 0
    def flush():
        nonlocal k, buf
        if buf["x_corrupt"]:
            np.savez_compressed(out / f"shard_{k:03d}.npz", x_corrupt=np.stack(buf["x_corrupt"]).astype(np.float32),
                                x_clean=np.stack(buf["x_clean"]).astype(np.float32), y_state=np.stack(buf["y_state"]).astype(np.uint8))
            k += 1; buf = dict(x_corrupt=[], x_clean=[], y_state=[])
    t0 = time.time()
    for i, (b, s) in enumerate(wins):
        seed = SEED * 10_000_000 + SET_ID[name] * 1_000_000 + i
        rng = np.random.default_rng(seed)
        case = spec["cases"][i % len(spec["cases"])]
        lib_i = ForcedSource(lib, "fan" if i % 2 == 0 else "mendeley") if name == "test_unseen_source" else lib
        tgt = x_target[s:s + W]
        xc, v, y, meta = inject(tgt.copy(), case, lib_i, rng, spec["role"], train_rms=TRAIN_RMS)
        if not np.array_equal(xc - tgt, v):
            raise RuntimeError(f"{name} window {i} violates the exact additive-target identity")
        if not np.isfinite(xc).all():
            raise ValueError(f"{name} window {i} contains non-finite input values")
        buf["x_corrupt"].append(xc); buf["x_clean"].append(tgt); buf["y_state"].append(y)
        rows.append(dict(window_id=f"{name}-{i:06d}", split=name, block_id=b, t_start=s, case=case, snr_db=meta["snr_db"],
                         source_id=meta["source_id"], f0_min=meta["f0_min"], f0_max=meta["f0_max"], seed=seed))
        if len(buf["x_corrupt"]) == SHARD: flush()
    flush()
    df = pd.DataFrame(rows)[META_COLS]; df.to_csv(out / "meta.csv", index=False)
    print(f"{name:20s} {len(df):6d} windows, {k} shard(s), {time.time() - t0:.1f}s")
    return df

META = pd.concat([build_set(n) for n in SET_SPEC], ignore_index=True)
META.to_csv(PROC / "meta.csv", index=False)

# ---- check against the team's files
ref_dir = PROC / "reference"
if ref_dir.exists():
    ref_ns = np.load(ref_dir / "norm_stats.npz")
    if not (np.allclose(ref_ns["mean"], MEAN) and np.allclose(ref_ns["std"], STD)):
        raise ValueError("normalization statistics differ from the team's reference")
    for n in SET_SPEC:
        a = pd.read_csv(PROC / n / "meta.csv"); b = pd.read_csv(ref_dir / f"meta_{n}.csv")
        same = a[["window_id", "block_id", "t_start", "case", "source_id", "seed"]].equals(b[["window_id", "block_id", "t_start", "case", "source_id", "seed"]]) \
            and np.allclose(a.snr_db, b.snr_db)
        print(f"{n:20s} matches stable team meta: {same}")
        if not same:
            raise ValueError(f"{n} differs from the stable team reference metadata")

jitter = float(CT["gen_freq_jitter_fraction"])
for row in META.loc[META.case == "time_varying"].itertuples():
    source_id = str(row.source_id)
    if not source_id.startswith("gen:f"):
        raise ValueError(f"time-varying window has a non-generator source: {row.source_id}")
    nominal = float(source_id.split(":f", 1)[1])
    low, high = nominal * (1 - jitter), nominal * (1 + jitter)
    if float(str(row.f0_min)) < low - 1e-5 or float(str(row.f0_max)) > high + 1e-5:
        raise ValueError(f"{row.window_id} has fundamental range outside [{low}, {high}] Hz")

def frequency_bands(freqs):
    return {str(freq): [freq * (1 - jitter), freq * (1 + jitter)] for freq in freqs}

protocol = {
    "version": CT["data_protocol_version"],
    "sample_rate_hz": FS,
    "block_samples": BLOCK,
    "gap_samples": GAP,
    "clean_samples": T,
    "test_blocks": SPL["test"],
    "generator_frequency_jitter_fraction": jitter,
    "continuous_eval_snr_db": CT["continuous_eval_snr_db"],
    "train_frequency_bands_hz": frequency_bands(CT["gen_freq_train_hz"]),
    "test_frequency_bands_hz": frequency_bands(CT["gen_freq_test_hz"]),
}
protocol_path.write_text(json.dumps(protocol, indent=2))
print("done")
