"""Person 2: vibration library (real + generated) at 960 Hz.

Public interface (contract section 3.3):
    lib = VibrationLibrary(project_root)
    lib.list_sources(role)                       -> list[str]
    lib.sample(case, n, rng, role, source=None)  -> v [n] float32, rpm [n] float32,
                                                    label [n] uint8, source_id str

`source` is optional and not in the contract signature. It forces a source id or
a dataset prefix ("mendeley", "fan", "gen") so Person 4 can build
test_unseen_source / test_unseen_freq. It still has to be allowed for `role`.

Scale: real sources keep their native units (Mendeley: sensor volts, fan: g).
Generated vibration has unit RMS. Person 3's inject() rescales every waveform
with the SNR rule (contract 3.4), so absolute scale does not matter.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import io as sio
from scipy import signal

FS = 960                     # contract sampling rate
MENDELEY_FS = 200_000        # native rate of the bearing set
ENCODER_PPR = 1024           # encoder cycles per revolution (Huang & Baddour 2018)
FAN_FS = 50                  # UCI 846: one record every 20 ms
FAN_MAX_RPM = 1900           # Akasa AK-FN059 max speed
ROLES = ("train", "val", "test")
CASES = ("time_varying", "overlap", "broadband", "real_source")

CONDITIONS = {"H": "healthy", "I": "inner_race", "O": "outer_race",
              "B": "ball", "C": "combined"}
PROFILES = {"A": "increasing", "B": "decreasing",
            "C": "increasing_then_decreasing", "D": "decreasing_then_increasing"}

# Role assignment (contract 3.4 + Person 2 step 7). Decided after inspecting the files.
MENDELEY_TEST_PROFILE = "D"  # whole speed profile held out for test
MENDELEY_VAL_TRIAL = 3       # one trial per condition x profile goes to val


# --------------------------------------------------------------------------- paths
def paths(root: str | Path) -> dict:
    root = Path(root)
    return {
        "root": root,
        "contract": root / "configs" / "contract.yaml",
        "mendeley_raw": root / "data" / "raw" / "mendeley_v43hmbwxpm",
        "fan_raw": root / "data" / "raw" / "uci_accelerometer_846" / "accelerometer.csv",
        "lib_dir": root / "data" / "processed" / "vibration",
        "mendeley_npz": root / "data" / "processed" / "vibration" / "mendeley_960.npz",
        "fan_npz": root / "data" / "processed" / "vibration" / "fan_960.npz",
        "manifest": root / "data" / "processed" / "vib_manifest.csv",
        "roles": root / "data" / "processed" / "vib_roles.json",
        "figures": root / "figures",
    }


def load_contract(root) -> dict:
    with open(paths(root)["contract"], "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ Mendeley set
def parse_mendeley_name(name: str) -> dict:
    m = re.fullmatch(r"([HIOBC])-([ABCD])-([123])\.mat", name)
    if not m:
        raise ValueError(f"unexpected file name {name}")
    c, p, t = m.groups()
    return {"condition": CONDITIONS[c], "cond_code": c, "speed_profile": p,
            "profile_name": PROFILES[p], "trial": int(t),
            "health": "Normal" if c == "H" else "Fault",
            "label": 0 if c == "H" else 1,
            "source_id": f"mendeley:{c}-{p}-{t}"}


def load_mendeley_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Channel_1 = accelerometer, Channel_2 = encoder pulse train (0 / ~4.3 V), 200 kHz."""
    d = sio.loadmat(path)
    return d["Channel_1"].ravel().astype(np.float64), d["Channel_2"].ravel().astype(np.float64)


def shaft_freq_from_encoder(enc: np.ndarray, fs_in: int = MENDELEY_FS,
                            fs_out: int = FS, n_out: int | None = None,
                            smooth_s: float = 0.05) -> np.ndarray:
    """Shaft frequency (Hz) on the fs_out grid, derived at the native rate.

    The encoder channel is a square pulse train (ENCODER_PPR pulses per rev).
    Resampling it to 960 Hz would wipe out the pulses, so we detect rising edges
    at 200 kHz, build the cumulative revolution count, interpolate that onto the
    960 Hz grid and differentiate.
    """
    thr = 0.5 * (np.percentile(enc, 5) + np.percentile(enc, 95))
    b = enc > thr
    edges = np.flatnonzero(~b[:-1] & b[1:]) + 1
    t_edges = edges / fs_in
    revs = np.arange(len(edges)) / ENCODER_PPR
    if n_out is None:
        n_out = int(round(len(enc) * fs_out / fs_in))
    t_out = np.arange(n_out) / fs_out
    rev_out = np.interp(t_out, t_edges, revs)
    f = np.gradient(rev_out, 1.0 / fs_out)
    k = max(1, int(smooth_s * fs_out))
    f = np.convolve(f, np.ones(k) / k, mode="same")
    # edges of the record: hold the last reliable value
    f[:k] = f[k]
    f[-k:] = f[-k - 1]
    return f


def to_960(x: np.ndarray) -> np.ndarray:
    """200 kHz -> 960 Hz. resample_poly applies a FIR anti-aliasing low-pass at 480 Hz."""
    return signal.resample_poly(x, 3, 625)


def energy_share_below(x: np.ndarray, fs: float, f_cut: float = 480.0) -> float:
    f, p = signal.welch(x - x.mean(), fs=fs, nperseg=1 << 16)
    return float(p[f < f_cut].sum() / p.sum())


def process_mendeley(root, verbose: bool = True) -> pd.DataFrame:
    """Convert every Mendeley file to 960 Hz. Saves mendeley_960.npz, returns manifest rows."""
    P = paths(root)
    files = sorted(P["mendeley_raw"].glob("*.mat"))
    if len(files) != 60:
        raise RuntimeError(f"expected 60 .mat files, found {len(files)} in {P['mendeley_raw']}")
    arrays, rows = {}, []
    for i, fp in enumerate(files):
        acc, enc = load_mendeley_raw(fp)
        info = parse_mendeley_name(fp.name)
        v = to_960(acc)
        v = (v - v.mean()).astype(np.float32)               # remove DC
        fsh = shaft_freq_from_encoder(enc, n_out=len(v)).astype(np.float32)
        key = info["source_id"].split(":")[1]
        arrays[f"{key}__v"] = v
        arrays[f"{key}__fshaft"] = fsh
        rows.append({
            "file": fp.name, "dataset": "mendeley_v43hmbwxpm", **info,
            "f_shaft_min": float(np.percentile(fsh, 1)),
            "f_shaft_max": float(np.percentile(fsh, 99)),
            "rms": float(np.sqrt(np.mean(v.astype(np.float64) ** 2))),
            "rms_native": float(acc.std()),
            "energy_below_480": energy_share_below(acc, MENDELEY_FS),
            "fs_native": MENDELEY_FS, "n_samples_native": len(acc),
            "fs": FS, "n_samples": len(v), "units": "V (accelerometer output)",
            "sha256": sha256(fp),
        })
        if verbose and (i % 10 == 0 or i == len(files) - 1):
            print(f"  [{i + 1:2d}/60] {fp.name}: f_shaft {rows[-1]['f_shaft_min']:.1f}-"
                  f"{rows[-1]['f_shaft_max']:.1f} Hz, energy<480Hz {rows[-1]['energy_below_480']:.3f}")
    P["lib_dir"].mkdir(parents=True, exist_ok=True)
    np.savez_compressed(P["mendeley_npz"], **arrays)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- fan set
def process_fan(root) -> pd.DataFrame:
    """UCI 846 / Kaggle fan set: 3 weight configs x 17 speeds x 3000 records at 50 Hz.

    Each (wconfid, pctid) segment is reduced to one waveform: remove the per-axis
    mean (gravity), project on the first principal axis, then upsample 50 -> 960 Hz
    (resample_poly(x, 96, 5)). The upsampled copy has no content above 25 Hz.
    Label: wconfid 1 ('red', the configuration the authors call normal) = Normal,
    2 and 3 (perpendicular / opposite weights = imbalance) = Fault.
    """
    P = paths(root)
    df = pd.read_csv(P["fan_raw"])
    arrays, rows = {}, []
    file_hash = sha256(P["fan_raw"])
    for (w, p), g in df.groupby(["wconfid", "pctid"], sort=True):
        w_i, p_i = int(str(w)), int(str(p))
        xyz = g[["x", "y", "z"]].to_numpy(np.float64)
        xyz = xyz - xyz.mean(0)
        _, s, vt = np.linalg.svd(xyz, full_matrices=False)
        x50 = xyz @ vt[0]
        v = signal.resample_poly(x50, 96, 5)
        v = (v - v.mean()).astype(np.float32)
        key = f"w{w_i}-p{p_i}"
        arrays[f"{key}__v"] = v
        arrays[f"{key}__v50"] = x50.astype(np.float32)
        rpm = p_i / 100 * FAN_MAX_RPM
        rows.append({
            "file": P["fan_raw"].name, "dataset": "uci_846_fan", "condition": f"wconfid_{w_i}",
            "cond_code": str(w_i), "speed_profile": f"pct{p_i}", "profile_name": "constant",
            "trial": 1, "health": "Normal" if w_i == 1 else "Fault", "label": 0 if w_i == 1 else 1,
            "source_id": f"fan:{key}", "wconfid": w_i, "pctid": p_i,
            "f_shaft_min": rpm / 60, "f_shaft_max": rpm / 60,
            "rms": float(np.sqrt(np.mean(v.astype(np.float64) ** 2))),
            "rms_native": float(x50.std()), "energy_below_480": 1.0,
            "pc1_var_share": float(s[0] ** 2 / (s ** 2).sum()),
            "fs_native": FAN_FS, "n_samples_native": len(g), "fs": FS, "n_samples": len(v),
            "units": "g (MMA8452Q)", "sha256": file_hash,
        })
    np.savez_compressed(P["fan_npz"], **arrays)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- generator
def _rpm_profile(f_nom: float, n: int, rng: np.random.Generator,
                 lo: float = 0.8, hi: float = 1.2,
                 f_clip: tuple[float, float] | None = None) -> np.ndarray:
    """Piecewise profile of steps and ramps around f_nom (Hz)."""
    n_seg = int(rng.integers(2, 5))
    cuts = np.sort(rng.choice(np.arange(n // 10, n - n // 10), n_seg - 1, replace=False))
    bounds = np.concatenate([[0], cuts, [n]])
    f = np.empty(n)
    level = f_nom * rng.uniform(lo, hi)
    for a, b in zip(bounds[:-1], bounds[1:]):
        new = f_nom * rng.uniform(lo, hi)
        if rng.random() < 0.5:                       # step
            f[a:b] = new
        else:                                        # ramp
            f[a:b] = np.linspace(level, new, b - a)
        level = new
    if f_clip is not None:
        f = np.clip(f, *f_clip)
    return f


def generate(f_nom: float | None, n: int, rng: np.random.Generator, *, kind: str = "tonal",
             overlap: bool = False, p_fault: float = 0.5, fs: int = FS,
             band: tuple[float, float] = (10.0, 200.0),
             overlap_band: tuple[float, float] = (5.0, 20.0),
             frequency_jitter_fraction: float = 0.05) -> dict:
    """Synthetic vibration at fs.

    kind="tonal": RPM profile (steps + ramps) -> harmonics 1..3 whose amplitude
    grows with RPM^2 -> resonance boost -> plus band-limited noise.
    kind="broadband": band-limited noise only (band, default 10-200 Hz).
    overlap=True: the base frequency is drawn inside overlap_band (5-20 Hz).
    Fault events (with prob p_fault): growing imbalance (1x amplitude ramps up)
    or amplitude modulation. label=1 while the event is active.
    Returns dict(v, rpm, label, meta); v has unit RMS.
    """
    pad = 512
    N = n + 2 * pad
    t = np.arange(N) / fs
    nyq = fs / 2
    sos_band = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    label = np.zeros(N, np.uint8)
    harm = np.zeros((3, N))
    g_res = 0.0
    f0: np.ndarray | None = None
    meta = {"kind": kind, "overlap": overlap, "fault_type": None}

    if kind == "broadband":
        v = np.asarray(signal.sosfilt(sos_band, rng.standard_normal(N)))
        rpm = np.zeros(N)
        f0 = None
    elif kind == "tonal":
        if overlap:
            f_nom = float(rng.uniform(overlap_band[0], overlap_band[1]))
            f0 = _rpm_profile(f_nom, N, rng, 0.75, 1.25, f_clip=overlap_band)
        else:
            if f_nom is None:
                raise ValueError("f_nom is required for a non-overlap tonal signal")
            if not 0 <= frequency_jitter_fraction < 1:
                raise ValueError("frequency_jitter_fraction must be in [0, 1)")
            f0 = _rpm_profile(
                f_nom,
                N,
                rng,
                1.0 - frequency_jitter_fraction,
                1.0 + frequency_jitter_fraction,
            )
        phase = 2 * np.pi * np.cumsum(f0) / fs
        amp_scale = (f0 / f0.mean()) ** 2                       # grows with RPM^2
        c = np.array([1.0, 0.5, 0.25]) * rng.uniform(0.7, 1.3, 3)
        for k in range(3):
            ok = (k + 1) * f0 < 0.95 * nyq                      # never write above Nyquist
            harm[k] = c[k] * amp_scale * np.sin((k + 1) * phase + rng.uniform(0, 2 * np.pi)) * ok
        meta["fault_type"] = None
        # resonance: boost a band of frequencies (structural mode)
        f_res = rng.uniform(60, 300) if not overlap else rng.uniform(15, 60)
        q = rng.uniform(3, 8)
        b_r, a_r = signal.iirpeak(f_res, q, fs=fs)
        g_res = rng.uniform(1.0, 3.0)
        tonal = harm.sum(0)
        tonal = tonal + g_res * np.asarray(signal.lfilter(b_r, a_r, tonal))
        noise = np.asarray(signal.sosfilt(sos_band, rng.standard_normal(N)))
        noise *= rng.uniform(0.05, 0.25) * tonal.std() / (noise.std() + 1e-12)
        v = tonal + noise
        if f0 is None:
            raise RuntimeError("tonal generation did not produce a frequency profile")
        rpm = f0 * 60
        meta.update({"f_res": float(f_res), "q": float(q), "g_res": float(g_res)})
    else:
        raise ValueError(kind)

    if rng.random() < p_fault:
        s = int(rng.uniform(0.1, 0.6) * n) + pad
        e = min(N - pad, s + int(rng.uniform(0.2, 0.5) * n))
        ftype = "imbalance" if (kind == "tonal" and rng.random() < 0.5) else "am"
        if ftype == "imbalance":
            ramp = np.zeros(N)
            ramp[s:e] = np.linspace(0, 1, e - s)   # imbalance grows during the event
            v = v + rng.uniform(1.0, 3.0) * ramp * harm[0] * (1 + g_res)
        else:
            f_m = rng.uniform(2, 10)
            m = rng.uniform(0.5, 0.9)
            mod = np.ones(N)
            mod[s:e] = 1 + m * np.sin(2 * np.pi * f_m * t[s:e])
            v = v * mod
            meta.update({"f_mod": float(f_m), "mod_depth": float(m)})
        label[s:e] = 1
        meta.update({"fault_type": ftype, "fault_start": s - pad, "fault_end": e - pad})

    v = v[pad:pad + n]
    v = v - v.mean()
    v = v / (v.std() + 1e-12)
    rpm = rpm[pad:pad + n]
    label = label[pad:pad + n]
    if f0 is not None:
        meta.update({"f0_min": float(f0[pad:pad + n].min()), "f0_max": float(f0[pad:pad + n].max())})
    else:
        meta.update({"f0_min": float(band[0]), "f0_max": float(band[1])})
    return {"v": v.astype(np.float32), "rpm": rpm.astype(np.float32),
            "label": label.astype(np.uint8), "meta": meta}


# ------------------------------------------------------------------------- roles
def assign_roles(manifest: pd.DataFrame, contract: dict) -> dict:
    validate_generator_frequency_holdout(contract)
    roles = {r: [] for r in ROLES}
    for _, r in manifest.iterrows():
        sid = r["source_id"]
        if r["dataset"].startswith("mendeley"):
            if r["speed_profile"] == MENDELEY_TEST_PROFILE:
                roles["test"].append(sid)
            elif int(r["trial"]) == MENDELEY_VAL_TRIAL:
                roles["val"].append(sid)
            else:
                roles["train"].append(sid)
        elif r["dataset"].startswith("uci_846_fan"):
            roles["test"].append(sid)                       # fan set: test only
    for f in contract["gen_freq_train_hz"]:
        roles["train"].append(f"gen:f{f}")
        roles["val"].append(f"gen:f{f}")                    # val: same freqs, separate seeds
    for f in contract["gen_freq_test_hz"]:
        roles["test"].append(f"gen:f{f}")
    return roles


def validate_generator_frequency_holdout(contract: dict) -> None:
    """Reject generator protocols whose train and held-out fundamental bands overlap."""
    jitter = float(contract["gen_freq_jitter_fraction"])
    if not np.isfinite(jitter) or not 0 <= jitter < 1:
        raise ValueError("gen_freq_jitter_fraction must be in [0, 1)")
    train_freqs = [float(f) for f in contract["gen_freq_train_hz"]]
    test_freqs = [float(f) for f in contract["gen_freq_test_hz"]]
    if (not train_freqs or not test_freqs
            or any(not np.isfinite(f) or f <= 0 for f in train_freqs + test_freqs)):
        raise ValueError("train and test generator frequencies must be non-empty and positive")
    train_bands = [(f * (1 - jitter), f * (1 + jitter)) for f in train_freqs]
    test_bands = [(f * (1 - jitter), f * (1 + jitter)) for f in test_freqs]
    for train_low, train_high in train_bands:
        for test_low, test_high in test_bands:
            if not (train_high < test_low or test_high < train_low):
                raise ValueError(
                    "generator train/test fundamental bands overlap; "
                    "adjust nominal frequencies or gen_freq_jitter_fraction"
                )


def recording_overlap(roles: dict) -> dict:
    """Recording sources (not generator configs) shared between roles. Must be empty."""
    rec = {r: {s for s in roles[r] if not s.startswith("gen:")} for r in ROLES}
    return {f"{a}&{b}": sorted(rec[a] & rec[b])
            for i, a in enumerate(ROLES) for b in ROLES[i + 1:]}


def build_library(root, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Build all library files + vib_manifest.csv + vib_roles.json (cached)."""
    P = paths(root)
    contract = load_contract(root)
    validate_generator_frequency_holdout(contract)
    if P["manifest"].exists() and P["mendeley_npz"].exists() and P["fan_npz"].exists() \
            and P["roles"].exists() and not force:
        manifest = pd.read_csv(P["manifest"])
        jitter = contract["gen_freq_jitter_fraction"]
        for freqs in (contract["gen_freq_train_hz"], contract["gen_freq_test_hz"]):
            for freq in freqs:
                sid = f"gen:f{freq}"
                rows = manifest.index[manifest["source_id"] == sid]
                if len(rows) != 1:
                    raise ValueError(f"expected exactly one generator manifest row for {sid}")
                manifest.loc[rows[0], "f_shaft_min"] = freq * (1 - jitter)
                manifest.loc[rows[0], "f_shaft_max"] = freq * (1 + jitter)
                manifest.loc[rows[0], "frequency_jitter_fraction"] = jitter
        if "frequency_jitter_fraction" not in manifest:
            manifest["frequency_jitter_fraction"] = np.nan
        manifest.to_csv(P["manifest"], index=False)
        if verbose:
            print("library already built, loading", P["manifest"])
        return manifest
    if verbose:
        print("processing Mendeley bearing set (60 files)...")
    m = process_mendeley(root, verbose)
    if verbose:
        print("processing fan set...")
    f = process_fan(root)
    gen_rows = []
    jitter = contract["gen_freq_jitter_fraction"]
    for freqs in (contract["gen_freq_train_hz"], contract["gen_freq_test_hz"]):
        for fr in freqs:
            gen_rows.append({"file": "src/vibration.py::generate", "dataset": "generator",
                             "condition": "synthetic", "health": "Normal/Fault (events)",
                             "label": -1, "speed_profile": "steps+ramps", "trial": 0,
                             "source_id": f"gen:f{fr}", "f_shaft_min": (1 - jitter) * fr,
                             "f_shaft_max": (1 + jitter) * fr, "frequency_jitter_fraction": jitter,
                             "fs": FS, "fs_native": FS,
                             "units": "unit RMS"})
    man = pd.concat([m, f, pd.DataFrame(gen_rows)], ignore_index=True)
    roles = assign_roles(man, contract)
    role_of = {}
    for r in ROLES:
        for s in roles[r]:
            role_of.setdefault(s, []).append(r)
    man["role"] = man["source_id"].map(lambda s: "+".join(role_of.get(s, [])))
    man.to_csv(P["manifest"], index=False)
    with open(P["roles"], "w", encoding="utf-8") as fh:
        json.dump({"mendeley_test_profile": MENDELEY_TEST_PROFILE,
                   "mendeley_val_trial": MENDELEY_VAL_TRIAL, "roles": roles}, fh, indent=1)
    return man


# ------------------------------------------------------------------------ library
class VibrationLibrary:
    """Real + generated vibration at 960 Hz with per-role source restrictions."""

    def __init__(self, root, contract: dict | None = None):
        P = paths(root)
        self.contract = contract or load_contract(root)
        with open(P["roles"], "r", encoding="utf-8") as fh:
            self.roles = json.load(fh)["roles"]
        self.manifest = pd.read_csv(P["manifest"]).set_index("source_id")
        self._rec = {}
        for npz, prefix in ((P["mendeley_npz"], "mendeley"), (P["fan_npz"], "fan")):
            with np.load(npz) as z:
                for k in z.files:
                    key, what = k.split("__")
                    self._rec.setdefault(f"{prefix}:{key}", {})[what] = z[k]
        self.overlap_band = tuple(self.contract["overlap_band_hz"])
        self.broadband_band = tuple(self.contract["broadband_band_hz"])
        validate_generator_frequency_holdout(self.contract)
        self.frequency_jitter_fraction = float(self.contract["gen_freq_jitter_fraction"])

    # ---- contract API
    def list_sources(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        return list(self.roles[role])

    def sample(self, case: str, n: int, rng: np.random.Generator, role: str,
               source: str | None = None):
        if case not in CASES:
            raise ValueError(f"case must be one of {CASES}, got {case!r}")
        allowed = self.list_sources(role)
        match = lambda s: s == source or s.split(":")[0] == source  # noqa: E731
        if source is not None and not any(match(s) for s in allowed):
            raise PermissionError(f"source {source!r} not allowed for role {role!r}")

        if case == "real_source":
            pool = [s for s in allowed if not s.startswith("gen:")]
            if source is not None:
                pool = [s for s in pool if match(s)]
            if not pool:
                raise PermissionError(f"no recording allowed for role={role!r}, source={source!r}")
            sid = pool[int(rng.integers(len(pool)))]
            rec = self._rec[sid]
            L = len(rec["v"])
            if n > L:
                raise ValueError(f"n={n} longer than recording {sid} ({L} samples)")
            s0 = int(rng.integers(0, L - n + 1))
            v = rec["v"][s0:s0 + n].astype(np.float32)
            if "fshaft" in rec:
                rpm = rec["fshaft"][s0:s0 + n] * 60
            else:
                rpm = np.full(n, float(str(self.manifest.loc[sid, "f_shaft_min"])) * 60)
            lab = np.full(n, int(str(self.manifest.loc[sid, "label"])), np.uint8)
            return v, rpm.astype(np.float32), lab, f"{sid}@{s0}"

        gen_allowed = [s for s in allowed if s.startswith("gen:")]
        if source is not None and source.startswith("gen:f"):
            gen_allowed = [source]
        if case == "time_varying":
            sid = gen_allowed[int(rng.integers(len(gen_allowed)))]
            out = generate(float(sid.split(":f")[1]), n, rng, kind="tonal",
                           frequency_jitter_fraction=self.frequency_jitter_fraction)
        elif case == "overlap":
            out = generate(None, n, rng, kind="tonal", overlap=True, overlap_band=self.overlap_band)
            sid = f"gen:overlap{self.overlap_band[0]:g}-{self.overlap_band[1]:g}"
        else:  # broadband
            out = generate(None, n, rng, kind="broadband", band=self.broadband_band)
            sid = f"gen:broadband{self.broadband_band[0]:g}-{self.broadband_band[1]:g}"
        self.last_meta = out["meta"]
        return out["v"], out["rpm"], out["label"], sid


class VibrationLibraryStub:
    """Day-1 stub: same interface, random arrays of the right shape and dtype."""

    def __init__(self, root: str | Path | None = None, contract: dict | None = None):
        self.root = root
        self.contract = contract
        self.roles = {"train": ["gen:f50", "gen:f80", "gen:f110", "mendeley:H-A-1"],
                      "val": ["gen:f50", "mendeley:H-A-3"],
                      "test": ["gen:f65", "gen:f95", "gen:f130", "mendeley:H-D-1", "fan:w1-p20"]}

    def list_sources(self, role):
        return list(self.roles[role])

    def sample(self, case, n, rng, role, source=None):
        if case not in CASES:
            raise ValueError(f"case must be one of {CASES}, got {case!r}")
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {role!r}")
        pool = self.roles[role]
        if source is not None:
            pool = [sid for sid in pool if sid == source or sid.split(":")[0] == source]
        if not pool:
            raise PermissionError(f"source {source!r} not allowed for role {role!r}")
        sid = pool[int(rng.integers(len(pool)))]
        return (rng.standard_normal(n).astype(np.float32),
                rng.uniform(600, 6600, n).astype(np.float32),
                rng.integers(0, 2, n).astype(np.uint8), sid)
