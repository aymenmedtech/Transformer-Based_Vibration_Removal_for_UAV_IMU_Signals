"""Person 3 injection pipeline. Shared settings come from configs/contract.yaml."""
INJECT_YAML = """
# Person 3 parameters (injection). Shared settings live in contract.yaml.

# --- BMI270 sensor noise (Bosch BST-BMI270-DS000, rev 1.2, Section 1, Tables 2 and 3) ---
# Accelerometer, normal mode, +-8 g, 25 C:       0.16 mg/sqrt(Hz)  (Table 2, "Output Noise")
# Gyroscope, performance mode, 25 C:             0.007 dps/sqrt(Hz) (Table 3, "Output Noise")
#   (normal mode is 0.010 dps/sqrt(Hz); performance mode chosen as the realistic flight-controller setting)
bmi270:
  accel_noise_density_ug_per_rthz: 160.0
  gyro_noise_density_dps_per_rthz: 0.007
  g0: 9.80665
  source: "Bosch Sensortec BMI270 datasheet BST-BMI270-DS000 rev 1.2, Table 2 and Table 3"

# --- SNR rule (contract 3.4) ---
snr_rule:
  floor_fraction_of_train_rms: 0.25
  # per-channel RMS of the TRAIN-split clean signal [ax,ay,az,gx,gy,gz].
  # Person 4: fill from norm_stats.npz (or pass train_rms= to inject()).  null -> floor disabled.
  train_rms: null

# --- fractional delay ---
delay:
  pad_samples: 16     # extra samples drawn from the source so delayed copies need no edge padding

"""
"""Person 3 - mixing vibration into a clean IMU window.

Public API (contract 3.3):
    inject(x_clean, case, lib, rng, role) -> x_corrupt, v_axes, y_state, meta
plus helpers:
    add_sensor_noise(x, rng)   - BMI270 white noise, added ONCE to the whole clean signal (that is the target)
    fractional_delay(v, delays, pad, T) - cubic-interpolated per-channel delay

Conventions
-----------
* `x_clean` passed to inject() is the TARGET: clean motion + BMI270 noise (see add_sensor_noise).
  inject() never adds noise itself, so input and target share exactly the same noise.
* x_corrupt = x_clean + v_axes, bit-exact in float32 (v_axes is defined as x_corrupt - x_clean).
* All randomness comes from the `rng` argument (np.random.Generator).
"""
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline

CASES = ("time_varying", "overlap", "broadband", "real_source")


# --------------------------------------------------------------------------- config
def load_config(root: str | Path | None = None) -> dict:
    project_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    with open(project_root / "configs" / "contract.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update(yaml.safe_load(INJECT_YAML))
    return cfg


_CFG = None


def _cfg(cfg):
    global _CFG
    if cfg is not None:
        return cfg
    if _CFG is None:
        _CFG = load_config()
    return _CFG


# --------------------------------------------------------------------------- sensor noise
def sensor_noise_sigma(cfg=None) -> np.ndarray:
    """Per-channel std of BMI270 white noise at the contract sampling rate [m/s^2 x3, rad/s x3]."""
    cfg = _cfg(cfg)
    b, fs = cfg["bmi270"], cfg["fs_hz"]
    bw = np.sqrt(fs / 2.0)  # noise density * sqrt(Nyquist bandwidth)
    sa = b["accel_noise_density_ug_per_rthz"] * 1e-6 * b["g0"] * bw
    sg = np.deg2rad(b["gyro_noise_density_dps_per_rthz"]) * bw
    return np.array([sa, sa, sa, sg, sg, sg])


def add_sensor_noise(x: np.ndarray, rng: np.random.Generator, cfg=None) -> np.ndarray:
    """White Gaussian BMI270 noise. Call ONCE on the clean signal [T,6]; the result is the target."""
    sig = sensor_noise_sigma(cfg)
    return (x.astype(np.float64) + rng.standard_normal(x.shape) * sig).astype(np.float32)


# --------------------------------------------------------------------------- helpers
def _rms(a, axis: int | None = 0):
    return np.sqrt(np.mean(np.square(a, dtype=np.float64), axis=axis))


def fractional_delay(v: np.ndarray, delays: np.ndarray, pad: int, T: int) -> np.ndarray:
    """Delay one waveform by a different (fractional) number of samples per channel.

    v: [T+pad(+) ] source waveform; output[k, c] = v(pad + k - delays[c]) via cubic spline.
    Requires pad >= max(delays) + 2 so no extrapolation is needed.  Returns [T, C] float64.
    """
    assert pad >= np.max(delays) + 2, "pad too small for requested delay"
    spl = CubicSpline(np.arange(len(v)), v)
    t = pad + np.arange(T)[:, None] - np.asarray(delays)[None, :]
    return spl(t)


# --------------------------------------------------------------------------- main function
def inject(x_clean, case, lib, rng, role, *, cfg=None, train_rms=None, snr_db=None):
    """Create the shaken version of one clean window.

    Parameters
    ----------
    x_clean : [T,6] float32  target window (clean motion + sensor noise), body frame
    case    : 'time_varying' | 'overlap' | 'broadband' | 'real_source' (or its integer id)
    lib     : object with sample(case, n, rng, role) -> v[n], rpm[n], label[n], source_id
    rng     : np.random.Generator
    role    : 'train' | 'val' | 'test' (decides which vibration sources lib may use)
    train_rms : [6] per-channel RMS of the train-split clean signal (for the 0.25 floor).
                Default: cfg['snr_rule']['train_rms']; if still None the floor is disabled.
    snr_db  : force the window SNR (testing / sanity sweeps); default sampled uniformly in the SNR range.

    Returns
    -------
    x_corrupt [T,6] float32, v_axes [T,6] float32, y_state [T] uint8, meta dict
    """
    cfg = _cfg(cfg)
    x_clean = np.asarray(x_clean)
    T = int(cfg["window"])
    if x_clean.shape != (T, 6):
        raise ValueError(f"x_clean must be [{T},6], got {x_clean.shape}")
    x32 = x_clean.astype(np.float32, copy=False)
    if isinstance(case, (int, np.integer)):
        case = {v: k for k, v in cfg["cases"].items()}[int(case)]
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}; expected one of {CASES}")
    fs = cfg["fs_hz"]
    pad = int(cfg["delay"]["pad_samples"])

    # 1. vibration waveform from the library (n = T + pad so delayed copies never run off the edge)
    v, rpm, label, source_id = lib.sample(case, T + pad, rng, role)
    v = np.asarray(v, np.float64)
    v = v - v[pad:pad + T].mean()
    w_rms = _rms(v[pad:pad + T], axis=None)
    if not np.isfinite(w_rms) or w_rms <= 0:
        raise ValueError(f"vibration source {source_id!r} returned a flat/invalid waveform")
    v = v / w_rms
    rpm = np.asarray(rpm, np.float64)[pad:pad + T]
    y_state = np.asarray(label)[pad:pad + T].astype(np.uint8)

    # 2. spread over 6 channels: gain (random sign) and fractional delay per channel
    glo, ghi = cfg["axis_gain_range"]
    dlo, dhi = cfg["axis_delay_ms_range"]
    gains = rng.uniform(glo, ghi, 6) * rng.choice([-1.0, 1.0], 6)
    delays_ms = rng.uniform(dlo, dhi, 6)
    w = fractional_delay(v, delays_ms * fs / 1000.0, pad, T)           # [T,6]
    w = w / _rms(w)[None, :]                                            # exact unit RMS per channel

    # 3. strength: SNR rule (contract 3.4).  One SNR per window, then per-axis gain.
    slo, shi = cfg["snr_db_range"]
    snr = float(rng.uniform(slo, shi)) if snr_db is None else float(snr_db)
    win_rms = _rms(x32)
    if train_rms is None:
        train_rms = cfg["snr_rule"].get("train_rms")
    if train_rms is None:
        ref = win_rms
        floor_active = np.zeros(6, bool)
    else:
        floor = cfg["snr_rule"]["floor_fraction_of_train_rms"] * np.asarray(train_rms, np.float64)
        ref = np.maximum(win_rms, floor)
        floor_active = floor > win_rms
    v_target_rms = ref * 10.0 ** (-snr / 20.0) * np.abs(gains)
    v64 = w * (np.sign(gains) * v_target_rms / 1.0)[None, :]

    # 4. mix.  v_axes is defined as the exact float32 difference so x_corrupt - x_clean == v_axes bit-for-bit.
    x_corrupt = (x32 + v64.astype(np.float32)).astype(np.float32)
    v_axes = (x_corrupt - x32).astype(np.float32)

    snr_target_ch = snr - 20.0 * np.log10(np.abs(gains))
    snr_meas_ch = 20.0 * np.log10(ref / _rms(v_axes))

    # 5. frequency range of the fundamental
    f0 = rpm / 60.0
    if np.any(f0 > 0):
        f0_min, f0_max = float(f0[f0 > 0].min()), float(f0.max())
    elif case == "broadband":
        f0_min, f0_max = map(float, cfg["broadband_band_hz"])
    else:
        f0_min = f0_max = float("nan")

    meta = dict(
        case=case, case_id=int(cfg["cases"][case]), role=role, source_id=source_id,
        snr_db=snr, snr_target_ch=snr_target_ch, snr_meas_ch=snr_meas_ch,
        gains=gains, delays_ms=delays_ms, ref_rms=ref, win_rms=win_rms, floor_active=floor_active,
        f0_min=f0_min, f0_max=f0_max, f0_hz=f0.astype(np.float32),
        fault_frac=float(y_state.mean()),
    )
    return x_corrupt, v_axes, y_state, meta
