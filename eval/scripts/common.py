"""Shared helpers for Hana's evaluation scripts (CS495 final phase).

Paths: every script takes --root, the project root that holds src/ (Youssef's model code),
data/processed/ (shards built by scripts/build_data.py) and checkpoints/.  Outputs go to --out
(default: the hana_eval folder next to this script).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal

FS, W = 960, 1024
TEST_SETS = ["test_main", "test_unseen_freq", "test_unseen_source"]
CASE_ORDER = ["time_varying", "overlap", "broadband", "real_source"]
MOTION_BAND_HZ = (1.0, 20.0)          # where the drone's own motion lives (proposal: energy mostly below 20 Hz)
HERE = Path(__file__).resolve().parent
OUT_DEFAULT = HERE.parent


def add_src(root):
    root = Path(root)
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    return root


# ----------------------------------------------------------------------------------------- data
def load_set(root, name):
    """Physical units: x_corrupt [N,1024,6], x_clean [N,1024,6], y [N,1024], meta (with 'group')."""
    add_src(root)
    from data import load_raw
    return load_raw(Path(root) / "data" / "processed", name)


def norm_stats(root):
    ns = np.load(Path(root) / "data" / "processed" / "norm_stats.npz")
    return ns["mean"].astype(np.float32), ns["std"].astype(np.float32)


# ----------------------------------------------------------------------------------------- models
class CNNAE(nn.Module):
    """Selima's Deliverable 2 CNN autoencoder (copied from CS495_Deliverable2_Final.ipynb, cell 96)."""

    def __init__(self, c=6):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(c, 32, 7, 2, 3), nn.GELU(), nn.Conv1d(32, 64, 7, 2, 3), nn.GELU(),
                                 nn.Conv1d(64, 128, 7, 2, 3), nn.GELU())
        self.dec = nn.Sequential(nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.GELU(), nn.ConvTranspose1d(64, 32, 4, 2, 1),
                                 nn.GELU(), nn.ConvTranspose1d(32, 32, 4, 2, 1), nn.GELU(), nn.Conv1d(32, c, 7, 1, 3))

    def forward(self, x):
        return self.dec(self.enc(x))


class CNNAEShared(CNNAE):
    """Selima's final CNN autoencoder (Selima_comparison_models.ipynb, cell 11): same layers, team format, no Fault head."""

    def forward(self, x):
        return self.dec(self.enc(x.transpose(1, 2))).transpose(1, 2), None


class BiGRUDenoiser(nn.Module):
    """Selima's BiGRU (Selima_comparison_models.ipynb, cell 11): conv stem (x2 down) -> 2-layer bidirectional GRU
    -> upsample -> clean signal + Fault head."""

    def __init__(self, c=6, hidden=128, layers=2, width=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c, width, 7, 2, 3), nn.GELU())
        self.gru = nn.GRU(width, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.up = nn.Sequential(nn.ConvTranspose1d(2 * hidden, width, 4, 2, 1), nn.GELU(), nn.Conv1d(width, width, 5, 1, 2), nn.GELU())
        self.out = nn.Conv1d(width, c, 1)
        self.fault = nn.Conv1d(width, 2, 1)

    def forward(self, x):
        h = self.stem(x.transpose(1, 2))
        h, _ = self.gru(h.transpose(1, 2))
        h = self.up(h.transpose(1, 2))
        return self.out(h).transpose(1, 2), self.fault(h).transpose(1, 2)


class NoFaultHead(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x)[0], None


SELIMA_CLASSES = {"CNNAE": CNNAEShared, "BiGRUDenoiser": BiGRUDenoiser}


class SharedFormat(nn.Module):
    """Wraps a [B,C,T] -> [B,C,T] network into the team format [B,T,6] -> ([B,T,6], None)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2), None


class Loaded:
    """A loaded checkpoint: model in the shared format plus its normalization statistics."""

    def __init__(self, model, mean, std, name, seed, path):
        self.model, self.mean, self.std, self.name, self.seed, self.path = model, mean, std, name, seed, Path(path)

    @property
    def tag(self):
        return f"{self.name}_seed{self.seed}"


def load_checkpoint(path, root):
    """Loads any team checkpoint.

    * Team format (train.py): dict with model_name, model_kwargs, model, norm_mean, norm_std (and seed / config).
    * Selima's notebook format: dict with model_name, model_class, model_kwargs, state_dict, norm_mean, norm_std, seed.
    * Deliverable 2 CNN autoencoder (cnn_ae_best.pt): a bare state_dict; uses norm_stats.npz. Named "cnn_ae_d2"
      so it never collides with Selima's final cnn_ae_seed42.pt.
    """
    add_src(root)
    from models import build_model
    path = Path(path)
    st = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(st, dict) and "model_name" in st and "model" in st:
        m = build_model(st["model_name"], **st["model_kwargs"])
        m.load_state_dict(st["model"])
        seed = st.get("seed", (st.get("train_cfg") or {}).get("seed"))
        if seed is None:                                  # fall back on the file name ..._seed{S}.pt
            seed = int(path.stem.rsplit("seed", 1)[-1]) if "seed" in path.stem else 0
        name = st.get("run_name") or (st.get("config") or {}).get("run_name") or path.stem.rsplit("_seed", 1)[0]
        mean, std = np.asarray(st["norm_mean"], np.float32), np.asarray(st["norm_std"], np.float32)
    elif isinstance(st, dict) and "model_class" in st and "state_dict" in st:
        cls = st["model_class"]
        if cls == "TransformerNoFault":
            m = NoFaultHead(build_model("transformer", **st["model_kwargs"]))
        elif cls in SELIMA_CLASSES:
            m = SELIMA_CLASSES[cls](**st["model_kwargs"])
        else:
            m = build_model(st.get("model_name", cls), **st["model_kwargs"])
        m.load_state_dict(st["state_dict"])
        name = st.get("model_name") or path.stem.rsplit("_seed", 1)[0]
        seed = st.get("seed", 0)
        mean, std = np.asarray(st["norm_mean"], np.float32), np.asarray(st["norm_std"], np.float32)
    elif isinstance(st, dict) and any(k.startswith("enc.0") for k in st):
        net = CNNAE(); net.load_state_dict(st); m = SharedFormat(net)
        name, seed = "cnn_ae_d2", 42                      # Deliverable 2 run (MSE only), contract seed 42
        mean, std = norm_stats(root)
    else:
        raise ValueError(f"unknown checkpoint format: {path}")
    m.eval()
    return Loaded(m, mean, std, name, int(seed), path)


@torch.no_grad()
def predict(ld, xin, bs=64, threads=None):
    """x_hat in physical units [N,1024,6] and Fault prediction [N,1024] (None if the model has no Fault head)."""
    if threads:
        torch.set_num_threads(threads)
    xs, ps = [], []
    for i in range(0, len(xin), bs):
        x = torch.from_numpy(((xin[i:i + bs] - ld.mean) / ld.std).astype(np.float32))
        xh, lg = ld.model(x)
        xs.append(xh.float().numpy())
        ps.append(None if lg is None else lg.float().argmax(-1).numpy().astype(np.uint8))
    xhat = np.concatenate(xs) * ld.std + ld.mean
    return xhat.astype(np.float32), (None if ps[0] is None else np.concatenate(ps))


# ----------------------------------------------------------------------------------------- classical
LP_HZ, NOTCH_Q, PEAK_RANGE_HZ = 25.0, 15.0, (3.0, 450.0)
SOS_LP = signal.butter(4, LP_HZ, "low", fs=FS, output="sos")


def classical_filter(win, return_peaks=False):
    """Reference filter (identical to the Deliverable 2 baseline): for each channel, find the strongest
    spectral peak (Welch PSD, 3-450 Hz), remove it with a notch (Q = 15), then a 4th-order 25 Hz low-pass.
    Both filters are run forwards and backwards (zero phase). win: [1024,6] physical units."""
    out = np.empty_like(win)
    peaks = np.empty(win.shape[1])
    for c in range(win.shape[1]):
        f, p = signal.welch(win[:, c], fs=FS, nperseg=512)
        m = (f >= PEAK_RANGE_HZ[0]) & (f <= PEAK_RANGE_HZ[1])
        f0 = float(f[m][np.argmax(p[m])])
        b, a = signal.iirnotch(f0, NOTCH_Q, fs=FS)
        out[:, c] = signal.sosfiltfilt(SOS_LP, signal.sosfiltfilt(signal.tf2sos(b, a), win[:, c]))
        peaks[c] = f0
    return (out, peaks) if return_peaks else out


def classical_batch(xin):
    return np.stack([classical_filter(w) for w in xin]).astype(np.float32)


# ----------------------------------------------------------------------------------------- metrics
def rmse(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2)))


def snr_gain_db(xhat, xin, xt):
    """Decibels of vibration removed: 10 log10( ||input - clean||^2 / ||output - clean||^2 ), summed over the group."""
    num = np.sum((xin.astype(np.float64) - xt) ** 2)
    den = np.sum((xhat.astype(np.float64) - xt) ** 2)
    return float(10 * np.log10(num / max(den, 1e-20)))


def window_snr_gain_db(xhat, xin, xt):
    num = np.sum((xin.astype(np.float64) - xt) ** 2, axis=(1, 2))
    den = np.sum((xhat.astype(np.float64) - xt) ** 2, axis=(1, 2))
    return 10 * np.log10(num / np.maximum(den, 1e-20))


def f1(pred, y, c):
    tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
    return float(2 * tp / max(2 * tp + fp + fn, 1)) if (tp + fp + fn) > 0 else float("nan")


SMOOTH = 51           # samples (53 ms) majority filter on the predicted Fault label before finding boundaries
HIT_MS = 100.0        # a true boundary counts as found if a predicted boundary is within 100 ms


def boundaries(lbl):
    return np.flatnonzero(np.diff(lbl.astype(np.int8)) != 0) + 1


def smooth_labels(pred, k=SMOOTH):
    """Majority vote over k samples (removes one-sample flicker before boundaries are counted)."""
    kern = np.ones(k) / k
    return (np.apply_along_axis(lambda r: np.convolve(r, kern, mode="same"), -1, pred.astype(np.float64)) > 0.5).astype(np.uint8)


def boundary_errors(pred, y):
    """For every true Normal/Fault boundary: distance (ms) to the nearest predicted boundary in the same window
    (NaN if the model predicts none). Returns (errors_ms array, number of true boundaries, number of predicted
    boundaries in windows that have no true fault = false alarms)."""
    ps = smooth_labels(pred)
    errs, n_false = [], 0
    for p, t in zip(ps, y):
        tb, pb = boundaries(t), boundaries(p)
        if len(tb) == 0:
            n_false += len(pb)
            continue
        for b in tb:
            errs.append(np.min(np.abs(pb - b)) * 1000.0 / FS if len(pb) else np.nan)
    return np.asarray(errs, float), n_false


def inband_ratio_db(xin, xt, band=MOTION_BAND_HZ):
    """Vibration-to-motion ratio inside the motion band, per window (dB, mean over the 6 channels).
    vibration = input - clean; motion = clean minus its mean. Hann-windowed periodogram, 0.94 Hz bins."""
    v = xin.astype(np.float64) - xt
    m = xt.astype(np.float64) - xt.mean(1, keepdims=True)
    v = v - v.mean(1, keepdims=True)
    f, pv = signal.periodogram(v, fs=FS, window="hann", axis=1)
    _, pm = signal.periodogram(m, fs=FS, window="hann", axis=1)
    sel = (f >= band[0]) & (f <= band[1])
    r = 10 * np.log10(pv[:, sel].sum(1) / np.maximum(pm[:, sel].sum(1), 1e-30))   # [N,6]
    return r.mean(1)


def band_power(x, band):
    """Power of x [N,T,C] inside band (Hann periodogram, mean removed), per window and channel [N,C]."""
    x = x.astype(np.float64); x = x - x.mean(1, keepdims=True)
    f, p = signal.periodogram(x, fs=FS, window="hann", axis=1)
    sel = (f >= band[0]) & (f <= band[1])
    return p[:, sel].sum(1)


def inband_error_to_motion_db(xhat, xt, band=MOTION_BAND_HZ):
    """How much error a method leaves INSIDE the motion band, relative to the motion there (dB, mean over channels).
    0 dB = the error is as large as the motion itself; -20 dB = error is 1/10 of the motion amplitude."""
    e = band_power(xhat.astype(np.float64) - xt, band)
    m = band_power(xt, band)
    return (10 * np.log10(np.maximum(e, 1e-30) / np.maximum(m, 1e-30))).mean(1)


VIB_BAND_HZ = (25.0, 480.0)


def order_groups(groups):
    return sorted(groups, key=lambda g: (CASE_ORDER.index(g.split(" ")[0]), g))
