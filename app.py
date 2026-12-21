from __future__ import annotations

import importlib
import io
import pickle
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from scipy.signal import welch

from src.demo_data import CHANNELS, DemoSignal, fake_denoise, make_demo_signal, quaternion_drift

WINDOW_SIZE = 1024
WINDOW_STRIDE = 512


def load_checkpoint(checkpoint_file: Any, noisy: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "Real checkpoint inference requires PyTorch. The synthetic demo works without it."
        ) from exc

    try:
        model_registry = importlib.import_module("src.models")
        build_model = model_registry.build_model
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "The project model registry is unavailable. Check that src/models is present "
            "and exposes build_model(name, **kwargs)."
        ) from exc

    try:
        numpy_core = getattr(np, "_core", None)
        if numpy_core is None:
            numpy_core = getattr(np, "core")
        allowed_globals = [
            numpy_core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
        ]
        float32_dtype = getattr(getattr(np, "dtypes", None), "Float32DType", None)
        if float32_dtype is not None:
            allowed_globals.append(float32_dtype)
        with torch.serialization.safe_globals(allowed_globals):
            checkpoint = torch.load(
                io.BytesIO(checkpoint_file.getvalue()),
                map_location="cpu",
                weights_only=True,
            )
    except (OSError, EOFError, ValueError, RuntimeError, TypeError, pickle.UnpicklingError) as exc:
        raise RuntimeError(f"Could not read the selected checkpoint: {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Expected a checkpoint dictionary containing model weights and normalization.")

    config = checkpoint.get("config")
    model_config = config.get("model", {}) if isinstance(config, dict) else {}
    model_name = checkpoint.get("model_name", checkpoint.get("model_class", model_config.get("name")))
    model_kwargs = checkpoint.get("model_kwargs", model_config.get("kwargs", {}))
    weights = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint.get("model")),
    )
    stats = checkpoint.get("norm_stats", checkpoint.get("normalization"))
    if stats is None and "norm_mean" in checkpoint and "norm_std" in checkpoint:
        stats = {"mean": checkpoint["norm_mean"], "std": checkpoint["norm_std"]}
    if not model_name or not isinstance(model_kwargs, dict) or weights is None or not isinstance(stats, dict):
        raise RuntimeError(
            "Checkpoint must contain a model name/config, model weights, and normalization "
            "mean/std (or the project's norm_mean/norm_std fields)."
        )
    if "mean" not in stats or "std" not in stats:
        raise RuntimeError("Checkpoint norm_stats must contain mean and std arrays.")

    try:
        mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, 1, 6)
        std = np.asarray(stats["std"], dtype=np.float32).reshape(1, 1, 6)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Checkpoint normalization mean/std must each contain six values.") from exc
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise RuntimeError("Checkpoint normalization statistics must be finite and std must be positive.")

    try:
        model = build_model(model_name, **model_kwargs)
        model.load_state_dict(weights)
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"Could not construct the model from this checkpoint: {exc}") from exc

    model.eval()
    if noisy.shape[0] < WINDOW_SIZE:
        raise RuntimeError(f"Signal must contain at least {WINDOW_SIZE} samples for model inference.")
    starts = list(range(0, noisy.shape[0] - WINDOW_SIZE + 1, WINDOW_STRIDE))
    final_start = noisy.shape[0] - WINDOW_SIZE
    if starts[-1] != final_start:
        starts.append(final_start)
    windows = np.stack([noisy[start : start + WINDOW_SIZE] for start in starts]).astype(np.float32)
    normalized = (windows - mean) / std
    batch = torch.from_numpy(normalized)
    with torch.inference_mode():
        outputs = model(batch)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
        raise RuntimeError("Model must return (cleaned_signal, fault_scores).")

    cleaned, fault_scores = outputs
    cleaned_array = cleaned.detach().cpu().numpy()
    expected_shape = (len(starts), WINDOW_SIZE, 6)
    if cleaned_array.shape != expected_shape:
        raise RuntimeError(
            f"Model returned signal shape {cleaned_array.shape}; expected {expected_shape}."
        )
    reconstructed_normalized = np.zeros_like(noisy, dtype=np.float32)
    coverage = np.zeros((noisy.shape[0], 1), dtype=np.float32)
    for start, prediction in zip(starts, cleaned_array):
        reconstructed_normalized[start : start + WINDOW_SIZE] += prediction
        coverage[start : start + WINDOW_SIZE] += 1
    reconstructed = reconstructed_normalized / coverage
    reconstructed = reconstructed * std[0] + mean[0]

    if fault_scores is None:
        fault_labels = None
    else:
        scores = fault_scores.detach().cpu().numpy()
        if scores.shape != (len(starts), WINDOW_SIZE, 2):
            raise RuntimeError(
                f"Model returned fault-score shape {scores.shape}; "
                f"expected ({len(starts)}, {WINDOW_SIZE}, 2)."
            )
        accumulated_scores = np.zeros((noisy.shape[0], 2), dtype=np.float32)
        for start, window_scores in zip(starts, scores):
            accumulated_scores[start : start + WINDOW_SIZE] += window_scores
        accumulated_scores /= coverage
        fault_labels = accumulated_scores.argmax(axis=-1).astype(np.uint8)
    return reconstructed.astype(np.float32), fault_labels


def make_plots(
    signal: DemoSignal,
    channel: int,
    reconstructed: np.ndarray,
    predicted_fault: np.ndarray | None,
    model_name: str,
) -> tuple[Figure, Figure, Figure, Figure]:
    time = signal.time
    observed = signal.corrupted[:, channel]
    restored = reconstructed[:, channel]
    clean = signal.clean[:, channel]
    channel_name = CHANNELS[channel]

    waveform, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(time, observed, color="#e76f51", alpha=0.68, linewidth=0.8, label="Corrupted")
    ax.plot(time, restored, color="#2878b5", linewidth=1.0, label="Reconstructed")
    ax.plot(time, clean, color="#333333", alpha=0.65, linewidth=0.8, linestyle="--", label="Clean reference")
    ax.set(title=f"{channel_name}: vibration removal", xlabel="Time (s)", ylabel="Signal")
    ax.legend(ncol=3, loc="upper right")
    ax.grid(alpha=0.2)
    waveform.tight_layout()

    frequencies, observed_psd = welch(observed, fs=signal.sample_rate, nperseg=min(2048, len(time)))
    _, clean_psd = welch(clean, fs=signal.sample_rate, nperseg=min(2048, len(time)))
    _, restored_psd = welch(restored, fs=signal.sample_rate, nperseg=min(2048, len(time)))
    spectrum, ax = plt.subplots(figsize=(10, 3.2))
    ax.semilogy(frequencies, observed_psd + 1e-14, color="#e76f51", alpha=0.8, label="Corrupted")
    ax.semilogy(frequencies, restored_psd + 1e-14, color="#2878b5", label="Reconstructed")
    ax.semilogy(frequencies, clean_psd + 1e-14, color="#333333", linestyle="--", label="Clean reference")
    ax.set_xlim(0, min(250, signal.sample_rate / 2))
    ax.set(title="Frequency content (Welch PSD)", xlabel="Frequency (Hz)", ylabel="Power spectral density")
    ax.legend()
    ax.grid(alpha=0.2)
    spectrum.tight_layout()

    if predicted_fault is None:
        predicted_fault = np.zeros_like(signal.fault_labels)
        prediction_label = "Fault head unavailable"
    else:
        prediction_label = f"{model_name} prediction"
    timeline, ax = plt.subplots(figsize=(10, 2.5))
    ax.step(time, signal.fault_labels, where="post", linewidth=1.3, label="Scenario fault labels")
    ax.step(time, predicted_fault, where="post", linewidth=1.0, alpha=0.8, label=prediction_label)
    ax.set(
        title="Normal / Fault timeline",
        xlabel="Time (s)",
        yticks=[0, 1],
        yticklabels=["Normal", "Fault"],
        ylim=(-0.2, 1.2),
    )
    ax.legend(loc="upper right")
    ax.grid(axis="x", alpha=0.2)
    timeline.tight_layout()

    drift = quaternion_drift(signal.clean[:, 3:6], reconstructed[:, 3:6], signal.sample_rate)
    drift_figure, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(time, drift, color="#7b2cbf", linewidth=1.2)
    ax.set(title="Gyro integration drift vs. clean reference", xlabel="Time (s)", ylabel="Angular error (degrees)")
    ax.grid(alpha=0.2)
    drift_figure.tight_layout()
    return waveform, spectrum, timeline, drift_figure


st.set_page_config(page_title="UAV IMU Vibration Removal", page_icon="🛩️", layout="wide")
st.title("UAV IMU Vibration Removal")
st.caption("Offline demo • 6-axis IMU • 960 Hz • CPU inference")

with st.sidebar:
    st.header("Demo controls")
    scenario = st.selectbox(
        "Vibration scenario",
        ("Time-varying RPM", "Spectral overlap", "Broadband vibration", "Real-source-style vibration"),
    )
    duration = st.slider("Signal duration (seconds)", min_value=2, max_value=20, value=8)
    seed = st.number_input("Random seed", min_value=0, max_value=999_999, value=42, step=1)
    channel_name = st.selectbox("Channel to plot", CHANNELS, index=3)
    checkpoint_upload = st.file_uploader("Optional model checkpoint (.pt)", type=("pt",))
    st.caption("Without a checkpoint, the app uses a clearly labeled low-pass baseline.")

scenario_keys = {
    "Time-varying RPM": "time_varying",
    "Spectral overlap": "overlap",
    "Broadband vibration": "broadband",
    "Real-source-style vibration": "real_source",
}
signal = make_demo_signal(scenario_keys[scenario], int(duration), int(seed))
channel = CHANNELS.index(channel_name)

if checkpoint_upload is None:
    reconstructed, predicted_fault = fake_denoise(signal)
    model_name = "Demo low-pass baseline"
    st.info("Demo mode: synthetic signals and a low-pass baseline are shown; this is not trained-model output.")
else:
    try:
        reconstructed, predicted_fault = load_checkpoint(checkpoint_upload, signal.corrupted)
        model_name = checkpoint_upload.name
        st.success(f"Loaded CPU checkpoint: {checkpoint_upload.name}")
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

st.markdown(
    f"**Scenario:** {scenario}  ·  **Sample rate:** {signal.sample_rate} Hz  ·  "
    f"**Samples:** {len(signal.time):,}  ·  **Inference:** {model_name}"
)

waveform, spectrum, timeline, drift_figure = make_plots(
    signal, channel, reconstructed, predicted_fault, model_name
)
left, right = st.columns(2)
with left:
    st.pyplot(waveform, width="stretch")
with right:
    st.pyplot(spectrum, width="stretch")
left, right = st.columns(2)
with left:
    st.pyplot(timeline, width="stretch")
with right:
    st.pyplot(drift_figure, width="stretch")

st.caption(
    "The generated scenarios are for an offline UI demonstration, not experimental results. "
    "The fault timeline compares injected scenario labels with the model's predicted classes."
)
