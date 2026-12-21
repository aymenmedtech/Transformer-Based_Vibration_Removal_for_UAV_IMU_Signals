from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation


CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")


@dataclass(frozen=True)
class DemoSignal:
    time: np.ndarray
    clean: np.ndarray
    corrupted: np.ndarray
    fault_labels: np.ndarray
    sample_rate: int


def make_demo_signal(scenario: str, duration: int, seed: int, sample_rate: int = 960) -> DemoSignal:
    if scenario not in {"time_varying", "overlap", "broadband", "real_source"}:
        raise ValueError(f"Unknown demo scenario: {scenario}")
    if duration < 2 or sample_rate <= 0:
        raise ValueError("Duration must be at least 2 seconds and sample rate must be positive.")

    rng = np.random.default_rng(seed)
    sample_count = duration * sample_rate
    time = np.arange(sample_count, dtype=np.float32) / sample_rate

    clean = np.zeros((sample_count, 6), dtype=np.float32)
    clean[:, 0] = 0.20 * np.sin(2 * np.pi * 0.65 * time)
    clean[:, 1] = 0.16 * np.sin(2 * np.pi * 0.42 * time + 0.5)
    clean[:, 2] = 9.81 + 0.12 * np.sin(2 * np.pi * 0.30 * time)
    for axis, (amplitude, frequency, phase) in enumerate(
        ((0.09, 0.75, 0.0), (0.07, 0.55, 0.6), (0.05, 0.35, 1.1)),
        start=3,
    ):
        clean[:, axis] = amplitude * np.sin(2 * np.pi * frequency * time + phase)

    fault_labels = np.zeros(sample_count, dtype=np.uint8)
    active_start = int(0.58 * sample_count)
    fault_labels[active_start:] = 1

    if scenario == "time_varying":
        frequency = 55 + 90 * time / max(time[-1], 1e-6)
        phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
        vibration = np.sin(phase) + 0.25 * np.sin(2 * phase)
        vibration[active_start:] *= 2.5
    elif scenario == "overlap":
        frequency = 8 + 4 * np.sin(2 * np.pi * 0.08 * time)
        phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
        vibration = np.sin(phase)
        vibration[active_start:] *= 2.0
    elif scenario == "broadband":
        white_noise = rng.normal(size=sample_count)
        bandpass = butter(4, (10, 200), btype="bandpass", fs=sample_rate, output="sos")
        vibration = sosfiltfilt(bandpass, white_noise)
        vibration /= max(float(np.std(vibration)), 1e-8)
        vibration[active_start:] *= 2.0
    else:
        frequency = 35 + 85 * time / max(time[-1], 1e-6)
        phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
        modulation = 0.65 + 0.35 * np.sin(2 * np.pi * 0.7 * time)
        vibration = modulation * (np.sin(phase) + 0.3 * np.sin(2.4 * phase))
        vibration[active_start:] += 1.5 * np.sin(2 * np.pi * 95 * time[active_start:])

    axis_gain = rng.uniform(0.55, 1.45, size=6) * rng.choice((-1.0, 1.0), size=6)
    scales = np.array((0.55, 0.55, 0.55, 0.075, 0.075, 0.075), dtype=np.float32)
    vibration_axes = vibration[:, None] * axis_gain[None, :] * scales[None, :]
    corrupted = clean + vibration_axes.astype(np.float32)
    return DemoSignal(time, clean, corrupted.astype(np.float32), fault_labels, sample_rate)


def fake_denoise(signal: DemoSignal) -> tuple[np.ndarray, np.ndarray]:
    lowpass = butter(6, 30, btype="lowpass", fs=signal.sample_rate, output="sos")
    reconstructed = sosfiltfilt(lowpass, signal.corrupted, axis=0).astype(np.float32)

    residual = np.mean(np.abs(signal.corrupted - reconstructed), axis=1)
    smoothing_width = max(1, signal.sample_rate // 20)
    smoothed = np.convolve(
        residual,
        np.ones(smoothing_width, dtype=np.float32) / smoothing_width,
        mode="same",
    )
    threshold = float(np.quantile(smoothed, 0.85))
    predicted_fault = (smoothed > threshold).astype(np.uint8)
    return reconstructed, predicted_fault


def quaternion_drift(clean_gyro: np.ndarray, estimated_gyro: np.ndarray, sample_rate: int) -> np.ndarray:
    clean_gyro = np.asarray(clean_gyro, dtype=np.float64)
    estimated_gyro = np.asarray(estimated_gyro, dtype=np.float64)
    if clean_gyro.shape != estimated_gyro.shape or clean_gyro.ndim != 2 or clean_gyro.shape[1] != 3:
        raise ValueError("Gyroscope inputs must have matching [samples, 3] shapes.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    errors = np.zeros(clean_gyro.shape[0], dtype=np.float32)
    clean_attitude = Rotation.identity()
    estimated_attitude = Rotation.identity()
    dt = 1.0 / sample_rate
    for index in range(1, clean_gyro.shape[0]):
        clean_attitude = clean_attitude * Rotation.from_rotvec(clean_gyro[index - 1] * dt)
        estimated_attitude = estimated_attitude * Rotation.from_rotvec(estimated_gyro[index - 1] * dt)
        errors[index] = np.degrees((clean_attitude.inv() * estimated_attitude).magnitude())
    return errors
