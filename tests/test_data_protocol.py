import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from scripts.quick_eval import (
    attitude_drift,
    boundary_metrics,
    choose_continuous_test_start,
    predict_continuous,
)
from src.data import load_dataset_protocol
from src.inject import load_config
from src.splits import validate_splits
from src.vibration import generate, validate_generator_frequency_holdout


ROOT = Path(__file__).resolve().parents[1]


class DataProtocolTests(unittest.TestCase):
    def test_injection_uses_shared_contract_file(self):
        contract = yaml.safe_load((ROOT / "configs" / "contract.yaml").read_text())
        config = load_config(ROOT)

        self.assertEqual(config["fs_hz"], contract["fs_hz"])
        self.assertEqual(
            config["gen_freq_jitter_fraction"],
            contract["gen_freq_jitter_fraction"],
        )
        self.assertIn("bmi270", config)
        self.assertNotIn("standin_library", config)

    def test_generator_protocol_is_non_overlapping_and_enforced(self):
        contract = yaml.safe_load((ROOT / "configs" / "contract.yaml").read_text())
        validate_generator_frequency_holdout(contract)

        for nominal in contract["gen_freq_train_hz"] + contract["gen_freq_test_hz"]:
            generated = generate(
                nominal,
                4096,
                np.random.default_rng(nominal),
                p_fault=0,
                frequency_jitter_fraction=contract["gen_freq_jitter_fraction"],
            )
            self.assertGreaterEqual(
                generated["meta"]["f0_min"],
                nominal * (1 - contract["gen_freq_jitter_fraction"]) - 1e-5,
            )
            self.assertLessEqual(
                generated["meta"]["f0_max"],
                nominal * (1 + contract["gen_freq_jitter_fraction"]) + 1e-5,
            )

        overlapping = dict(contract, gen_freq_test_hz=[80])
        with self.assertRaisesRegex(ValueError, "bands overlap"):
            validate_generator_frequency_holdout(overlapping)

    def test_split_validation_rejects_duplicate_or_missing_blocks(self):
        splits = {
            "seed": 42,
            "fs_hz": 960,
            "block_samples": 60,
            "gap_samples": 4,
            "n_blocks": 4,
            "total_samples": 240,
            "train": [0, 1],
            "val": [2],
            "test": [3],
        }
        validate_splits(
            splits,
            seed=42,
            fs_hz=960,
            block_samples=60,
            gap_samples=4,
            total_samples=240,
        )

        invalid = dict(splits, test=[2])
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_splits(
                invalid,
                seed=42,
                fs_hz=960,
                block_samples=60,
                gap_samples=4,
                total_samples=240,
            )

    def test_dataset_protocol_requires_completed_build_marker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            proc = Path(temp_dir)
            with self.assertRaises(FileNotFoundError):
                load_dataset_protocol(proc)

            marker = {"version": 2, "generator_frequency_jitter_fraction": 0.05}
            (proc / "dataset_manifest.json").write_text(json.dumps(marker))
            self.assertEqual(load_dataset_protocol(proc), marker)

    def test_boundary_metrics_match_transition_within_tolerance(self):
        prediction = np.zeros((1, 20), dtype=np.uint8)
        truth = np.zeros_like(prediction)
        prediction[:, 8:] = 1
        truth[:, 5:] = 1

        measured = boundary_metrics(
            prediction,
            truth,
            tolerance_samples=10,
            sample_rate=100,
        )

        self.assertEqual(measured["boundary_mae_samples"], 3.0)
        self.assertEqual(measured["boundary_mae_seconds"], 0.03)
        self.assertEqual(measured["boundary_f1_100ms"], 1.0)

    def test_boundary_metrics_are_undefined_when_neither_has_transitions(self):
        labels = np.zeros((2, 20), dtype=np.uint8)

        measured = boundary_metrics(labels, labels)

        self.assertTrue(np.isnan(measured["boundary_mae_samples"]))
        self.assertTrue(np.isnan(measured["boundary_f1_100ms"]))

    def test_attitude_drift_is_zero_for_ground_truth_gyro(self):
        sample_rate = 10
        gyro = np.tile(np.array([0.0, 0.0, 0.1]), (11, 1))
        rotations = Rotation.from_rotvec(
            np.arange(len(gyro))[:, None] * gyro[0] / sample_rate
        )

        errors = attitude_drift(gyro, rotations.as_quat(), sample_rate, horizons=(1,))

        self.assertAlmostEqual(errors[1], 0.0, places=5)

    def test_continuous_inference_overlap_add_preserves_identity_model(self):
        import torch

        class IdentityModel(torch.nn.Module):
            def forward(self, x):
                return x, None

        signal = np.random.default_rng(4).normal(size=(2049, 6)).astype(np.float32)
        reconstructed = predict_continuous(
            IdentityModel(),
            signal,
            np.zeros(6, dtype=np.float32),
            np.ones(6, dtype=np.float32),
            bs=2,
        )

        np.testing.assert_allclose(reconstructed, signal, atol=1e-6)

    def test_continuous_segment_uses_contiguous_test_blocks(self):
        protocol = {
            "block_samples": 60,
            "gap_samples": 4,
            "test_blocks": [1, 2, 8],
        }

        start = choose_continuous_test_start(protocol, duration_samples=80)

        self.assertEqual(start, 64)


if __name__ == "__main__":
    unittest.main()
