import unittest

import numpy as np

from src.demo_data import fake_denoise, make_demo_signal, quaternion_drift


class DemoDataTests(unittest.TestCase):
    def test_scenario_shape_and_repeatability(self):
        first = make_demo_signal("time_varying", duration=2, seed=7)
        second = make_demo_signal("time_varying", duration=2, seed=7)

        self.assertEqual(first.clean.shape, (1920, 6))
        self.assertEqual(first.corrupted.shape, (1920, 6))
        np.testing.assert_array_equal(first.corrupted, second.corrupted)
        self.assertEqual(set(np.unique(first.fault_labels)), {0, 1})

    def test_fake_inference_and_drift_output(self):
        signal = make_demo_signal("overlap", duration=2, seed=12)
        reconstructed, fault_labels = fake_denoise(signal)

        self.assertEqual(reconstructed.shape, signal.clean.shape)
        self.assertEqual(fault_labels.shape, signal.fault_labels.shape)
        self.assertTrue(np.all(np.isfinite(reconstructed)))
        drift = quaternion_drift(signal.clean[:, 3:6], signal.clean[:, 3:6], signal.sample_rate)
        self.assertEqual(drift.shape, (len(signal.time),))
        np.testing.assert_allclose(drift, 0.0, atol=1e-6)

    def test_all_scenarios_produce_finite_demo_outputs(self):
        for scenario in ("time_varying", "overlap", "broadband", "real_source"):
            with self.subTest(scenario=scenario):
                signal = make_demo_signal(scenario, duration=2, seed=3)
                reconstructed, fault_labels = fake_denoise(signal)
                self.assertTrue(np.all(np.isfinite(signal.corrupted)))
                self.assertTrue(np.all(np.isfinite(reconstructed)))
                self.assertEqual(fault_labels.shape, signal.fault_labels.shape)

    def test_invalid_scenario_is_rejected(self):
        with self.assertRaises(ValueError):
            make_demo_signal("unknown", duration=2, seed=1)


if __name__ == "__main__":
    unittest.main()
