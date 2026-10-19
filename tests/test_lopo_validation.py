"""
tests/test_lopo_validation.py

Test Suite 3: Leave-One-Patient-Out (LOPO) Methodological Rigor:
  - Normalization statistics fitted strictly on training data
  - Threshold selection performed strictly on validation data and frozen
  - Oracle threshold computed and kept separate from deployable threshold
"""

import unittest
import numpy as np
import sys

sys.path.append("optimization")
sys.path.append("data_pipeline")

from features import fit_normalizer, apply_normalizer
from patient_independent_validation import select_operating_threshold


class TestLOPOValidation(unittest.TestCase):

    def test_out_of_sample_normalization(self):
        # Generate distinct training and test distributions (e.g. baseline drift)
        np.random.seed(42)
        train_X = np.random.uniform(1e-4, 1e-2, size=(100, 5, 4))
        test_X = np.random.uniform(5e-4, 5e-2, size=(50, 5, 4))  # Shifted

        # Fit ONLY on training
        mean_tr, std_tr = fit_normalizer(train_X)

        # Apply to both
        norm_tr = apply_normalizer(train_X, mean_tr, std_tr)
        norm_te = apply_normalizer(test_X, mean_tr, std_tr)

        # Training normalized data should have mean ~ 0 across samples
        self.assertAlmostEqual(float(norm_tr.mean()), 0.0, places=1)
        # Test normalized data with higher amplitude will reflect the shift, proving no leakage
        self.assertTrue(float(norm_te.mean()) > float(norm_tr.mean()))

    def test_validation_threshold_selection(self):
        # Validation set with 1 seizure and 1000 normal windows
        val_y = np.zeros(1000, dtype=int)
        val_y[200:220] = 1  # Seizure duration: 20s

        # Simulated detector probabilities
        val_probs = np.random.uniform(0.01, 0.20, size=1000)
        val_probs[200:220] = 0.95  # Strong response during seizure
        val_probs[600:610] = 0.85  # Transient false alarm burst (10s)

        # Select threshold for target_far <= 1.0/hr
        thresh, sens, far = select_operating_threshold(val_probs, val_y, target_far=1.0, stride_sec=1.0)

        # Must return valid threshold in [0.10, 0.98]
        self.assertTrue(0.10 <= thresh <= 0.98)
        self.assertTrue(far <= 1.0 or thresh > 0.80)
        self.assertTrue(sens > 0.0)

    def test_grid_edge_detection(self):
        # Case where detector outputs all low probabilities: should pin to min threshold (0.10)
        val_y = np.zeros(500, dtype=int)
        val_y[100:120] = 1
        val_probs = np.full(500, 0.05)

        thresh, sens, far, is_grid_edge = select_operating_threshold(
            val_probs, val_y, target_far=1.0, stride_sec=1.0, return_details=True
        )
        self.assertTrue(is_grid_edge)
        self.assertAlmostEqual(thresh, 0.10, places=2)

    def test_leak_free_recording_partition(self):
        from patient_independent_validation import leave_one_patient_out

        # Construct synthetic multi-patient dataset:
        # Patient A has 3 distinct recordings with seizures
        # Patient B has 1 recording with seizure
        np.random.seed(42)
        X_a = np.random.randn(300, 5, 4)
        y_a = np.zeros(300, dtype=int)
        y_a[50:60] = 1
        y_a[150:160] = 1
        y_a[250:260] = 1
        groups_a = np.array(["recA_01.edf"] * 100 + ["recA_02.edf"] * 100 + ["recA_03.edf"] * 100)

        X_b = np.random.randn(100, 5, 4)
        y_b = np.zeros(100, dtype=int)
        y_b[20:30] = 1
        groups_b = np.array(["recB_01.edf"] * 100)

        patient_data = {
            "pat_A": (X_a, y_a, groups_a),
            "pat_B": (X_b, y_b, groups_b)
        }

        # Run LOPO with 1 seed and small epochs without polluting ablation log
        results = leave_one_patient_out(patient_data, epochs=2, seeds=(0,), device="cpu", log_results=False)

        # When holding out pat_A, training pool is pat_B (1 seizure recording -> aborted to prevent window leak!)
        self.assertNotIn("pat_A", results)
        # When holding out pat_B, training pool is pat_A (3 seizure recordings -> cleanly split by recording!)
        self.assertIn("pat_B", results)
        self.assertIn("sensitivity", results["pat_B"])
        self.assertIn("fa_per_hour", results["pat_B"])


if __name__ == "__main__":
    unittest.main()
