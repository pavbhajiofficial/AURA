"""
tests/test_dilated_model_and_72d_features.py

Unit tests for:
  1. 14k-Parameter Dilated Temporal CNN-GRU Architecture (TemporalCNNGRU)
  2. Batch Forward vs Streaming step() Inference Numerical Parity
  3. 72-Dimensional Bilateral Seizure Evolution Feature Extractor
  4. Logit Adjustment Inference-Time Prevalence Correction
  5. Soft Label Transition Ramping and Boundary Margin Masking
"""

import unittest
import numpy as np
import torch

from classifier.temporal_model import (
    TemporalCNNGRU,
    apply_logit_adjustment,
    apply_soft_labels_and_masking
)
from data_pipeline.bilateral_evolution_features import (
    extract_bilateral_72d_window,
    extract_recording_features,
    extract_regularized_coherence
)


class TestDilatedTemporalModel(unittest.TestCase):

    def test_parameter_count_matches_specification(self):
        """Verifies 3-layer causal dilated conv (k=3, d=1/2/4, c=24) + GRU-32 = 14,379 weights (~14k)."""
        model = TemporalCNNGRU(
            in_features=72,
            conv_channels=24,
            hidden_size=32,
            num_classes=3,
            kernel_size=3,
            dilations=(1, 2, 4)
        )
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 14379, f"Expected exactly 14,379 weights, got {n_params}")

    def test_batch_vs_streaming_step_parity(self):
        """Verifies exact numerical parity between batch sequence forward and streaming step() edge mode."""
        torch.manual_seed(42)
        model = TemporalCNNGRU(
            in_features=72,
            conv_channels=24,
            hidden_size=32,
            num_classes=3,
            kernel_size=3,
            dilations=(1, 2, 4)
        )
        model.eval()

        T = 24
        x_seq = torch.randn(1, T, 72)

        # Batch forward pass
        with torch.no_grad():
            batch_logits, _ = model(x_seq, return_sequence=True)

        # Streaming edge step pass
        conv_buf = []
        h = None
        step_logits = []
        with torch.no_grad():
            for t in range(T):
                xt = x_seq[:, t, :]
                l_t, h, conv_buf = model.step(xt, conv_buf, h)
                step_logits.append(l_t)

        step_logits = torch.stack(step_logits, dim=1)
        max_diff = (batch_logits - step_logits).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Discrepancy between batch and streaming step: {max_diff}")


class TestBilateral72DFeatures(unittest.TestCase):

    def test_feature_vector_dimension_and_finiteness(self):
        """Verifies 72-D feature vector extraction from 2-channel 4.0s window."""
        np.random.seed(42)
        win = np.random.randn(2, 1024)
        feats, dom0, dom1 = extract_bilateral_72d_window(win, fs=256.0)

        self.assertEqual(len(feats), 72)
        self.assertTrue(np.all(np.isfinite(feats)), "All 72 features must be finite")
        self.assertGreaterEqual(dom0, 0.5)
        self.assertLessEqual(dom0, 40.0)

    def test_regularized_coherence_bounds(self):
        """Verifies Ledoit-Wolf shrinkage keeps coherence bounded and well-conditioned."""
        ch0 = np.random.randn(1024)
        ch1 = ch0 + 0.1 * np.random.randn(1024)  # Highly correlated
        coh = extract_regularized_coherence(ch0, ch1, fs=256.0, shrinkage=0.15)
        self.assertGreaterEqual(coh, 0.0)
        self.assertLessEqual(coh, 1.0)

    def test_recording_stream_extraction(self):
        """Verifies feature extraction over a continuous 10-second multi-channel stream."""
        raw = np.random.randn(2, 2560)  # 10s @ 256 Hz = 7 windows of 4.0s with 1.0s stride
        feats, w_times = extract_recording_features(raw, fs=256.0, window_sec=4.0, stride_sec=1.0)
        self.assertEqual(feats.shape, (7, 72))
        self.assertEqual(len(w_times), 7)
        self.assertAlmostEqual(w_times[0], 0.0)
        self.assertAlmostEqual(w_times[1], 1.0)


class TestTrainingRecipe(unittest.TestCase):

    def test_logit_adjustment_shifts_seizure_prior(self):
        """Verifies logit adjustment lowers uncalibrated seizure prediction on 0.4% stream."""
        logits = np.array([[2.0, 0.0, 2.0]], dtype=np.float32)  # Equal background and seizure logits
        adj_logits = apply_logit_adjustment(logits, pi_stream=0.004, pi_train=0.50, seizure_class_idx=2)
        # delta = log(0.004 / 0.996) - log(0.5 / 0.5) = -5.517
        self.assertLess(adj_logits[0, 2], adj_logits[0, 0], "Adjusted seizure logit must reflect low stream prior")

    def test_soft_labels_and_boundary_masking(self):
        """Verifies 15-second soft target ramp and +-30s boundary margin masking."""
        labels = np.zeros(100, dtype=int)
        timestamps = np.arange(100) * 1.0
        intervals = [(40.0, 70.0)]  # Seizure from 40s to 70s

        soft_targets, valid_mask = apply_soft_labels_and_masking(
            labels, timestamps, intervals, ramp_sec=15.0, margin_sec=30.0
        )

        # t=20s is inside [40-30, 40] pre-onset margin -> must be masked (valid=False)
        self.assertFalse(valid_mask[20])
        # t=80s is inside [70, 70+30] post-offset margin -> must be masked (valid=False)
        self.assertFalse(valid_mask[80])

        # Inside seizure: t=45s (5s in) -> soft ramp p_sz ~ 5/15 = 0.333
        self.assertTrue(valid_mask[45])
        self.assertAlmostEqual(soft_targets[45, 2], 5.0 / 15.0, delta=0.05)
        # t=60s (20s in, >15s) -> soft ramp p_sz = 1.0
        self.assertTrue(valid_mask[60])
        self.assertAlmostEqual(soft_targets[60, 2], 1.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
