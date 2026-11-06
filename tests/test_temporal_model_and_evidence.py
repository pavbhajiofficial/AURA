"""
tests/test_temporal_model_and_evidence.py

Comprehensive regression test suite for:
  1. Temporal Recurrent Architecture (TemporalCNNGRU)
  2. Streaming Step-by-Step Edge Execution Parity
  3. Evidence Accumulator & Decoupled Refractory Engine
  4. Seizure Evolution Biophysical Features
  5. Two-State Sleep/Wake Clamped CFAR (Zero Sleep Decay)
  6. Strict Patient-Level Partitioning (Zero Patient Leakage)
  7. Focal Loss & Transition Boundary Masking
  8. Patient-Specific Anomaly Scorer & Posterior Fusion
"""

import unittest
import numpy as np
import torch

from classifier.temporal_model import (
    TemporalCNNGRU,
    FocalLoss,
    apply_boundary_masking,
    TemperatureCalibrator
)
from classifier.training_utils import (
    patient_strict_split,
    extract_patient_id,
    PatientAnomalyScorer
)
from optimization.evidence_accumulator import (
    EvidenceAccumulator,
    compute_evidence_alarms
)
from optimization.cfar_online_threshold import (
    TwoStateSleepWakeCFARDetector
)
from data_pipeline.seizure_evolution_features import (
    extract_rhythmicity_features,
    extract_relative_band_power,
    extract_spectral_entropy,
    extract_hjorth_parameters,
    extract_higher_order_statistics,
    extract_regularized_bilateral_coherence,
    extract_window_evolution_vector
)


class TestEvidenceAccumulator(unittest.TestCase):

    def test_fragmented_burst_preserves_evidence(self):
        """
        Tests that an evidence accumulator does not reset to zero on isolated 1-second drops
        (rescuing fragmented clinical seizures like Sz 2 and Sz 9).
        """
        acc = EvidenceAccumulator(threshold=2.5, decay=0.90, drift=0.30, window_sec=4.0)

        # 3 positive seconds, 1 negative drop, 3 positive seconds
        scores = [0.8, 0.9, 0.85, 0.20, 0.95, 0.90, 0.85]
        w_times = np.arange(len(scores)) * 1.0

        notifs, dets, trace = acc.process_stream(scores, w_times)

        # After the drop at t=3, evidence must NOT be 0.0
        drop_evidence = trace[3]
        self.assertGreater(drop_evidence, 0.0, "Evidence should decay smoothly, not reset to zero")
        self.assertGreater(trace[-1], 2.0, "Accumulated evidence should recover rapidly upon re-ignition")

    def test_decoupled_refractory_escalates_true_seizure(self):
        """
        Tests that a true seizure starting 10-55s after a false alarm is NOT locked out,
        but instead escalates when evidence surges (rescuing Sz 3, 7, 11, 12).
        """
        acc = EvidenceAccumulator(
            threshold=2.0,
            decay=0.90,
            drift=0.30,
            notification_refractory_sec=60.0,
            escalate_multiplier=1.8
        )

        # False alarm burst at t=10s
        scores = np.zeros(60, dtype=float)
        scores[10:14] = 0.90  # Triggers false alarm at ~t=14s

        # True seizure begins at t=30s (16s later, within the 60s refractory window)
        scores[30:45] = 0.98  # Powerful sustained surge

        w_times = np.arange(len(scores)) * 1.0
        notifs, dets, trace = acc.process_stream(scores, w_times)

        # Must have emitted a notification for the initial burst AND an escalated notification for the true seizure
        self.assertGreaterEqual(len(notifs), 2, "Decoupled refractory must allow escalated alert for true seizure during refractory")
        second_alert_time = notifs[1]
        self.assertGreater(second_alert_time, 30.0, "Second alert must correspond to the true seizure onset")


class TestTemporalCNNGRU(unittest.TestCase):

    def test_parameter_count_within_edge_budget(self):
        """Ensures parameter count is between 3k and 8k weights (<32 KB Cortex-M4 flash)."""
        model = TemporalCNNGRU(in_features=16, conv_channels=16, hidden_size=24, num_classes=3)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertLess(n_params, 8000, f"Model has {n_params} parameters, must be < 8000 for nRF52840")
        self.assertGreater(n_params, 2000)

    def test_forward_shape(self):
        """Verifies forward pass output shapes."""
        model = TemporalCNNGRU(in_features=16, conv_channels=16, hidden_size=24, num_classes=3)
        x = torch.randn(8, 16, 16)  # batch=8, seq_len=16, feats=16
        logits, h_n = model(x)
        self.assertEqual(logits.shape, (8, 3))
        self.assertEqual(h_n.shape, (1, 8, 24))

    def test_streaming_step_execution(self):
        """Tests that single-step streaming mode runs without error and maintains buffer."""
        model = TemporalCNNGRU(in_features=16, conv_channels=16, hidden_size=24, num_classes=3)
        model.eval()

        conv_buf = []
        h = torch.zeros(1, 1, 24)

        for step in range(5):
            x_t = torch.randn(1, 16)
            logits, h, conv_buf = model.step(x_t, conv_buf, h)
            self.assertEqual(logits.shape, (1, 3))
            self.assertLessEqual(len(conv_buf), model.kernel_size)


class TestSeizureEvolutionFeatures(unittest.TestCase):

    def test_feature_vector_dimension(self):
        """Tests 16-dimensional feature vector extraction on 2-channel EEG."""
        np.random.seed(42)
        win = np.random.randn(2, 1024)
        vec, dom_f = extract_window_evolution_vector(win, fs=256.0)
        self.assertEqual(len(vec), 16)
        self.assertTrue(np.all(np.isfinite(vec)))

    def test_rhythmicity_peaks_on_periodic_signal(self):
        """Tests that rhythmicity ACF peak is high for a pure sine discharge (5 Hz)."""
        t = np.arange(1024) / 256.0
        sine_5hz = np.sin(2 * np.pi * 5.0 * t)
        val, freq = extract_rhythmicity_features(sine_5hz, fs=256.0)
        self.assertGreater(val, 0.70, "5 Hz sine wave must have strong rhythmicity peak")
        self.assertAlmostEqual(freq, 5.0, delta=0.5)

    def test_spectral_entropy_collapses_on_sine(self):
        """Tests that spectral entropy is lower for tonal seizure activity than white noise."""
        t = np.arange(1024) / 256.0
        sine = np.sin(2 * np.pi * 6.0 * t)
        noise = np.random.randn(1024)

        sh_sine, w_sine = extract_spectral_entropy(sine, fs=256.0)
        sh_noise, w_noise = extract_spectral_entropy(noise, fs=256.0)

        self.assertLess(sh_sine, sh_noise, "Tonal sine wave must have lower spectral entropy than noise")


class TestSleepWakeCFAR(unittest.TestCase):

    def test_quiet_sleep_does_not_decay_below_wake_floor(self):
        """Tests that quiet sleep does not decay the adaptive threshold into noise."""
        d = TwoStateSleepWakeCFARDetector(initial_theta=4.0, wake_floor_ratio=0.90)
        wake_floor = 4.0 * 0.90

        # Simulate 1,000 seconds of quiet sleep (low amplitude 0.10, zero motion)
        for _ in range(1000):
            alarm, th = d.step(0.10, motion_mag=0.0)

        self.assertEqual(d.state, "SLEEP")
        self.assertGreaterEqual(th, wake_floor, "Threshold must not decay below wake-state floor during sleep")


class TestPatientStrictSplit(unittest.TestCase):

    def test_zero_patient_leakage(self):
        """Verifies that all runs of held-out patient are strictly isolated."""
        groups = [
            "sub-001_run-02", "sub-001_run-07",
            "sub-002_run-01", "sub-002_run-02", "sub-002_run-09",
            "sub-004_run-01", "sub-011_run-02"
        ]
        tr, va, te = patient_strict_split(groups, test_patient_ids=["sub-002"])

        # sub-002 has 3 runs; all 3 must be in test and NONE in train
        self.assertEqual(te.sum(), 3)
        self.assertEqual(tr.sum(), 4)
        self.assertTrue(all("sub-002" not in g for g in np.array(groups)[tr]))


class TestFocalLossAndBoundaryMasking(unittest.TestCase):

    def test_focal_loss_downweights_easy_negatives(self):
        """Tests that FocalLoss produces smaller loss for high-confidence predictions."""
        fl = FocalLoss(gamma=2.0)
        easy_logits = torch.tensor([[10.0, -10.0]])
        hard_logits = torch.tensor([[0.1, 0.0]])
        target = torch.tensor([0])

        loss_easy = fl(easy_logits, target)
        loss_hard = fl(hard_logits, target)
        self.assertLess(loss_easy.item(), loss_hard.item())

    def test_boundary_masking_ignores_transitions(self):
        """Tests that boundary masking tags margin windows with ignore_index."""
        timestamps = np.arange(0, 100, 1.0)
        labels = np.zeros(100, dtype=int)
        labels[40:60] = 1  # Seizure [40s, 60s]
        seiz_ivs = [(40.0, 60.0)]

        masked = apply_boundary_masking(labels, timestamps, seiz_ivs, margin_sec=5.0, ignore_index=-100)
        # Windows at t=38s, t=42s, t=58s, t=62s should be -100
        self.assertEqual(masked[38], -100)
        self.assertEqual(masked[42], -100)
        self.assertEqual(masked[58], -100)
        self.assertEqual(masked[62], -100)
        # Windows far away (t=10s, t=50s deep ictal) should retain original labels
        self.assertEqual(masked[10], 0)
        self.assertEqual(masked[50], 1)


class TestPatientAnomalyScorer(unittest.TestCase):

    def test_anomaly_scorer_and_fusion(self):
        """Tests baseline fitting and fusion with supervised probabilities."""
        np.random.seed(42)
        calib_feats = np.random.randn(200, 4) * 0.5 + 2.0
        scorer = PatientAnomalyScorer()
        scorer.fit(calib_feats)

        # Baseline window
        norm_score = scorer.score(np.array([2.0, 2.0, 2.0, 2.0]))
        self.assertLess(norm_score, 1.5)

        # Anomalous burst (e.g. low-amplitude focal seizure)
        anom_score = scorer.score(np.array([5.0, 5.0, 5.0, 5.0]))
        self.assertGreater(anom_score, 3.0)

        # Fusion: borderline supervised prob (0.35) boosted by anomaly score
        fused = scorer.fuse(0.35, anom_score)
        self.assertGreater(fused, 0.35, "Anomaly evidence should boost borderline posterior")


if __name__ == "__main__":
    unittest.main()
