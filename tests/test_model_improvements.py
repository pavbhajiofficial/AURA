"""
tests/test_model_improvements.py

Comprehensive regression test suite for all model, calibration, architectural,
and evaluation improvements:
  1. Z-space physics-faithful data augmentation
  2. Per-head calibration and logit adjustment
  3. Conformal / risk-controlling early-exit thresholds
  4. Two-timescale fast/slow coupled architecture
  5. Bilateral channel asymmetry and coherence features
  6. Closed-loop normalizer-in-the-loop feature generation
  7. Compressed FastGRNN (low-rank factorization & LUT fixed-point simulation)
  8. Caregiver personalization adapter
  9. Equal-cycle benchmark architectures
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.abspath("classifier"))
sys.path.insert(0, os.path.abspath("optimization"))
sys.path.insert(0, os.path.abspath("data_pipeline"))

import numpy as np
import torch

from data_pipeline.features import apply_zspace_augmentation, dwt_features_sequential
from optimization.calibration import apply_logit_adjustment, PerHeadCalibrator, expected_calibration_error
from optimization.conformal_exit import (
    calibrate_conformal_thresholds,
    calibrate_cycle_optimal_conformal_thresholds,
    sweep_step_exit_thresholds
)
from classifier.two_timescale_model import TwoTimescaleFastGRNN, TemporalAggregator
from data_pipeline.channel_features import (
    compute_asymmetry_index,
    compute_band_coherence,
    dwt_features_bilateral
)
from optimization.closed_loop_normalizer import generate_model_gated_features
from classifier.compressed_fastgrnn import (
    CompressedFastGRNNClassifier,
    factorize_dense_model_to_low_rank,
    FixedPointLUTSimulator,
    profile_cell_complexity
)
from optimization.personalization import PersonalizedThresholdAdapter
from optimization.benchmark_alternatives import (
    Tiny1DCNN,
    StandardGRUClassifier,
    FastRNNClassifier,
    DecisionTreeCascade,
    EGlassHierarchicalCascade
)
from data_pipeline.preprocessing import (
    CausalFilterChain,
    SignalQualityGate,
    EMGArtifactGate,
    ensure_microvolts
)
from classifier.fastgrnn_model import FastGRNNClassifier


class TestZSpaceAugmentation(unittest.TestCase):
    def test_gain_shift_physics(self):
        # Normal z-features with mu=0, sigma=1
        X = np.zeros((1, 5, 4), dtype=np.float32)
        std_norm = np.ones((5, 4), dtype=np.float32)

        # Gain shift only (disable drift, emg, dropout)
        g_val = 2.0
        X_aug = apply_zspace_augmentation(
            X, std_norm, gain_range=(g_val, g_val),
            drift_std=0.0, emg_prob=0.0, drop_prob=0.0
        )
        # Expected shift in z-space:
        # LL: log10(2) / 1.0 ~= 0.30103
        # Energy: 2 * log10(2) / 1.0 ~= 0.60206
        # Mobility: 0.0 (invariant)
        # ZCR: 0.0 (invariant)
        expected_ll = np.log10(g_val)
        expected_energy = 2.0 * np.log10(g_val)

        np.testing.assert_allclose(X_aug[0, :, 0], expected_ll, atol=1e-4)
        np.testing.assert_allclose(X_aug[0, :, 1], expected_energy, atol=1e-4)
        np.testing.assert_allclose(X_aug[0, :, 2], 0.0, atol=1e-4)
        np.testing.assert_allclose(X_aug[0, :, 3], 0.0, atol=1e-4)


class TestCalibrationAndLogitAdjustment(unittest.TestCase):
    def test_logit_adjustment(self):
        logits = torch.tensor([[2.0, 2.0]], dtype=torch.float32)
        class_weights = [1.0, 10.0]  # Seizure class weighted 10x during training
        # Effective prior was shifted; logit adjustment should subtract log(class_weights)
        adj_logits = apply_logit_adjustment(logits, class_weights=class_weights)
        # Class 1 logit should decrease relative to class 0
        diff = (adj_logits[0, 1] - adj_logits[0, 0]).item()
        expected_diff = -np.log(10.0 / 1.0)
        self.assertAlmostEqual(diff, expected_diff, places=4)

    def test_per_head_calibrator(self):
        model = FastGRNNClassifier(input_size=4, hidden_size=16)
        calibrator = PerHeadCalibrator(num_heads=5)
        X_val = np.random.randn(50, 5, 4).astype(np.float32)
        y_val = np.random.choice([0, 1], size=50, p=[0.8, 0.2])

        temps = calibrator.fit(model, X_val, y_val)
        self.assertEqual(len(temps), 5)
        for t in temps:
            self.assertGreater(t, 0.05)
            self.assertLess(t, 20.0)

        eval_res = calibrator.evaluate_calibration(model, X_val, y_val)
        self.assertEqual(len(eval_res), 5)
        self.assertIn("ece_uncalibrated", eval_res[0])
        self.assertIn("ece_calibrated", eval_res[0])


class TestConformalEarlyExit(unittest.TestCase):
    def test_conformal_miss_rate_bound(self):
        N = 200
        y = np.zeros(N, dtype=int)
        y[:40] = 1  # 40 seizures

        # Create synthetic normal probabilities for 5 heads
        # For seizures, normal prob is mostly low (~0.1), occasionally high (~0.6)
        probs_by_head = []
        for _ in range(5):
            p_norm = np.zeros(N, dtype=np.float32)
            p_norm[y == 0] = np.random.uniform(0.70, 0.98, size=np.sum(y == 0))
            p_norm[y == 1] = np.random.uniform(0.05, 0.45, size=np.sum(y == 1))
            probs_by_head.append(p_norm)

        res = calibrate_conformal_thresholds(probs_by_head, y, alpha=0.05)
        thresholds = res['thresholds']
        self.assertEqual(len(thresholds), 4)
        # Empirical miss rate on seizures should be low
        self.assertLessEqual(res['empirical_miss_rate'], 0.10)
        self.assertGreater(res['normal_exit_rate'], 0.50)

    def test_threshold_sweep(self):
        y = np.array([0, 0, 1, 1])
        probs = [np.array([0.9, 0.8, 0.2, 0.1])] * 5
        curves = sweep_step_exit_thresholds(probs, y, grid_points=10)
        self.assertEqual(len(curves), 4)
        self.assertEqual(len(curves[0]['thresholds']), 10)

    def test_cycle_optimal_conformal_allocation(self):
        N = 100
        y = np.zeros(N, dtype=int)
        y[:20] = 1  # 20 seizures
        events = [np.arange(0, 10), np.arange(10, 20)]  # 2 seizure events
        probs_by_head = []
        for _ in range(5):
            p = np.zeros(N, dtype=np.float32)
            p[y == 0] = np.random.uniform(0.75, 0.98, size=np.sum(y == 0))
            p[y == 1] = np.random.uniform(0.05, 0.40, size=np.sum(y == 1))
            probs_by_head.append(p)

        res_opt = calibrate_cycle_optimal_conformal_thresholds(
            probs_by_head, y, alpha=0.05, events=events, event_level_risk=True
        )
        self.assertEqual(len(res_opt['thresholds']), 4)
        self.assertLessEqual(res_opt['empirical_event_miss_rate'], 0.05)
        # With progressive DWT cycle accounting and min_exit_step=2 (max theoretical saving ~19.5%),
        # cycle optimal allocation achieves ~18.9% savings:
        self.assertGreater(res_opt['cycle_savings_pct'], 15.0)
        self.assertEqual(res_opt['allocation_mode'], 'cycle_optimal')


class TestTwoTimescaleModel(unittest.TestCase):
    def test_two_timescale_forward_and_streaming(self):
        model = TwoTimescaleFastGRNN(input_size=4, hidden_size=16, slow_dim=8, window_history=4)
        # Test batch sequence forward
        batch_seq = torch.randn(2, 4, 5, 4)  # batch=2, K=4 windows, 5 DWT levels, 4 features
        f_logits, s_logits, j_logits = model.forward_sequence(batch_seq)
        self.assertEqual(f_logits.shape, (2, 4, 2))
        self.assertEqual(s_logits.shape, (2, 2))
        self.assertEqual(j_logits.shape, (2, 2))

        # Test streaming step
        single_win = np.random.randn(5, 4).astype(np.float32)
        pred, exit_step, cost, new_slow_state, p_seiz = model.step_streaming(single_win, prev_slow_state=None)
        self.assertIn(pred, [0, 1])
        self.assertIn(exit_step, range(5))
        self.assertGreaterEqual(cost, 0.0)
        self.assertEqual(len(new_slow_state), 8)

        # Feed updated state to next window
        pred2, exit_step2, cost2, new_slow_state2, p_seiz2 = model.step_streaming(
            single_win, prev_slow_state=new_slow_state
        )
        self.assertEqual(len(new_slow_state2), 8)


class TestBilateralChannelFeatures(unittest.TestCase):
    def test_asi_and_coherence(self):
        # Perfect symmetry
        self.assertAlmostEqual(compute_asymmetry_index(10.0, 10.0), 0.0, places=4)
        # Purely left
        self.assertAlmostEqual(compute_asymmetry_index(10.0, 0.0), 1.0, places=4)
        # Purely right
        self.assertAlmostEqual(compute_asymmetry_index(0.0, 10.0), -1.0, places=4)

        # Coherence
        sig = np.sin(np.linspace(0, 10, 100))
        self.assertAlmostEqual(compute_band_coherence(sig, sig), 1.0, places=4)
        self.assertAlmostEqual(compute_band_coherence(sig, -sig), -1.0, places=4)

    def test_dwt_features_bilateral(self):
        eeg_2ch = np.random.randn(2, 1024)  # 2 channels, 1024 samples (4s @ 256Hz)
        feats_joint = dwt_features_bilateral(eeg_2ch, mode="joint")
        self.assertEqual(feats_joint.shape, (5, 6))

        feats_split = dwt_features_bilateral(eeg_2ch, mode="split")
        self.assertEqual(feats_split.shape, (5, 10))


class TestClosedLoopNormalizer(unittest.TestCase):
    def test_model_gated_streaming(self):
        model = FastGRNNClassifier(input_size=4, hidden_size=16)
        X_raw = np.random.uniform(1.0, 10.0, size=(20, 5, 4)).astype(np.float32)
        groups = np.array([0] * 10 + [1] * 10)
        mean_prior = np.mean(X_raw, axis=0)
        std_prior = np.std(X_raw, axis=0)

        X_normed, preds = generate_model_gated_features(
            X_raw, groups, model, mean_prior, std_prior, warmup=5
        )
        self.assertEqual(X_normed.shape, X_raw.shape)
        self.assertEqual(len(preds), 20)


class TestCompressedFastGRNN(unittest.TestCase):
    def test_svd_factorization_and_lut(self):
        dense = FastGRNNClassifier(input_size=4, hidden_size=16)
        compressed = factorize_dense_model_to_low_rank(dense, target_u_rank=4)
        self.assertEqual(compressed.u_rank, 4)

        prof = profile_cell_complexity(hidden_size=32, input_size=4, u_rank=8)
        self.assertGreater(prof["param_reduction_pct"], 35.0)

        # Test LUT simulation
        lut_sim = FixedPointLUTSimulator(table_size=256)
        x_test = np.linspace(-3.0, 3.0, 50)
        tanh_err = np.max(np.abs(lut_sim.tanh_lut(x_test) - np.tanh(x_test)))
        self.assertLess(tanh_err, 0.01)

        sigm_err = np.max(np.abs(lut_sim.sigmoid_lut(x_test) - (1.0 / (1.0 + np.exp(-x_test)))))
        self.assertLess(sigm_err, 0.01)

        x_t = np.random.randn(1, 4).astype(np.float32)
        h_prev = np.random.randn(1, 16).astype(np.float32)
        h_sim = lut_sim.simulate_fastgrnn_step(compressed.cell, x_t, h_prev)
        self.assertEqual(h_sim.shape, (1, 16))


class TestPersonalizationAdapter(unittest.TestCase):
    def test_caregiver_feedback(self):
        adapter = PersonalizedThresholdAdapter(base_seizure_threshold=0.50)
        # False alarm -> increases threshold
        adapter.report_false_alarm(notes="Chewing lunch")
        self.assertGreater(adapter.seizure_threshold, 0.50)

        # Missed seizure -> decreases threshold
        curr_th = adapter.seizure_threshold
        adapter.report_missed_seizure(notes="Focal impaired awareness event")
        self.assertLess(adapter.seizure_threshold, curr_th)

        audit = adapter.get_audit_trail()
        self.assertEqual(len(audit), 2)
        self.assertEqual(audit[0]["event"], "FALSE_ALARM")
        self.assertEqual(audit[1]["event"], "MISSED_SEIZURE")


class TestBenchmarkAlternatives(unittest.TestCase):
    def test_architectures_forward(self):
        x = torch.randn(4, 5, 4)  # batch=4, 5 steps, 4 features
        # 1D-CNN
        cnn = Tiny1DCNN(in_channels=4)
        out_cnn = cnn(x)
        self.assertEqual(out_cnn.shape, (4, 2))

        # Standard GRU
        gru = StandardGRUClassifier(input_size=4, hidden_size=16)
        out_gru = gru(x)
        self.assertEqual(out_gru.shape, (4, 2))

        # FastRNN
        fastrnn = FastRNNClassifier(input_size=4, hidden_size=32)
        out_fr = fastrnn(x)
        self.assertEqual(out_fr.shape, (4, 2))

        # Decision Tree Cascade
        X_seq_np = np.random.randn(20, 5, 4)
        y_np = np.random.choice([0, 1], size=20)
        dt = DecisionTreeCascade()
        dt.fit(X_seq_np, y_np)
        preds, probs, cycles = dt.predict(X_seq_np)
        self.assertEqual(len(preds), 20)
        self.assertEqual(len(cycles), 20)

        # e-Glass Hierarchical Cascade
        eglass = EGlassHierarchicalCascade(exit_threshold=0.85)
        eglass.fit(X_seq_np, y_np)
        eg_preds, eg_probs, eg_cycles = eglass.predict(X_seq_np)
        self.assertEqual(len(eg_preds), 20)
        self.assertEqual(len(eg_cycles), 20)


class TestPreprocessingChain(unittest.TestCase):
    def test_causal_filter_chain(self):
        fs = 256
        t = np.linspace(0, 2, fs * 2, endpoint=False)
        # Signal with DC offset (50 uV) + 10 Hz rhythm + 50 Hz powerline hum
        raw = 50.0 + 20.0 * np.sin(2 * np.pi * 10 * t) + 15.0 * np.sin(2 * np.pi * 50 * t)
        chain = CausalFilterChain(fs=fs, hp_cutoff=0.5, mains_notch=50.0)

        # Filter in two streaming chunks
        chunk1 = chain.filter_stream(raw[:fs])
        chunk2 = chain.filter_stream(raw[fs:])
        filtered = np.concatenate([chunk1, chunk2])

        # DC offset should be eliminated (mean near 0)
        self.assertLess(abs(float(np.mean(filtered[fs//2:]))), 2.0)
        # Preprocessing cycle cost
        self.assertGreater(chain.get_cycle_cost(fs), 1000)

    def test_signal_quality_gate(self):
        gate = SignalQualityGate()
        # Clean EEG: ~30 uV RMS
        clean = np.random.normal(0, 30, 256).astype(np.float32)
        valid, code = gate.evaluate_window(clean)
        self.assertTrue(valid)
        self.assertEqual(code, 'clean')

        # Flatline (< 1 uV)
        flat = np.zeros(256, dtype=np.float32)
        valid, code = gate.evaluate_window(flat)
        self.assertFalse(valid)
        self.assertEqual(code, 'flatline')

        # Clipping (> 490 uV)
        clipped = np.clip(np.random.normal(0, 300, 256), -495.0, 495.0).astype(np.float32)
        valid, code = gate.evaluate_window(clipped)
        self.assertFalse(valid)
        self.assertEqual(code, 'clipping')

        # Electrode pop
        pop = clean.copy()
        pop[50] = 600.0
        valid, code = gate.evaluate_window(pop)
        self.assertFalse(valid)
        self.assertEqual(code, 'electrode_pop')

    def test_ensure_microvolts(self):
        # Volts input
        v_sig = np.random.normal(0, 50e-6, 1000).astype(np.float32)
        uv_sig = ensure_microvolts(v_sig)
        self.assertGreater(float(np.max(np.abs(uv_sig))), 10.0)

        # Microvolts input
        orig_uv = np.random.normal(0, 50.0, 1000).astype(np.float32)
        same_uv = ensure_microvolts(orig_uv)
        np.testing.assert_allclose(same_uv, orig_uv)

    def test_emg_gate(self):
        emg_gate = EMGArtifactGate()
        # High-frequency dominant (chewing)
        hf_dominated = [100.0, 50.0, 10.0, 5.0, 5.0]
        is_emg, ratio = emg_gate.is_emg_contaminated(hf_dominated)
        self.assertTrue(is_emg)
        self.assertGreater(ratio, 2.5)

        # Low-frequency dominant (clean/seizure)
        lf_dominated = [2.0, 5.0, 20.0, 40.0, 80.0]
        is_emg, ratio = emg_gate.is_emg_contaminated(lf_dominated)
        self.assertFalse(is_emg)


class TestProgressiveInferenceAndSeizeIT2(unittest.TestCase):
    def test_progressive_wavelet_parity(self):
        from data_pipeline.features import (
            ProgressiveWaveletExtractor,
            ProgressiveBilateralWaveletExtractor,
            compute_progressive_cycle_savings,
            dwt_features_sequential
        )
        from data_pipeline.channel_features import dwt_features_bilateral

        # Test single-channel progressive parity with dwt_features_sequential
        x = np.random.randn(1024) * 40.0
        ref = dwt_features_sequential(x, finest_first=True)

        prog_ext = ProgressiveWaveletExtractor(x)
        prog_all = prog_ext.compute_all()
        np.testing.assert_allclose(prog_all, ref, atol=1e-6)

        # Test on-demand step computation
        prog_step = ProgressiveWaveletExtractor(x)
        s0 = prog_step.compute_step(0)
        np.testing.assert_allclose(s0, ref[0], atol=1e-6)
        self.assertEqual(prog_step.current_step, 1)

        # Test bilateral progressive parity
        x2 = np.random.randn(2, 1024) * 40.0
        ref_bi = dwt_features_bilateral(x2, mode="joint")
        prog_bi = ProgressiveBilateralWaveletExtractor(x2, mode="joint")
        prog_bi_all = prog_bi.compute_all()
        np.testing.assert_allclose(prog_bi_all, ref_bi, atol=1e-6)

    def test_predict_progressive_raw(self):
        model = FastGRNNClassifier(input_size=4, hidden_size=16)
        x_raw = np.random.randn(1024) * 35.0

        pred, exit_step, cycles, energy, p_seiz = model.predict_progressive_raw(
            x_raw, exit_threshold=0.90, min_exit_step=2
        )
        self.assertIn(pred, [0, 1])
        self.assertIn(exit_step, range(2, 5))
        self.assertGreater(cycles, 10000)
        self.assertGreater(energy, 2.0)
        self.assertGreaterEqual(p_seiz, 0.0)
        self.assertLessEqual(p_seiz, 1.0)

    def test_two_timescale_progressive_streaming(self):
        model = TwoTimescaleFastGRNN(input_size=4, hidden_size=16, slow_dim=8)
        x_raw = np.random.randn(1024) * 35.0

        pred, exit_step, cycles, energy, slow_st, p_seiz = model.step_streaming_progressive_raw(
            x_raw, prev_slow_state=None, exit_threshold=0.90, min_exit_step=2
        )
        self.assertIn(pred, [0, 1])
        self.assertIn(exit_step, range(2, 5))
        self.assertEqual(len(slow_st), 8)

    def test_progressive_cycle_savings_math(self):
        from data_pipeline.features import compute_progressive_cycle_savings, PROGRESSIVE_FULL_CYCLES
        # When all windows exit at step 0 (earliest exit)
        exit_steps = [0, 0, 0, 0]
        res = compute_progressive_cycle_savings(exit_steps)
        self.assertGreater(res["cycle_savings_pct"], 50.0)

        # When all windows proceed to step 4 (full compute)
        exit_steps_full = [4, 4, 4, 4]
        res_full = compute_progressive_cycle_savings(exit_steps_full)
        self.assertAlmostEqual(res_full["cycle_savings_pct"], 0.0, places=2)

    def test_seizeit2_mock_generation_and_loading(self):
        import tempfile
        import shutil
        from data_pipeline.seizeit2_loader import (
            generate_synthetic_seizeit2_patient,
            build_seizeit2_patient_dataset
        )
        temp_dir = tempfile.mkdtemp()
        try:
            sub_dir = os.path.join(temp_dir, "sub-001")
            generate_synthetic_seizeit2_patient(sub_dir, sub_id="sub-001", n_runs=1, duration_sec=120)

            X, y, g = build_seizeit2_patient_dataset(sub_dir, window_sec=4, stride_sec=1.0)
            self.assertIsNotNone(X)
            self.assertGreater(len(y), 0)
            self.assertIn(1, y)  # Has seizure windows
            self.assertEqual(X.shape[1:], (5, 4))
        finally:
            shutil.rmtree(temp_dir)



if __name__ == "__main__":
    unittest.main()
