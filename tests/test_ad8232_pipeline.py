"""
tests/test_ad8232_pipeline.py

Unit tests for AD8232 front-end emulation, constant-memory streaming P^2 normalizer,
electrode contact state machine, and two-stage cascade detector.
"""

import unittest
import numpy as np
import sys

sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "optimization")

from ad8232_emulation import AD8232FrontEndModel
from streaming_calibration import P2QuantileEstimator, StreamingRobustNormalizer, ElectrodeContactStateMachine
from cascade_detector import TwoStageCascadeDetector


class TestAD8232Pipeline(unittest.TestCase):
    def test_ad8232_emulation_chain(self):
        afe = AD8232FrontEndModel(sample_rate_hz=256.0, gain_v_v=1100.0, input_noise_rms_uv=2.2)
        t = np.linspace(0, 1.0, 256, endpoint=False)
        # 10 Hz sine wave with 20 uV amplitude (typical EEG alpha rhythm)
        raw_eeg = 20.0 * np.sin(2 * np.pi * 10 * t)

        recon_uv, adc_counts, rail_mask = afe.emulate_channel(raw_eeg, add_noise=True, quantize=True)

        self.assertEqual(len(recon_uv), 256)
        self.assertEqual(len(adc_counts), 256)
        # ADC counts should be around mid-scale (~2048)
        self.assertTrue(np.all((adc_counts >= 0) & (adc_counts < 4096)))
        self.assertAlmostEqual(np.mean(adc_counts), 2048.0, delta=100.0)
        # Signal should not rail under 20 uV input
        self.assertFalse(np.any(rail_mask))

        # Test rail saturation on gross motion artifact (5 mV input)
        gross_motion = 5000.0 * np.sin(2 * np.pi * 1 * t)
        _, sat_counts, sat_mask = afe.emulate_channel(gross_motion, add_noise=False, quantize=True)
        self.assertTrue(np.any(sat_mask))
        self.assertTrue(np.any(sat_counts >= 3971) or np.any(sat_counts <= 124))

    def test_p2_quantile_estimator(self):
        p2 = P2QuantileEstimator(p=0.5)
        np.random.seed(42)
        data = np.random.normal(loc=15.0, scale=3.0, size=1000)

        for x in data:
            p2.update(x)

        est_median = p2.get_estimate()
        true_median = float(np.median(data))
        # P^2 streaming estimate should be within 5% of true batch median
        self.assertAlmostEqual(est_median, true_median, delta=0.5)

    def test_streaming_robust_normalizer(self):
        norm = StreamingRobustNormalizer(num_features=2, warmup_windows=50)
        np.random.seed(42)
        stream_ch0 = np.random.normal(loc=10.0, scale=2.0, size=200)
        stream_ch1 = np.random.normal(loc=5.0, scale=1.0, size=200)

        z_scores = []
        for x0, x1 in zip(stream_ch0, stream_ch1):
            z = norm.update_and_transform([x0, x1])
            z_scores.append(z)

        z_arr = np.array(z_scores)
        # Late window z-scores should have zero mean and unit scale
        late_z = z_arr[60:]
        self.assertAlmostEqual(float(np.mean(late_z[:, 0])), 0.0, delta=0.35)
        self.assertAlmostEqual(float(np.mean(late_z[:, 1])), 0.0, delta=0.35)

    def test_electrode_state_machine_and_fast_restore(self):
        sm = ElectrodeContactStateMachine(warmup_windows=10, settle_windows=2)

        # 1. Normal attached state
        res1 = sm.step(lo_plus=False, lo_minus=False, min_adc_count=1900, max_adc_count=2200)
        self.assertFalse(res1["assert_fr_pulse"])

        # 2. Lead-off asserted (electrode fell off)
        res_lo = sm.step(lo_plus=True, lo_minus=False, min_adc_count=2048, max_adc_count=2048)
        self.assertEqual(res_lo["state_name"], "LEAD_OFF")
        self.assertFalse(res_lo["allow_alarm"])
        self.assertTrue(res_lo["freeze_baseline"])

        # 3. Contact restored -> Fast-Restore asserted
        res_fr = sm.step(lo_plus=False, lo_minus=False, min_adc_count=2048, max_adc_count=2048)
        self.assertEqual(res_fr["state_name"], "FAST_RESTORE")
        self.assertTrue(res_fr["assert_fr_pulse"])
        self.assertFalse(res_fr["allow_alarm"])

        # 4. Rail saturation
        res_sat = sm.step(lo_plus=False, lo_minus=False, min_adc_count=50, max_adc_count=2048)
        self.assertEqual(res_sat["state_name"], "RAIL_SATURATED")
        self.assertTrue(res_sat["assert_fr_pulse"])
        self.assertFalse(res_sat["allow_alarm"])

    def test_cascade_detector(self):
        cascade = TwoStageCascadeDetector(stage1_threshold=3.0)
        np.random.seed(42)
        n_samples = 500
        # Simulated features: 5 time steps, 10 channels
        X = np.random.randn(n_samples, 5, 10).astype(np.float32)
        y = np.zeros(n_samples, dtype=np.int64)
        # 20 true seizure windows with high line-length and feature shifts
        y[:20] = 1
        X[:20] += 3.5

        # Line-length proxy
        s_ll = np.mean(X[:, :, 0], axis=1) + 2.0

        train_res = cascade.train_stage2_on_false_positives(X, y, s_ll)
        self.assertTrue(cascade.is_trained)
        self.assertGreater(train_res["n_true_ictal_train"], 0)

        scores, wake_pct = cascade.predict_stream(X, s_ll)
        self.assertEqual(len(scores), n_samples)
        # Stage 2 should wake on a small fraction of windows
        self.assertLess(wake_pct, 50.0)


if __name__ == "__main__":
    unittest.main()
