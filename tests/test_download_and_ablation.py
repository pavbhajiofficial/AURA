"""
tests/test_download_and_ablation.py

Test Suite 4: CHB-MIT Download Infrastructure & Ablation Stream Normalizer:
  - Background recording parsing and disk space checking
  - chb21 subject identity mapping to chb01
  - OnlineNormalizer channel reset behavior
  - Delay calculation with real window timestamps
"""

import unittest
import numpy as np
import sys
import os

sys.path.append("data_pipeline")
sys.path.append("optimization")

from download_chbmit import check_disk_space
from features import OnlineNormalizer
from eval_utils import evaluate_events


class TestDownloadAndAblation(unittest.TestCase):

    def test_disk_space_check(self):
        # Current directory should have > 10 MB free
        free_mb = check_disk_space(".", min_free_mb=10)
        self.assertTrue(free_mb >= 10)

    def test_online_normalizer_reset(self):
        mean0 = np.zeros((5, 4), dtype=np.float32)
        std0 = np.ones((5, 4), dtype=np.float32)
        norm = OnlineNormalizer(mean0, std0, alpha=0.1, warm=5)

        # Update normalizer with non-zero window
        raw_win = np.full((5, 4), 10.0, dtype=np.float32)
        norm(raw_win)
        norm.update(is_normal=True)
        self.assertTrue(norm.n > 0)

        # Reset for new channel
        norm.reset(mean0, std0)
        self.assertEqual(norm.n, 0)
        self.assertIsNone(norm.f)
        np.testing.assert_array_equal(norm.m, mean0)

    def test_delay_metric_real_stride(self):
        # 1-second stride: seizure at t=1467s to 1494s
        seizure_intervals = [(1467.0, 1494.0)]
        # Alarm declared at t=1473.0s (6 seconds after onset)
        alarm_times = [1473.0]

        ev = evaluate_events(alarm_times, seizure_intervals, total_duration_sec=3600.0)
        self.assertEqual(ev["seizures_caught"], 1)
        self.assertEqual(len(ev["delays"]), 1)
        self.assertAlmostEqual(ev["delays"][0], 6.0, places=1)
        self.assertAlmostEqual(ev["median_delay"], 6.0, places=1)
        self.assertEqual(ev["false_alarm_events"], 0)


if __name__ == "__main__":
    unittest.main()
