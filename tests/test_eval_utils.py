"""
tests/test_eval_utils.py

Test Suite 1: Clinically Rigorous Event Evaluation & Persistence Logic:
  - 8s persistence to raise alarm (no 1-2s flicker triggers)
  - 20s clear period
  - 60s refractory period
  - Recording gap reset (gaps > max_gap_sec do not bridge persistence)
  - Missed seizure sentinel is strictly None (never -1.0)
  - Negative delay supported for preictal early detections
  - Accurate hours accounting based on continuous time, not n_windows * window_sec
"""

import unittest
import numpy as np
import sys
import os

sys.path.append("optimization")
from eval_utils import compute_alarms, evaluate_events, evaluate_recording_stream


class TestEvalUtils(unittest.TestCase):

    def test_short_flicker_suppressed(self):
        # 1-second stride: 3 consecutive positives = 3s duration (< 8s threshold) -> NO ALARM
        w_times = np.arange(20, dtype=float)
        preds = np.zeros(20, dtype=int)
        preds[5:8] = 1  # 3s positive burst

        alarm_times, smoothed = compute_alarms(
            preds, w_times, raise_persist_sec=8.0, clear_persist_sec=20.0, refractory_sec=60.0
        )
        self.assertEqual(len(alarm_times), 0, "Flicker < 8s should not trigger alarm")
        self.assertEqual(smoothed.sum(), 0)

    def test_persistence_triggers_alarm(self):
        # 9 consecutive positive windows (spanning 8s) -> ALARM TRIGGERED
        w_times = np.arange(30, dtype=float)
        preds = np.zeros(30, dtype=int)
        preds[5:14] = 1  # 9 windows: t=5s to t=13s -> elapsed 8s

        alarm_times, smoothed = compute_alarms(
            preds, w_times, window_sec=4.0, raise_persist_sec=8.0, clear_persist_sec=20.0, refractory_sec=60.0
        )
        self.assertEqual(len(alarm_times), 1, "8s sustained positive should trigger exactly 1 alarm")
        # Strictly Causal Timing: 9th window starts at t=13.0s, spans 4s, so physical alarm time is 13.0s + 4.0s = 17.0s
        self.assertAlmostEqual(alarm_times[0], 17.0, places=1, msg="Alarm must fire at causal completion time (t_start + window_sec)")
        self.assertTrue(smoothed[13] == 1)

    def test_recording_gap_resets_persistence(self):
        # Wearable dropped packets: 4s positive, then 10s gap, then 5s positive
        # Neither segment alone reaches 8s -> NO ALARM
        w_times = np.array([0, 1, 2, 3, 14, 15, 16, 17, 18], dtype=float)
        preds = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=int)

        alarm_times, smoothed = compute_alarms(
            preds, w_times, raise_persist_sec=8.0, max_gap_sec=2.5
        )
        self.assertEqual(len(alarm_times), 0, "Gap > max_gap_sec should reset persistence counter")

    def test_four_second_stride_not_treated_as_gap(self):
        # Stride of 4s: consecutive windows are 4s apart.
        # Dynamic max_gap_sec adapts to stride (max(2.5, 4.0 * 1.5) = 6.0s) so it raises an alarm!
        w_times = np.arange(0, 40, 4.0, dtype=float)  # 0, 4, 8, 12, 16, 20...
        preds = np.zeros(len(w_times), dtype=int)
        preds[1:4] = 1  # windows at t=4s, 8s, 12s -> elapsed duration = 12 - 4 = 8s (>= 8.0s)

        alarm_times, smoothed = compute_alarms(
            preds, w_times, window_sec=4.0, raise_persist_sec=8.0
        )
        self.assertEqual(len(alarm_times), 1, "4s stride must adapt max_gap_sec and raise alarm")
        self.assertAlmostEqual(alarm_times[0], 12.0 + 4.0, places=1)

    def test_missed_seizure_sentinel_is_none(self):
        # Seizure interval at 100-150s, but alarms only at 10s and 200s
        seizure_intervals = [(100.0, 150.0)]
        alarm_times = [10.0, 200.0]

        res = evaluate_events(alarm_times, seizure_intervals, total_duration_sec=300.0)
        self.assertEqual(res["seizures_caught"], 0)
        self.assertEqual(res["sensitivity"], 0.0)
        self.assertEqual(len(res["delays"]), 1)
        self.assertIsNone(res["delays"][0], "Missed seizure sentinel must be strictly None (NOT -1.0)")
        self.assertIsNone(res["median_delay"])
        self.assertEqual(res["false_alarm_events"], 2)

    def test_negative_delay_for_early_detection(self):
        # Seizure starts at 100.0s; alarm fires at 90.0s (within preictal tolerance of 30s)
        seizure_intervals = [(100.0, 140.0)]
        alarm_times = [90.0]

        res = evaluate_events(alarm_times, seizure_intervals, total_duration_sec=200.0, preictal_tolerance_sec=30.0)
        self.assertEqual(res["seizures_caught"], 1)
        self.assertEqual(res["sensitivity"], 1.0)
        self.assertAlmostEqual(res["delays"][0], -10.0, places=1, msg="Early detection yields negative delay")
        self.assertAlmostEqual(res["median_delay"], -10.0, places=1)
        self.assertEqual(res["false_alarm_events"], 0)

    def test_seizure_free_recording_sensitivity_is_none(self):
        # A recording with 0 seizures must report sensitivity=None, NEVER 1.0 or 0.0
        res = evaluate_events(alarm_times=[50.0], seizure_intervals=[], total_duration_sec=3600.0)
        self.assertIsNone(res["sensitivity"], "Sensitivity must be strictly None when zero seizures occurred")
        self.assertEqual(res["false_alarm_events"], 1)
        self.assertAlmostEqual(res["fa_per_hour"], 1.0, places=2)

    def test_warmup_exclusion_counts_early_alarms_as_fa_not_detection(self):
        # Seizure at [33.0, 85.0] (matching sub-011 sz14).
        # Alarm at t=9.0s and t=59.0s fall inside [onset - 30s, offset] = [3.0, 85.0],
        # BEFORE warmup_sec=60.0 -> must NOT count as detections and MUST count as 2 FAs.
        seizure_intervals = [(33.0, 85.0)]
        res_early = evaluate_events(
            alarm_times=[9.0, 59.0],
            seizure_intervals=seizure_intervals,
            total_duration_sec=3600.0,
            preictal_tolerance_sec=30.0,
            warmup_sec=60.0,
        )
        self.assertEqual(res_early["seizures_caught"], 0)
        self.assertEqual(res_early["sensitivity"], 0.0)
        self.assertEqual(res_early["sensitivity_pre0s"], 0.0)
        self.assertEqual(res_early["sensitivity_pre30s"], 0.0)
        self.assertIsNone(res_early["delays"][0])
        self.assertEqual(res_early["false_alarm_events"], 2)

        # Alarm at t=65.0s (>= warmup_sec=60.0 and <= 85.0s) DOES count as detection;
        # t=9.0s still counts as 1 FA.
        res_post = evaluate_events(
            alarm_times=[9.0, 65.0],
            seizure_intervals=seizure_intervals,
            total_duration_sec=3600.0,
            preictal_tolerance_sec=30.0,
            warmup_sec=60.0,
        )
        self.assertEqual(res_post["seizures_caught"], 1)
        self.assertEqual(res_post["sensitivity"], 1.0)
        self.assertAlmostEqual(res_post["delays"][0], 32.0, places=2)
        self.assertEqual(res_post["false_alarm_events"], 1)


if __name__ == "__main__":
    unittest.main()
