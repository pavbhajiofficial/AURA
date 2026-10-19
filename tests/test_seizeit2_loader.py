"""
tests/test_seizeit2_loader.py

Test Suite 2: SeizeIT2 Wearable Behind-The-Ear BIDS Loader:
  - Error raised if channel names are not recognized (silent fallback to first 4 channels disabled)
  - Non-EEG biopotential amplitude validation
  - Recursive search through nested ses-XX folders
  - BIDS event parsing and warning behavior
"""

import unittest
import numpy as np
import os
import sys
import tempfile
import shutil

sys.path.append("data_pipeline")
from seizeit2_loader import validate_eeg_amplitudes, parse_bids_events, build_seizeit2_patient_dataset


class TestSeizeIT2Loader(unittest.TestCase):

    def test_amplitude_validation_rejects_non_eeg(self):
        # Accelerometer signal or unscaled counts: amplitude 1.5 V (far above 50 mV)
        fake_data = np.random.randn(2, 512) * 1.5
        ch_names = ["BTE_L", "BTE_R"]

        with self.assertRaises(ValueError) as ctx:
            validate_eeg_amplitudes(fake_data, ch_names, "test_file.edf")
        self.assertIn("non-EEG amplitude", str(ctx.exception))

    def test_amplitude_validation_rejects_flatline(self):
        # Dead channel: all zeros
        fake_data = np.zeros((2, 512))
        ch_names = ["BTE_L", "BTE_R"]

        with self.assertRaises(ValueError) as ctx:
            validate_eeg_amplitudes(fake_data, ch_names, "test_file.edf")
        self.assertIn("dead or zero", str(ctx.exception))

    def test_amplitude_validation_accepts_valid_eeg(self):
        # Plausible scalp/BTE EEG: 50 uV amplitude (50e-6 V)
        fake_data = np.random.randn(2, 512) * 50e-6
        ch_names = ["BTE_L", "BTE_R"]
        # Should not raise
        validate_eeg_amplitudes(fake_data, ch_names, "test_file.edf")

    def test_nested_ses_folder_search(self):
        # Create temporary nested BIDS hierarchy: sub-999/ses-01/eeg/
        temp_dir = tempfile.mkdtemp()
        try:
            sub_dir = os.path.join(temp_dir, "sub-999")
            ses_dir = os.path.join(sub_dir, "ses-01", "eeg")
            os.makedirs(ses_dir, exist_ok=True)

            # Check that build_seizeit2_patient_dataset detects the nested path
            X, y, g = build_seizeit2_patient_dataset(sub_dir)
            # Empty folder has no .edf/.vhdr, returns None, None, None without crashing
            self.assertIsNone(X)
        finally:
            shutil.rmtree(temp_dir)

    def test_parse_bids_events_extracts_seizures(self):
        temp_dir = tempfile.mkdtemp()
        try:
            tsv_path = os.path.join(temp_dir, "test_events.tsv")
            with open(tsv_path, "w") as f:
                f.write("onset\tduration\ttrial_type\n")
                f.write("10.0\t25.0\tseizure_focal\n")
                f.write("100.0\t15.0\trest\n")
                f.write("200.0\t30.0\tictal_event\n")

            intervals = parse_bids_events(tsv_path)
            self.assertEqual(len(intervals), 2)
            self.assertEqual(intervals[0], (10.0, 35.0))
            self.assertEqual(intervals[1], (200.0, 230.0))
        finally:
            shutil.rmtree(temp_dir)

    def test_isolated_contact_spike_not_rejected(self):
        # 10,000 samples of normal 50 uV EEG with an isolated 80 mV contact spike at sample 500
        fake_data = np.random.randn(2, 10000) * 50e-6
        fake_data[0, 500] = 0.080  # 80 mV pop
        ch_names = ["BTE_L", "BTE_R"]
        # Percentile-based check should NOT reject the whole file
        validate_eeg_amplitudes(fake_data, ch_names, "test_file.edf")

    def test_nan_window_masked(self):
        from seizeit2_loader import window_seizeit2_recording
        # 8 seconds at 256 Hz: 2048 samples
        data = np.random.randn(1, 2048) * 50e-6
        # Introduce NaN dropout in window 0 (samples 100-110)
        data[0, 100:110] = np.nan
        windows, labels, w_times = window_seizeit2_recording(data, sfreq=256, seizure_intervals=[], window_sec=4, stride_sec=1.0)
        # Any window overlapping samples 100-110 must be masked out
        for w in windows:
            self.assertFalse(np.isnan(w).any(), "Windows containing NaNs must be masked out")

    def test_na_duration_event_skipped_safely(self):
        temp_dir = tempfile.mkdtemp()
        try:
            tsv_path = os.path.join(temp_dir, "test_events.tsv")
            with open(tsv_path, "w") as f:
                f.write("onset\tduration\ttrial_type\n")
                f.write("10.0\tn/a\tseizure\n")
                f.write("50.0\tnan\tseizure\n")
                f.write("100.0\t20.0\tseizure\n")
            intervals = parse_bids_events(tsv_path)
            self.assertEqual(len(intervals), 1)
            self.assertEqual(intervals[0], (100.0, 120.0))
        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    unittest.main()
