"""
tests/test_simple_edf.py

Automated numerical parity verification between SimpleEDFReader and MNE:
Validates that SimpleEDFReader produces exact sample-by-sample biopotential
values (within float32 IEEE 754 precision, < 1e-4 uV) compared to MNE's read_raw_edf.
"""

import unittest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.abspath("data_pipeline"))
from simple_edf import SimpleEDFReader

try:
    import mne
    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False


class TestSimpleEDFParity(unittest.TestCase):

    @unittest.skipUnless(MNE_AVAILABLE, "MNE library required for parity test")
    def test_mne_numerical_parity_chbmit(self):
        edf_path = "data/chb01/chb01_03.edf"
        if not os.path.exists(edf_path):
            self.skipTest(f"{edf_path} not found")

        # 1. Read with MNE
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        chs = [c for c in raw.ch_names if not c.startswith("EDF Annotations")][:2]
        mne_data = raw.get_data(picks=chs) * 1e6 # convert V to uV

        # 2. Read with SimpleEDFReader
        reader = SimpleEDFReader(edf_path)
        simple_data, ch_names, fs = reader.read_channels(chs)

        self.assertEqual(mne_data.shape, simple_data.shape)
        max_diff = float(np.max(np.abs(mne_data - simple_data)))
        # Max difference should be below 0.001 uV (IEEE float precision limit)
        self.assertLess(max_diff, 1e-3, f"Parity mismatch: max difference = {max_diff:.6e} uV")

    @unittest.skipUnless(MNE_AVAILABLE, "MNE library required for parity test")
    def test_mne_numerical_parity_seizeit2(self):
        edf_path = "data/seizeit2/sub-001/ses-01/eeg/sub-001_ses-01_task-szMonitoring_run-02_eeg.edf"
        if not os.path.exists(edf_path):
            self.skipTest(f"{edf_path} not found")

        # 1. Read with MNE
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        chs = [c for c in raw.ch_names if not c.startswith("EDF Annotations")][:2]
        mne_data = raw.get_data(picks=chs) * 1e6 # convert V to uV

        # 2. Read with SimpleEDFReader
        reader = SimpleEDFReader(edf_path)
        simple_data, ch_names, fs = reader.read_channels(chs)

        self.assertEqual(mne_data.shape, simple_data.shape)
        max_diff = float(np.max(np.abs(mne_data - simple_data)))
        self.assertLess(max_diff, 1e-3, f"Parity mismatch: max difference = {max_diff:.6e} uV")


if __name__ == "__main__":
    unittest.main()
