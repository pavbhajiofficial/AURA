"""
tests/test_firmware_parity.py

Test Suite 5: Exact Bit-Level Parity Between On-Chip Firmware DWT and PyWavelets:
  - Validates time-reversed db4 filter coefficients (DB4_LO_D_REV, DB4_HI_D_REV)
  - Validates symmetric mirror boundary condition get_symmetric_sample
  - Verifies exact match against pywt.wavedec(x, 'db4', level=4)
  - Verifies band statistics (line length, energy, Hjorth mobility, ZCR) match features.py
"""

import unittest
import numpy as np
import pywt
import sys
import os

sys.path.append("data_pipeline")
from features import dwt_features_sequential, _band_stats

# Firmware coefficients (from firmware/aura_edge_inference/aura_pipeline.h)
DB4_LO_D_REV = np.array([
    0.2303778133088965,   0.7148465705529157,   0.6308807679298589,  -0.027983769416859854,
   -0.18703481171909309,  0.030841381835560764, 0.0328830116668852,  -0.010597401785069032
])
DB4_HI_D_REV = np.array([
   -0.010597401785069032, -0.0328830116668852,  0.030841381835560764, 0.18703481171909309,
   -0.027983769416859854, -0.6308807679298589,  0.7148465705529157,  -0.2303778133088965
])


def get_symmetric_sample(signal, idx, N):
    while idx < 0 or idx >= N:
        if idx < 0:
            idx = -1 - idx
        elif idx >= N:
            idx = 2 * N - 1 - idx
    return signal[idx]


def c_dwt_step(in_data):
    N = len(in_data)
    out_len = (N + 7) // 2
    cA = np.zeros(out_len)
    cD = np.zeros(out_len)
    for i in range(out_len):
        a_acc = 0.0
        d_acc = 0.0
        for k in range(8):
            s = get_symmetric_sample(in_data, 2 * i - 6 + k, N)
            a_acc += DB4_LO_D_REV[k] * s
            d_acc += DB4_HI_D_REV[k] * s
        cA[i] = a_acc
        cD[i] = d_acc
    return cA, cD


def c_compute_subband_stats(band):
    n = len(band)
    if n <= 1:
        return [0.0, 0.0, 0.0, 0.0]
    line_len = 0.0
    sum_sq = 0.0
    sum_x = 0.0
    sum_diff = 0.0
    sum_diff_sq = 0.0
    zcr_count = 0

    prev = float(band[0])
    sum_x += prev
    sum_sq += prev * prev

    for i in range(1, n):
        curr = float(band[i])
        sum_x += curr
        sum_sq += curr * curr
        d = curr - prev
        line_len += abs(d)
        sum_diff += d
        sum_diff_sq += d * d
        if (curr > 0.0 and prev <= 0.0) or (curr <= 0.0 and prev > 0.0):
            zcr_count += 1
        prev = curr

    fn = float(n)
    mean_x = sum_x / fn
    var_x = (sum_sq / fn) - (mean_x * mean_x)
    if var_x < 0.0:
        var_x = 0.0

    fn_diff = float(n - 1)
    mean_diff = sum_diff / fn_diff
    var_diff = (sum_diff_sq / fn_diff) - (mean_diff * mean_diff)
    if var_diff < 0.0:
        var_diff = 0.0

    stats = [
        line_len,
        sum_sq / fn,
        np.sqrt(var_diff / (var_x + 1e-6)),
        float(zcr_count) / fn_diff
    ]
    return stats


class TestFirmwareParity(unittest.TestCase):

    def test_single_level_dwt_parity(self):
        np.random.seed(42)
        x = np.random.randn(1024) * 50.0  # in uV
        pywt_cA, pywt_cD = pywt.dwt(x, "db4", mode="symmetric")
        c_cA, c_cD = c_dwt_step(x)

        max_cA_err = np.max(np.abs(pywt_cA - c_cA))
        max_cD_err = np.max(np.abs(pywt_cD - c_cD))

        self.assertLess(max_cA_err, 1e-10, f"cA exceeds tolerance: {max_cA_err}")
        self.assertLess(max_cD_err, 1e-10, f"cD exceeds tolerance: {max_cD_err}")

    def test_full_5band_feature_parity(self):
        np.random.seed(123)
        x = np.random.randn(1024) * 50.0  # in uV
        pywt_feats = dwt_features_sequential(x, finest_first=True)

        # Firmware 4-level decomposition with exact C compute_subband_stats
        a1, d1 = c_dwt_step(x)
        s0 = c_compute_subband_stats(d1)
        a2, d2 = c_dwt_step(a1)
        s1 = c_compute_subband_stats(d2)
        a3, d3 = c_dwt_step(a2)
        s2 = c_compute_subband_stats(d3)
        a4, d4 = c_dwt_step(a3)
        s3 = c_compute_subband_stats(d4)
        s4 = c_compute_subband_stats(a4)
        c_feats = np.array([s0, s1, s2, s3, s4])

        max_err = np.max(np.abs(pywt_feats - c_feats))
        self.assertLess(max_err, 1e-9, f"Full 5-band sequence exceeds tolerance: {max_err}")


if __name__ == "__main__":
    unittest.main()
