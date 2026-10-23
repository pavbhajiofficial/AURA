"""
tests/test_compressed_fastgrnn.py

Unit test verification for Compressed FastGRNN Edge Architectures:
- SVD Factorization of Dense Weights into Low-Rank Factors (rank r=8)
- Parameter count reduction parity
- Fixed-Point Q15 LUT activation simulation parity vs FP32
- Streaming early-exit inference compatibility
"""

import unittest
import numpy as np
import torch
import os
import sys

sys.path.insert(0, os.path.abspath("classifier"))
sys.path.insert(0, os.path.abspath("optimization"))

from fastgrnn_model import FastGRNNClassifier
from compressed_fastgrnn import (
    CompressedFastGRNNClassifier,
    factorize_dense_model_to_low_rank,
    FixedPointLUTSimulator,
    profile_cell_complexity
)


class TestCompressedFastGRNN(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.dense_model = FastGRNNClassifier(input_size=4, hidden_size=32, num_classes=2, num_steps=5)
        self.batch_size = 4
        self.seq_len = 5
        self.x = torch.randn(self.batch_size, self.seq_len, 4)

    def test_profile_cell_complexity(self):
        prof = profile_cell_complexity(hidden_size=48, input_size=4, u_rank=8)
        self.assertEqual(prof["hidden_size"], 48)
        self.assertEqual(prof["u_rank"], 8)
        self.assertEqual(prof["u_params"], 48 * 8 + 8 * 48)
        self.assertGreater(prof["param_reduction_pct"], 45.0)

    def test_svd_factorization(self):
        lowrank_model = factorize_dense_model_to_low_rank(self.dense_model, target_u_rank=8)
        self.assertIsInstance(lowrank_model, CompressedFastGRNNClassifier)
        self.assertEqual(lowrank_model.cell.uRank, 8)

        # Output shape parity
        out_dense = self.dense_model(self.x)
        out_lr = lowrank_model(self.x)
        self.assertEqual(out_dense.shape, out_lr.shape)

    def test_early_exit_interface(self):
        lowrank_model = factorize_dense_model_to_low_rank(self.dense_model, target_u_rank=8)
        preds, exit_steps, costs = lowrank_model.predict_early_exit(self.x, exit_threshold=0.90)
        self.assertEqual(len(preds), self.batch_size)
        self.assertEqual(len(exit_steps), self.batch_size)
        self.assertEqual(len(costs), self.batch_size)
        self.assertTrue(np.all((exit_steps >= 0) & (exit_steps < self.seq_len)))

    def test_q15_lut_parity(self):
        lut_sim = FixedPointLUTSimulator(table_size=256)
        x_test = np.linspace(-3.0, 3.0, 50, dtype=np.float32)

        # Sigmoid LUT error should be < 0.02 vs exact expf
        sigm_lut = lut_sim.sigmoid_lut(x_test)
        sigm_true = 1.0 / (1.0 + np.exp(-x_test))
        max_sigm_err = float(np.max(np.abs(sigm_lut - sigm_true)))
        self.assertLess(max_sigm_err, 0.02, f"Sigmoid LUT error too large: {max_sigm_err:.4f}")

        # Tanh LUT error should be < 0.02 vs exact tanh
        tanh_lut = lut_sim.tanh_lut(x_test)
        tanh_true = np.tanh(x_test)
        max_tanh_err = float(np.max(np.abs(tanh_lut - tanh_true)))
        self.assertLess(max_tanh_err, 0.02, f"Tanh LUT error too large: {max_tanh_err:.4f}")


if __name__ == "__main__":
    unittest.main()
