import sys
import os

sys.path.append("classifier")
sys.path.append("data_pipeline")

import numpy as np
import torch
from fastgrnn_model import FastGRNNClassifier

def export():
    model = FastGRNNClassifier(4, 32, num_classes=2, num_steps=5)
    model.load_state_dict(torch.load("classifier/saved_models/fastgrnn_model.pt", map_location="cpu"))
    model.eval()

    W = model.cell.W.detach().numpy()
    U = model.cell.U.detach().numpy()
    bg = model.cell.bias_gate.detach().numpy().flatten()
    bu = model.cell.bias_update.detach().numpy().flatten()
    zeta_val = float(model.cell.zeta.detach().numpy().flatten()[0])
    nu_val = float(model.cell.nu.detach().numpy().flatten()[0])

    sig_zeta = 1.0 / (1.0 + np.exp(-zeta_val))
    sig_nu = 1.0 / (1.0 + np.exp(-nu_val))

    # All 5 heads
    fc_weights = [head.weight.detach().numpy() for head in model.heads] # each is (2, 32)
    fc_biases = [head.bias.detach().numpy() for head in model.heads]    # each is (2,)

    # Norm stats
    norm_stats = np.load("data_pipeline/features_out/norm_stats.npz")
    norm_mean = norm_stats["mean"]
    norm_std = norm_stats["std"]

    out_dir = "firmware/aura_edge_inference"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Export fastgrnn_weights.h
    with open(os.path.join(out_dir, "fastgrnn_weights.h"), "w") as f:
        f.write("// Auto-generated Multi-Head FastGRNN weights for Seeed XIAO nRF52840\n")
        f.write("// Supports Mechanism 1 (Self-Calibrating Normalizer) and Mechanism 2 (Streaming Early Exit)\n")
        f.write("#pragma once\n\n")

        f.write(f"const float SIGMOID_ZETA = {sig_zeta:.8f}f;\n")
        f.write(f"const float SIGMOID_NU   = {sig_nu:.8f}f;\n\n")

        f.write("const float W[4][32] = {\n")
        for i in range(4):
            f.write("  {" + ", ".join(f"{v:.8f}f" for v in W[i]) + "},\n")
        f.write("};\n\n")

        f.write("const float U[32][32] = {\n")
        for i in range(32):
            f.write("  {" + ", ".join(f"{v:.8f}f" for v in U[i]) + "},\n")
        f.write("};\n\n")

        f.write("const float BIAS_GATE[32] = {\n  " + ", ".join(f"{v:.8f}f" for v in bg) + "\n};\n\n")
        f.write("const float BIAS_UPDATE[32] = {\n  " + ", ".join(f"{v:.8f}f" for v in bu) + "\n};\n\n")

        # Multi-head FC weights: 5 heads for 5 sub-bands
        f.write("const float FC_WEIGHTS[5][2][32] = {\n")
        for t in range(5):
            f.write("  {\n")
            for c in range(2):
                f.write("    {" + ", ".join(f"{v:.8f}f" for v in fc_weights[t][c]) + "},\n")
            f.write("  },\n")
        f.write("};\n\n")

        f.write("const float FC_BIAS[5][2] = {\n")
        for t in range(5):
            f.write("  {" + ", ".join(f"{v:.8f}f" for v in fc_biases[t]) + "},\n")
        f.write("};\n\n")

        # Legacy backward-compatibility alias
        f.write("#define FC_WEIGHT (FC_WEIGHTS[4])\n\n")

        # Early exit thresholds and DWT compute costs
        f.write("const float EXIT_THRESHOLDS[5] = {0.90f, 0.90f, 0.90f, 0.90f, 0.50f};\n")
        f.write("const float LEVEL_COMPUTE_COSTS[5] = {0.52f, 0.78f, 0.91f, 0.97f, 1.00f};\n\n")

        # Mechanism 1 population baseline priors for Online Normalizer
        f.write("const float NORM_MEAN_PRIOR[5][4] = {\n")
        for row in norm_mean:
            f.write("  {" + ", ".join(f"{v:.8f}f" for v in row) + "},\n")
        f.write("};\n\n")

        f.write("const float NORM_STD_PRIOR[5][4] = {\n")
        for row in norm_std:
            f.write("  {" + ", ".join(f"{v:.8f}f" for v in row) + "},\n")
        f.write("};\n\n")

        f.write("const float DEFAULT_ALPHA = 0.02f;\n")
        f.write("const int   DEFAULT_WARMUP_WINDOWS = 60;\n")

    print(f"Exported multi-head fastgrnn_weights.h (1,548 parameters, ~6.2 KB Flash)")

    # 2. Export benchmark_windows.h
    X_seq_raw = np.load("data_pipeline/features_out/X_seq_raw.npy")
    X_seq = np.load("data_pipeline/features_out/X_seq.npy")
    y = np.load("data_pipeline/features_out/y.npy")

    normal_idx = np.where(y == 0)[0][:3]
    seizure_idx = np.where(y == 1)[0][:3]

    with open(os.path.join(out_dir, "benchmark_windows.h"), "w") as f:
        f.write("// Clinical EEG benchmark test windows (CHB-MIT Patient 1)\n")
        f.write("// Features ordered finest-first (Band 0 = 64-128Hz Level 1 Detail)\n")
        f.write("#pragma once\n\n")
        f.write("struct BenchmarkWindow {\n  const char* label;\n  int true_class;\n  float energy;\n  float raw_features[5][4];\n  float features[5][4];\n};\n\n")
        f.write("const BenchmarkWindow BENCHMARK_SAMPLES[6] = {\n")

        for idx in normal_idx:
            f.write(f'  {{"Normal_EEG_Window_{idx}", 0, 84.5f, {{\n')
            for row in X_seq_raw[idx]:
                f.write("    {" + ", ".join(f"{v:.6e}f" for v in row) + "},\n")
            f.write("  }, {\n")
            for row in X_seq[idx]:
                f.write("    {" + ", ".join(f"{v:.6f}f" for v in row) + "},\n")
            f.write("  }},\n")

        for idx in seizure_idx:
            f.write(f'  {{"Ictal_Seizure_Window_{idx}", 1, 492.3f, {{\n')
            for row in X_seq_raw[idx]:
                f.write("    {" + ", ".join(f"{v:.6e}f" for v in row) + "},\n")
            f.write("  }, {\n")
            for row in X_seq[idx]:
                f.write("    {" + ", ".join(f"{v:.6f}f" for v in row) + "},\n")
            f.write("  }},\n")

        f.write("};\n")

    print("Exported benchmark_windows.h (3 normal, 3 seizure samples with raw & normalized features)")

if __name__ == "__main__":
    export()
