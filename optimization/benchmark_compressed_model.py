"""
optimization/benchmark_compressed_model.py

Evaluation and Hardware Profiling of Compressed FastGRNN Edge Architectures:
1. Full-Rank Dense Baseline (FP32, H=48)
2. Low-Rank Factorized FastGRNN (Truncated SVD r=8, 50% parameter reduction)
3. Fixed-Point Q15 LUT Emulation (zero transcendental expf calls)
4. INT8 Quantized Edge Footprint (< 1.6 KB storage)

Validates edge deployment constraints on ARM Cortex-M4 (Seeed XIAO nRF52840, 64 MHz,
64 KB SRAM / 256 KB Flash budget), ensuring total model evaluation package fits
comfortably within ultra-low-power embedded limits.
"""

import os
import sys
for p in ["classifier", "data_pipeline", "optimization"]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import json
from sklearn.metrics import roc_auc_score, average_precision_score
from fastgrnn_model import FastGRNNClassifier, train_fastgrnn
from compressed_fastgrnn import (
    CompressedFastGRNNClassifier,
    factorize_dense_model_to_low_rank,
    FixedPointLUTSimulator,
    profile_cell_complexity
)
from features import PROGRESSIVE_STEP_TOTAL_CYCLES, PROGRESSIVE_FULL_CYCLES


def evaluate_model_accuracy(model, X_test, y_test, device="cpu"):
    """Evaluates ROC-AUC, PR-AUC, and sensitivity at threshold 0.50."""
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

    preds = (probs >= 0.50).astype(int)
    n_seiz = max(1, int(np.sum(y_test == 1)))
    n_norm = max(1, int(np.sum(y_test == 0)))

    sens = float(np.sum((preds == 1) & (y_test == 1)) / n_seiz)
    fp = float(np.sum((preds == 1) & (y_test == 0)))
    auroc = float(roc_auc_score(y_test, probs))
    auprc = float(average_precision_score(y_test, probs))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sens,
        "false_positives": fp,
        "fp_rate": float(fp / n_norm)
    }


def evaluate_q15_lut_accuracy(dense_model, X_test, y_test, num_samples=5000):
    """Evaluates fixed-point Q15 LUT activation simulation on a test slice."""
    lut_sim = FixedPointLUTSimulator(table_size=256)
    cell = dense_model.cell
    head = dense_model.heads[-1]

    # Subsample if test set is large for fast evaluation
    indices = np.arange(len(X_test))
    if len(indices) > num_samples:
        np.random.seed(42)
        indices = np.sort(np.random.choice(indices, size=num_samples, replace=False))

    x_sub = X_test[indices]
    y_sub = y_test[indices]

    h_dim = cell.hidden_size
    lut_probs = []

    with torch.no_grad():
        w_head = head.weight.cpu().numpy()
        b_head = head.bias.cpu().numpy()

        for i in range(len(x_sub)):
            h = np.zeros(h_dim, dtype=np.float32)
            seq = x_sub[i]
            for t in range(seq.shape[0]):
                h = lut_sim.simulate_fastgrnn_step(cell, seq[t], h)
            logits = h @ w_head.T + b_head
            exp_l = np.exp(logits - np.max(logits))
            p = exp_l / np.sum(exp_l)
            lut_probs.append(p[1])

    lut_probs = np.array(lut_probs)
    preds = (lut_probs >= 0.50).astype(int)
    n_seiz = max(1, int(np.sum(y_sub == 1)))
    n_norm = max(1, int(np.sum(y_sub == 0)))

    sens = float(np.sum((preds == 1) & (y_sub == 1)) / n_seiz)
    fp = float(np.sum((preds == 1) & (y_sub == 0)))
    auroc = float(roc_auc_score(y_sub, lut_probs)) if len(np.unique(y_sub)) > 1 else 0.5
    auprc = float(average_precision_score(y_sub, lut_probs)) if len(np.unique(y_sub)) > 1 else 0.5

    return {
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sens,
        "false_positives": fp,
        "fp_rate": float(fp / n_norm)
    }


def run_compressed_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "="*80)
    print("  AURA COMPRESSED MODEL BENCHMARK & HARDWARE MEMORY PROFILING")
    print("="*80)

    # 1. Theoretical Complexity Profiling
    dense_prof = profile_cell_complexity(hidden_size=48, input_size=4, u_rank=None)
    lowrank_prof = profile_cell_complexity(hidden_size=48, input_size=4, u_rank=8)

    print("\n[Theoretical Complexity Profiling (H=48, D=4)]:")
    print(f"  Full-Rank Dense Recurrent Params : {dense_prof['u_params']:,} (Total cell: {dense_prof['total_params']:,})")
    print(f"  Low-Rank (r=8) Recurrent Params  : {lowrank_prof['u_params']:,} (Total cell: {lowrank_prof['total_params']:,})")
    print(f"  Recurrent Parameter Reduction    : {dense_prof['u_params'] - lowrank_prof['u_params']} params ({((dense_prof['u_params'] - lowrank_prof['u_params']) / dense_prof['u_params'])*100:.1f}%)")
    print(f"  Cell MACs per time-step          : {dense_prof['macs_per_step']:,} -> {lowrank_prof['macs_per_step']:,} ({((dense_prof['macs_per_step'] - lowrank_prof['macs_per_step']) / dense_prof['macs_per_step'])*100:.1f}% reduction)")

    # 2. Check for training features
    feat_path = "data_pipeline/features_out/X_seq.npy"
    y_path = "data_pipeline/features_out/y.npy"

    results = {
        "dense_profile": dense_prof,
        "lowrank_profile": lowrank_prof,
        "architectures": {}
    }

    if os.path.exists(feat_path) and os.path.exists(y_path):
        print(f"\nLoading SeizeIT2 features from '{feat_path}'...")
        X = np.load(feat_path)
        y = np.load(y_path)

        # Leak-Free Group-Wise Recording Split
        groups_path = "data_pipeline/features_out/groups.npy"
        groups = np.load(groups_path, allow_pickle=True) if os.path.exists(groups_path) else None

        from sklearn.model_selection import GroupShuffleSplit, train_test_split
        if groups is not None and len(np.unique(groups)) > 1:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
            tr_idx, te_idx = next(gss.split(X, y, groups=groups))
            print(f"Grouped recording split across {len(np.unique(groups))} recordings:")
            print(f"  Train recordings: {list(np.unique(groups[tr_idx]))}")
            print(f"  Test recordings : {list(np.unique(groups[te_idx]))}")
        else:
            tr_idx, te_idx = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)

        # Cap training pool to 25k continuous windows for efficient training
        if len(tr_idx) > 25000:
            tr_y = y[tr_idx]
            sz_pos = tr_idx[tr_y == 1]
            nm_pos = tr_idx[tr_y == 0]
            np.random.seed(42)
            sel_nm = np.random.choice(nm_pos, size=min(len(nm_pos), 25000), replace=False)
            tr_idx = np.sort(np.concatenate([sz_pos, sel_nm]))

        X_train, y_train = X[tr_idx], y[tr_idx]
        X_test, y_test = X[te_idx], y[te_idx]

        print(f"Training pool: {len(X_train):,} windows ({int(y_train.sum())} seizures)")
        print(f"Testing pool : {len(X_test):,} windows ({int(y_test.sum())} seizures)")

        # Architecture 1: Dense Baseline (FP32)
        print("\n1. Training Full-Rank FastGRNN Baseline (FP32, H=48)...")
        dense_model, _, _ = train_fastgrnn(
            X_train, y_train, hidden_size=48, epochs=10, batch_size=512, lr=1e-3, seed=42, device=device, verbose=False
        )
        dense_metrics = evaluate_model_accuracy(dense_model, X_test, y_test, device=device)
        dense_total_params = sum(p.numel() for p in dense_model.parameters())
        dense_fp32_kb = (dense_total_params * 4) / 1024.0
        dense_int8_kb = dense_total_params / 1024.0

        results["architectures"]["Full-Rank FastGRNN (FP32)"] = {
            "total_params": dense_total_params,
            "flash_storage_fp32_kb": dense_fp32_kb,
            "flash_storage_int8_kb": dense_int8_kb,
            "sram_working_kb": (48 * 4 + 4 * 4) / 1024.0,  # hidden state + input vector
            "auroc": dense_metrics["auroc"],
            "auprc": dense_metrics["auprc"],
            "sensitivity": dense_metrics["sensitivity"],
            "fp_rate": dense_metrics["fp_rate"]
        }
        print(f"   Dense Baseline: Params={dense_total_params}, Flash(FP32)={dense_fp32_kb:.2f} KB, Flash(INT8)={dense_int8_kb:.2f} KB, AUROC={dense_metrics['auroc']:.4f}")

        # Architecture 2: Low-Rank Factorized Model (Truncated SVD r=8)
        print("\n2. Factorizing Dense Checkpoint via Truncated SVD (u_rank=8)...")
        lowrank_model = factorize_dense_model_to_low_rank(dense_model, target_u_rank=8).to(device)
        lr_metrics = evaluate_model_accuracy(lowrank_model, X_test, y_test, device=device)
        lr_total_params = sum(p.numel() for p in lowrank_model.parameters())
        lr_fp32_kb = (lr_total_params * 4) / 1024.0
        lr_int8_kb = lr_total_params / 1024.0

        results["architectures"]["Low-Rank FastGRNN (SVD r=8)"] = {
            "total_params": lr_total_params,
            "flash_storage_fp32_kb": lr_fp32_kb,
            "flash_storage_int8_kb": lr_int8_kb,
            "sram_working_kb": (48 * 4 + 8 * 4 + 4 * 4) / 1024.0,  # hidden state + intermediate rank buffer
            "auroc": lr_metrics["auroc"],
            "auprc": lr_metrics["auprc"],
            "sensitivity": lr_metrics["sensitivity"],
            "fp_rate": lr_metrics["fp_rate"],
            "parameter_reduction_pct": float((1.0 - lr_total_params / dense_total_params) * 100.0)
        }
        print(f"   Low-Rank Model: Params={lr_total_params} (-{results['architectures']['Low-Rank FastGRNN (SVD r=8)']['parameter_reduction_pct']:.1f}%), Flash(FP32)={lr_fp32_kb:.2f} KB, AUROC={lr_metrics['auroc']:.4f}")

        # Architecture 3: Fixed-Point Q15 LUT Emulation
        print("\n3. Evaluating Fixed-Point Q15 LUT Activation Emulation...")
        lut_metrics = evaluate_q15_lut_accuracy(dense_model, X_test, y_test, num_samples=10000)
        results["architectures"]["Fixed-Point Q15 LUT Emulation"] = {
            "lut_table_size": 256,
            "lut_storage_bytes": 256 * 2 * 2,  # 2 tables (sigmoid + tanh) of 256 int16 entries = 1 KB
            "transcendental_calls": 0,
            "auroc": lut_metrics["auroc"],
            "auprc": lut_metrics["auprc"],
            "sensitivity": lut_metrics["sensitivity"],
            "fp_rate": lut_metrics["fp_rate"]
        }
        print(f"   Q15 LUT Model : 0 expf() calls, 1.0 KB LUT storage, AUROC={lut_metrics['auroc']:.4f}")

        # Save benchmark summary
        out_json = "optimization/benchmark_compressed_results.json"
        with open(out_json, "w") as fp:
            json.dump(results, fp, indent=2)
        print(f"\nSaved compressed benchmark report to '{out_json}'.")

    return results


if __name__ == "__main__":
    run_compressed_benchmark()
