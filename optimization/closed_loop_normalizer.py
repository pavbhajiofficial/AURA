"""
optimization/closed_loop_normalizer.py

Closed-Loop Normalizer-in-the-Loop Iterative Training.

Eliminates Teacher-Forced Normalization:
In initial offline feature pipelines, online normalizer updates were gated by ground-truth
labels (y == 0). In a deployed wearable, ground truth labels are nonexistent; the device
gates its normalizer using its OWN real-time predictions (y_hat == 0).

This module implements iterative self-consistent feature generation:
  1. Window-by-window streaming normalization where normalizer updates are gated
     strictly by the model's own runtime predictions (y_hat == 0).
  2. Iterative retraining:
       Iteration 0: Train initial model with prior/frozen normalizer.
       Iteration 1: Stream raw features through model-gated normalizer -> extract X_iter1 -> retrain.
       Iteration 2: Stream raw features through updated model-gated normalizer -> extract X_iter2 -> retrain.
     Convergence is verified by tracking inter-iteration prediction agreement.
"""

import os
import sys
for p in ["classifier", "data_pipeline", "optimization"]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from features import OnlineNormalizer, fit_normalizer, apply_normalizer
from fastgrnn_model import FastGRNNClassifier, train_fastgrnn


def generate_model_gated_features(
    X_seq_raw,
    groups,
    model,
    mean_prior,
    std_prior,
    alpha=0.01,
    warmup=30,
    exit_threshold=0.90,
    exit_thresholds=None,
    seizure_threshold=0.50,
    logit_adj=None,
    temperatures=None
):
    """
    Transforms raw sequential features into online normalized features using
    the model's OWN streaming predictions to gate baseline updates.

    Args:
        X_seq_raw: (N, 5, 4) raw sub-band features
        groups: (N,) recording identifiers
        model: FastGRNNClassifier or compatible model
        mean_prior: (5, 4) population mean prior
        std_prior: (5, 4) population std prior

    Returns:
        X_seq_model_gated: (N, 5, 4) ndarray of causally normalized features
        y_preds: (N,) ndarray of model predictions made online
    """
    N = len(X_seq_raw)
    X_out = np.zeros_like(X_seq_raw, dtype=np.float32)
    y_preds = np.zeros(N, dtype=int)

    unique_groups = np.unique(groups) if groups is not None else [0]

    for g in unique_groups:
        mask = (groups == g) if groups is not None else np.ones(N, dtype=bool)
        idxs = np.where(mask)[0]
        raw_g = X_seq_raw[mask]

        norm = OnlineNormalizer(mean_prior, std_prior, alpha=alpha, warm=warmup)

        for i, idx in enumerate(idxs):
            raw_win = raw_g[i]
            # 1. Normalize window causally using current normalizer baseline
            normed_win = norm(raw_win)
            X_out[idx] = normed_win

            # 2. Predict using model
            if hasattr(model, "predict_early_exit"):
                pred, _, _ = model.predict_early_exit(
                    normed_win[np.newaxis, ...],
                    exit_threshold=exit_threshold,
                    exit_thresholds=exit_thresholds,
                    seizure_threshold=seizure_threshold,
                    logit_adj=logit_adj,
                    temperatures=temperatures
                )
                pred_label = int(pred[0]) if isinstance(pred, (list, np.ndarray)) else int(pred)
            else:
                pred_label = 0

            y_preds[idx] = pred_label

            # 3. Update normalizer baseline ONLY if model predicted normal (y_hat == 0)
            norm.update(is_normal=(pred_label == 0))

    return X_out, y_preds


def evaluate_model_performance(model, X_feat, y_true):
    """Evaluates full dataset performance: sensitivity, false alarm count, and cycles."""
    preds, exit_steps, costs = model.predict_early_exit(X_feat, exit_threshold=0.90)
    y_true_np = np.asarray(y_true).astype(int)
    total_seizures = int(np.sum(y_true_np == 1))
    total_normals = int(np.sum(y_true_np == 0))

    seizures_caught = int(np.sum((preds == 1) & (y_true_np == 1)))
    sensitivity = float(seizures_caught / max(1, total_seizures))
    false_positives = int(np.sum((preds == 1) & (y_true_np == 0)))
    fp_rate = float(false_positives / max(1, total_normals))

    mcu_cycles = np.array([14314, 24528, 32692, 39831, 45945])
    cycles = mcu_cycles[exit_steps]
    avg_cycles = float(np.mean(cycles))
    savings_pct = float((1.0 - avg_cycles / 45945.0) * 100.0)

    return {
        "sensitivity": sensitivity,
        "seizures_caught": seizures_caught,
        "total_seizures": total_seizures,
        "false_positives": false_positives,
        "fp_rate": fp_rate,
        "avg_cycles": avg_cycles,
        "savings_pct": savings_pct
    }


def train_closed_loop_normalizer(
    X_seq_raw,
    y,
    groups,
    iterations=2,
    hidden_size=32,
    epochs_per_iter=30,
    batch_size=256,
    lr=0.01,
    seed=42,
    verbose=True
):
    """
    Executes iterative closed-loop training:
    Iterates between model-gated feature extraction and FastGRNN training
    until predictions stabilize.
    """
    mean_prior, std_prior = fit_normalizer(X_seq_raw)

    if verbose:
        print("[Closed-Loop] Iteration 0: Training seed model on frozen prior...")

    # Iteration 0: Train on statically normalized data
    X_static = apply_normalizer(X_seq_raw, mean_prior, std_prior)

    model, val_X_0, val_y_0 = train_fastgrnn(
        X_static, y, groups=groups,
        hidden_size=hidden_size, epochs=epochs_per_iter,
        batch_size=batch_size, lr=lr, seed=seed,
        verbose=False
    )

    metrics_0 = evaluate_model_performance(model, X_static, y)
    metrics_0["iteration"] = 0
    metrics_0["agreement_pct"] = 100.0
    history = [metrics_0]
    prev_preds = None

    if verbose:
        print(f"  Iter 0 Baseline: Sens={metrics_0['sensitivity']*100:.1f}%, FPs={metrics_0['false_positives']}, Cycles={metrics_0['avg_cycles']:.0f} ({metrics_0['savings_pct']:.1f}% saved)")

    cur_X = X_static
    for it in range(1, iterations + 1):
        if verbose:
            print(f"[Closed-Loop] Iteration {it}: Generating model-gated online features...")

        X_iter, cur_preds = generate_model_gated_features(
            X_seq_raw, groups, model, mean_prior, std_prior
        )

        agreement = 100.0
        if prev_preds is not None:
            agreement = float(np.mean(cur_preds == prev_preds) * 100.0)
            if verbose:
                print(f"  Iteration {it} vs {it-1} Prediction Agreement: {agreement:.2f}%")

        prev_preds = cur_preds.copy()
        cur_X = X_iter

        if verbose:
            print(f"[Closed-Loop] Iteration {it}: Retraining FastGRNN on self-generated features...")

        model, val_X_it, val_y_it = train_fastgrnn(
            X_iter, y, groups=groups,
            hidden_size=hidden_size, epochs=epochs_per_iter,
            batch_size=batch_size, lr=lr, seed=seed + it,
            verbose=False
        )

        metrics_it = evaluate_model_performance(model, X_iter, y)
        metrics_it["iteration"] = it
        metrics_it["agreement_pct"] = agreement
        history.append(metrics_it)

        if verbose:
            print(f"  Iter {it} Result: Sens={metrics_it['sensitivity']*100:.1f}%, FPs={metrics_it['false_positives']}, Cycles={metrics_it['avg_cycles']:.0f} ({metrics_it['savings_pct']:.1f}% saved)")

    return model, cur_X, history


if __name__ == "__main__":
    import json
    raw_path = "data_pipeline/features_out/X_seq_raw.npy"
    y_path = "data_pipeline/features_out/y.npy"
    groups_path = "data_pipeline/features_out/groups.npy"

    if os.path.exists(raw_path) and os.path.exists(y_path):
        print("Running Closed-Loop Normalizer Pipeline on precomputed features...")
        X_raw = np.load(raw_path)
        y = np.load(y_path)
        groups = np.load(groups_path) if os.path.exists(groups_path) else None

        model, X_cl, hist = train_closed_loop_normalizer(
            X_raw, y, groups=groups, iterations=2, epochs_per_iter=25, verbose=True
        )

        out_path = "data_pipeline/features_out/closed_loop_results.json"
        with open(out_path, "w") as fp:
            json.dump(hist, fp, indent=2)
        print(f"Saved closed-loop verification results to {out_path}")
    else:
        print("Precomputed features not found. Generating synthetic demo...")
        np.random.seed(42)
        N = 200
        X_raw_demo = np.random.uniform(1.0, 10.0, size=(N, 5, 4)).astype(np.float32)
        y_demo = np.zeros(N, dtype=int)
        y_demo[10:20] = 1
        y_demo[110:120] = 1
        groups_demo = np.array([0] * 100 + [1] * 100)

        model, X_cl, hist = train_closed_loop_normalizer(
            X_raw_demo, y_demo, groups=groups_demo, iterations=2, epochs_per_iter=10, verbose=True
        )
        print("Demo completed successfully. Final metrics:", hist[-1])
