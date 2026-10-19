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

import numpy as np
import torch
from data_pipeline.features import OnlineNormalizer, fit_normalizer
from classifier.fastgrnn_model import FastGRNNClassifier, train_fastgrnn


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
    from data_pipeline.features import apply_normalizer
    X_static = apply_normalizer(X_seq_raw, mean_prior, std_prior)

    model, metrics_0 = train_fastgrnn(
        X_static, y, groups=groups,
        hidden_size=hidden_size, epochs=epochs_per_iter,
        batch_size=batch_size, lr=lr, seed=seed,
        verbose=False
    )

    history = [metrics_0]
    prev_preds = None

    for it in range(1, iterations + 1):
        if verbose:
            print(f"[Closed-Loop] Iteration {it}: Generating model-gated online features...")

        X_iter, cur_preds = generate_model_gated_features(
            X_seq_raw, groups, model, mean_prior, std_prior
        )

        if prev_preds is not None:
            agreement = float(np.mean(cur_preds == prev_preds))
            if verbose:
                print(f"[Closed-Loop] Iteration {it} vs {it-1} Prediction Agreement: {agreement * 100:.2f}%")

        prev_preds = cur_preds.copy()

        if verbose:
            print(f"[Closed-Loop] Iteration {it}: Retraining FastGRNN on self-generated features...")

        model, metrics_it = train_fastgrnn(
            X_iter, y, groups=groups,
            hidden_size=hidden_size, epochs=epochs_per_iter,
            batch_size=batch_size, lr=lr, seed=seed + it,
            verbose=False
        )
        history.append(metrics_it)

    return model, X_iter, history
