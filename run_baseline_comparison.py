"""
run_baseline_comparison.py

Trains the plain DWT + LSTM baseline and the DWT + FastGRNN model
back-to-back, on the IDENTICAL train/test split -- so any difference in
accuracy, parameter count, or (in October) hardware numbers is
attributable to the architecture change itself, not to a lucky/unlucky
random split. This is what makes the comparison "controlled" rather than
just two separately-run experiments.

Run after data_pipeline/windowing.py has produced X_seq.npy and y.npy.
"""

import sys
sys.path.append("data_pipeline")
sys.path.append("classifier")
sys.path.append("optimization")

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from rnn_model import SimpleRNN
from training_utils import balanced_class_weights
from fastgrnn_model import FastGRNNClassifier
from evaluation import evaluate
from ablation_table import log_result


def train_model(model, X_train, y_train, epochs=200, lr=0.01, seed=0, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_class_weights(y_train, device=device))
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = loss_fn(out, y_train_t)
        loss.backward()
        optimizer.step()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing baseline comparison on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X = np.load("data_pipeline/features_out/X_seq.npy")
    y = np.load("data_pipeline/features_out/y.npy")

    # ONE split, reused for both models -- grouped by recording to prevent leakage
    groups = np.load("data_pipeline/features_out/groups.npy") if os.path.exists("data_pipeline/features_out/groups.npy") else None
    if groups is not None and len(np.unique(groups)) > 1:
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
    else:
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]


    print("=== Baseline: DWT + plain LSTM ===")
    baseline = SimpleRNN(input_size=X.shape[2], hidden_size=32)
    baseline = train_model(baseline, X_train, y_train, device=device)
    with torch.no_grad():
        base_preds = baseline(torch.tensor(X_test, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    base_metrics = evaluate(y_test, base_preds, model_name="Baseline: DWT + LSTM")
    base_params = sum(p.numel() for p in baseline.parameters())
    log_result("Controlled baseline: DWT + LSTM", base_metrics["accuracy"],
               base_metrics["sensitivity"], base_params, "N/A",
               notes="Same train/test split as FastGRNN row -- for fair comparison")

    print("\n=== Proposed: DWT + FastGRNN ===")
    proposed = FastGRNNClassifier(input_size=X.shape[2], hidden_size=32)
    proposed = train_model(proposed, X_train, y_train, device=device)
    with torch.no_grad():
        prop_preds = proposed(torch.tensor(X_test, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    prop_metrics = evaluate(y_test, prop_preds, model_name="Proposed: DWT + FastGRNN")
    prop_params = sum(p.numel() for p in proposed.parameters())
    log_result("Controlled proposed: DWT + FastGRNN", prop_metrics["accuracy"],
               prop_metrics["sensitivity"], prop_params, "N/A",
               notes="Same train/test split as LSTM row -- for fair comparison")

    print("\n=== Controlled comparison ===")
    print(f"Baseline params: {base_params}  |  Proposed params: {prop_params}")
    if base_params > 0:
        reduction = (1 - prop_params / base_params) * 100
        print(f"Parameter reduction: {reduction:.1f}%")
    print(f"Baseline accuracy: {base_metrics['accuracy']:.3f}  |  "
          f"Proposed accuracy: {prop_metrics['accuracy']:.3f}")
    print("\nBoth models are saved and ready for the SAME October quantization +")
    print("hardware benchmarking steps -- that's what turns this software-only")
    print("comparison into a real, controlled memory/latency/power comparison.")

    os.makedirs("classifier/saved_models", exist_ok=True)
    torch.save(baseline.state_dict(), "classifier/saved_models/controlled_baseline_lstm.pt")
    torch.save(proposed.state_dict(), "classifier/saved_models/controlled_proposed_fastgrnn.pt")


if __name__ == "__main__":
    main()
