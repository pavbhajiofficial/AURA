"""
run_pipeline.py

Runs the September pipeline end to end, in order, logging every stage to
the ablation table. Run data_pipeline/windowing.py FIRST to produce
features_out/*.npy for at least one patient file, then run this.

    cd seizure-detection
    python data_pipeline/windowing.py
    python run_pipeline.py
"""

import sys
sys.path.append("data_pipeline")
sys.path.append("classifier")
sys.path.append("optimization")

import os
import numpy as np
import torch


from baseline import train_baseline
from rnn_model import train_rnn
from fastgrnn_model import train_fastgrnn
from evaluation import evaluate
from ablation_table import log_result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing pipeline on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # --- Stage 1: baseline (flat features, Random Forest) ---
    X_flat = np.load("data_pipeline/features_out/X_flat.npy")
    y = np.load("data_pipeline/features_out/y.npy")

    clf, X_test_flat, y_test_flat = train_baseline(X_flat, y)
    y_pred = clf.predict(X_test_flat)
    metrics = evaluate(y_test_flat, y_pred, model_name="DWT + Random Forest")
    log_result("DWT + Random Forest", metrics["accuracy"], metrics["sensitivity"],
               params="N/A", macs_estimate="N/A", notes="Week 1 baseline")

    # --- Stage 2: basic RNN (sequential features) ---
    X_seq = np.load("data_pipeline/features_out/X_seq.npy")

    rnn_model, X_test_seq, y_test_seq = train_rnn(X_seq, y, device=device)
    with torch.no_grad():
        rnn_preds = rnn_model(torch.tensor(X_test_seq, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    metrics = evaluate(y_test_seq, rnn_preds, model_name="DWT + LSTM")
    rnn_params = sum(p.numel() for p in rnn_model.parameters())
    log_result("DWT + LSTM", metrics["accuracy"], metrics["sensitivity"],
               params=rnn_params, macs_estimate="N/A", notes="Week 2 basic RNN")

    # --- Stage 3: FastGRNN (lightweight, causal) ---
    groups = np.load("data_pipeline/features_out/groups.npy") if os.path.exists("data_pipeline/features_out/groups.npy") else None
    fg_model, X_test_fg, y_test_fg = train_fastgrnn(X_seq, y, groups=groups, device=device)
    with torch.no_grad():
        fg_preds = fg_model(torch.tensor(X_test_fg, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()
    metrics = evaluate(y_test_fg, fg_preds, model_name="DWT + FastGRNN")
    fg_params = sum(p.numel() for p in fg_model.parameters())
    log_result("DWT + FastGRNN", metrics["accuracy"], metrics["sensitivity"],
               params=fg_params, macs_estimate="N/A", notes="Week 2/3 lightweight classifier")


    print("\nStages 1-3 done. See optimization/ablation_results.csv for the running table.")
    print("Run optimization/gwo_tuning.py separately (it's slower, does many training runs)")
    print("once you're happy with the FastGRNN shape above.")


if __name__ == "__main__":
    main()
