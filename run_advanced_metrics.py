"""
run_advanced_metrics.py

Demonstrates onset latency, temporal smoothing, and confidence calibration
together on a real held-out recording, evaluated IN TIME ORDER -- unlike
accuracy/sensitivity, latency and smoothing only mean something on a
continuous timeline, not a shuffled window-level split.

Point HELD_OUT_EDF at a file NOT used to train your model (a different
patient, or a later recording from the same patient).
"""

import sys
sys.path.append("data_pipeline")
sys.path.append("classifier")
sys.path.append("optimization")

import os
import numpy as np
import torch

from windowing import build_dataset, parse_summary_file
from features import dwt_features_sequential
from fastgrnn_model import train_fastgrnn
from onset_latency import get_ordered_predictions, compute_onset_latency, summarize_latencies
from temporal_smoothing import compare_smoothing
from calibration import TemperatureScaler, expected_calibration_error
from ablation_table import log_result


WINDOW_SEC = 4
HELD_OUT_EDF = "data/chb01/chb01_04.edf"        # pick a file NOT used for training
HELD_OUT_SUMMARY = "data/chb01/chb01-summary.txt"


def main():
    # --- Train (or load) a model on your existing training data ---
    X_train = np.load("data_pipeline/features_out/X_seq.npy")
    y_train = np.load("data_pipeline/features_out/y.npy")
    model, _, _ = train_fastgrnn(X_train, y_train)

    # --- Ordered windows from a held-out file, for latency + smoothing ---
    filename = os.path.basename(HELD_OUT_EDF)
    seizure_intervals = parse_summary_file(HELD_OUT_SUMMARY, filename)
    X_held, y_held = build_dataset(
        HELD_OUT_EDF, HELD_OUT_SUMMARY, window_sec=WINDOW_SEC,
        feature_fn=dwt_features_sequential
    )

    preds = get_ordered_predictions(model, X_held)

    print("=== Onset-to-detection latency ===")
    if seizure_intervals:
        latencies = compute_onset_latency(preds, WINDOW_SEC, seizure_intervals)
        latency_summary = summarize_latencies(latencies)
        log_result(
            "FastGRNN + onset latency metric", accuracy="N/A", sensitivity="N/A",
            params="N/A", macs_estimate="N/A",
            notes=f"Median latency: {latency_summary['median_latency']} sec, "
                  f"missed: {latency_summary['n_missed']}/{latency_summary['n_seizures']}"
        )
    else:
        print("No seizures in this held-out file -- pick a different file.")

    print("\n=== Temporal smoothing (hysteresis) ===")
    smoothing_results = compare_smoothing(preds, y_held, consecutive_required=2)
    raw_far = smoothing_results["raw_false_alarm_rate"]
    smoothed_far = smoothing_results["smoothed_false_alarm_rate"]
    log_result(
        "FastGRNN + temporal smoothing", accuracy="N/A", sensitivity="N/A",
        params="N/A", macs_estimate="N/A",
        notes=f"False alarm rate {raw_far} -> {smoothed_far}"
    )

    print("\n=== Confidence calibration ===")
    # Split the held-out file in half: first half for fitting temperature,
    # second half for measuring calibration error -- keep these separate.
    split = len(X_held) // 2
    X_val, y_val = X_held[:split], y_held[:split]
    X_cal_test, y_cal_test = X_held[split:], y_held[split:]

    with torch.no_grad():
        raw_logits = model(torch.tensor(X_cal_test, dtype=torch.float32))
        raw_probs = torch.softmax(raw_logits, dim=1).numpy()
        raw_conf = raw_probs.max(axis=1)
        raw_correct = (raw_probs.argmax(axis=1) == y_cal_test).astype(float)
    ece_before = expected_calibration_error(raw_conf, raw_correct)

    scaler = TemperatureScaler(model)
    scaler.fit(X_val, y_val)

    with torch.no_grad():
        cal_logits = scaler(torch.tensor(X_cal_test, dtype=torch.float32))
        cal_probs = torch.softmax(cal_logits, dim=1).numpy()
        cal_conf = cal_probs.max(axis=1)
        cal_correct = (cal_probs.argmax(axis=1) == y_cal_test).astype(float)
    ece_after = expected_calibration_error(cal_conf, cal_correct)

    print(f"Expected Calibration Error before: {ece_before:.4f}")
    print(f"Expected Calibration Error after:  {ece_after:.4f}")
    log_result(
        "FastGRNN + temperature calibration", accuracy="N/A", sensitivity="N/A",
        params="N/A", macs_estimate="N/A",
        notes=f"ECE {ece_before:.4f} -> {ece_after:.4f}"
    )


if __name__ == "__main__":
    main()
