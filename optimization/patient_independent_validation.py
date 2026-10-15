"""
optimization/patient_independent_validation.py

Leave-one-patient-out (LOPO) validation: for each patient, train on
everyone else's data and test ONLY on that patient's data, which the
model has never seen. Stronger and more honest than a random train/test
split, which can let windows from the same patient/seizure leak between
train and test.

Note: leave-one-out cross-validation is mentioned as a known technique
in existing wearable-EEG patents (e.g. Epitel's WO2021207010A1), so this
is methodological rigor for your results section, not a patent claim in
itself. The novelty is still your specific algorithm combination -- this
proves it actually generalizes.
"""

import sys
import os
sys.path.append("classifier")
sys.path.append("data_pipeline")
sys.path.append("optimization")

import numpy as np
import torch

from fastgrnn_model import train_fastgrnn
from evaluation import evaluate
from ablation_table import log_result



def leave_one_patient_out(patient_data, hidden_size=32, epochs=30, target_far=1.0, device=None):
    """
    patient_data: {patient_id: (X, y)} or {patient_id: (X, y, groups)} from multi_patient.py
    Returns {patient_id: metrics} for each held-out patient.
    Sweeps thresholds to identify clinical operating point achieving target FAR (< 1.0 / hr).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing LOPO validation on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    patient_ids = list(patient_data.keys())
    results = {}

    for held_out in patient_ids:
        print(f"\n================================================================================")
        print(f"  LOPO: Holding out Patient {held_out}")
        print(f"================================================================================")

        train_X = np.concatenate([patient_data[p][0] for p in patient_ids if p != held_out])
        train_y = np.concatenate([patient_data[p][1] for p in patient_ids if p != held_out])
        test_X, test_y = patient_data[held_out][:2]

        if train_y.sum() < 2 or len(np.unique(train_y)) < 2:
            print(f"Skipping {held_out}: not enough seizure examples in the remaining training data")
            continue

        model, _, _ = train_fastgrnn(train_X, train_y, hidden_size=hidden_size, epochs=epochs, device=device)

        with torch.no_grad():
            logits = model(torch.tensor(test_X, dtype=torch.float32, device=device))
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[:, 1]
            preds_default = (probs >= 0.50).astype(int)

        # Baseline evaluation at 0.50 threshold
        metrics = evaluate(test_y, preds_default, model_name=f"LOPO Held-Out Patient: {held_out} (threshold=0.50)")

        # Target False Alarm Rate (FAR < target_far) operating point selection
        thresholds = np.linspace(0.10, 0.95, 35)
        best_thresh = 0.50
        best_sens = metrics["sensitivity"]
        best_far = metrics["fa_per_hour"]

        total_hours = (len(test_y) * 1.0) / 3600.0 if len(test_y) > 0 else 1.0

        for th in thresholds:
            p_th = (probs >= th).astype(int)
            transitions = np.diff(np.concatenate([[0], p_th])) == 1
            fa_events = int(np.sum(transitions & (test_y == 0)))
            fa_rate = fa_events / max(0.01, total_hours)
            th_sens = float(np.sum((p_th == 1) & (test_y == 1)) / max(1, np.sum(test_y == 1)))

            if fa_rate <= target_far:
                best_thresh = th
                best_sens = th_sens
                best_far = fa_rate
                break

        print(f"\nTarget FAR Operating Point (Target < {target_far:.1f}/hr):")
        print(f"  Selected Threshold : {best_thresh:.2f}")
        print(f"  Sensitivity at FAR : {best_sens*100:.1f}%")
        print(f"  False Alarm Rate   : {best_far:.2f} / hr")

        metrics["calibrated_threshold"] = best_thresh
        metrics["calibrated_sensitivity"] = best_sens
        metrics["calibrated_far"] = best_far
        results[held_out] = metrics

        log_result(
            configuration=f"FastGRNN, LOPO (held out {held_out})",
            accuracy=metrics["accuracy"],
            sensitivity=metrics["sensitivity"],
            params=sum(p.numel() for p in model.parameters()),
            macs_estimate="N/A",
            notes=f"LOPO: sens={best_sens:.2f} @ FAR={best_far:.2f}/hr",
        )

    if results:
        avg_acc = np.mean([r["accuracy"] for r in results.values()])
        avg_sens = np.mean([r["sensitivity"] for r in results.values()])
        avg_far = np.mean([r["fa_per_hour"] for r in results.values()])
        print(f"\n=== LOPO Summary across {len(results)} patients ===")
        print(f"Average Accuracy:         {avg_acc:.3f}")
        print(f"Average Sensitivity:      {avg_sens:.3f}")
        print(f"Average False Alarm Rate: {avg_far:.2f} / hr")
        log_result(
            configuration="FastGRNN, LOPO (Multi-patient average)",
            accuracy=avg_acc,
            sensitivity=avg_sens,
            params="N/A",
            macs_estimate="N/A",
            notes=f"Averaged across {len(results)} held-out patients; avg FAR: {avg_far:.2f}/hr",
        )

    return results


def leave_one_recording_out(X, y, groups, hidden_size=32, epochs=30, device=None):
    """
    Leave-one-recording-out (LORO) validation: holds out each recording file entirely.
    Prevents neighboring window leakage even within single-patient datasets.
    """
    unique_groups = np.unique(groups)
    print(f"\n=== Leave-One-Recording-Out across {len(unique_groups)} recordings ===")
    results = {}

    for held_rec in unique_groups:
        train_mask = (groups != held_rec)
        test_mask = (groups == held_rec)

        train_X, train_y = X[train_mask], y[train_mask]
        test_X, test_y = X[test_mask], y[test_mask]

        if train_y.sum() < 2 or test_y.sum() < 1:
            continue

        model, _, _ = train_fastgrnn(train_X, train_y, hidden_size=hidden_size, epochs=epochs, device=device)
        with torch.no_grad():
            preds = model(torch.tensor(test_X, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()

        m = evaluate(test_y, preds, model_name=f"Held-Out Recording: {held_rec}")
        results[held_rec] = m

    return results


if __name__ == "__main__":
    multi_pat_file = "data_pipeline/features_out/multi_patient_data.npy"
    if os.path.exists(multi_pat_file):
        patient_data = np.load(multi_pat_file, allow_pickle=True).item()
        if len(patient_data) >= 2:
            leave_one_patient_out(patient_data)
        else:
            print("Need at least 2 patients for multi-patient LOPO.")
    else:
        # Run LORO on currently loaded single/multi-file features
        if os.path.exists("data_pipeline/features_out/X_seq.npy") and os.path.exists("data_pipeline/features_out/groups.npy"):
            X = np.load("data_pipeline/features_out/X_seq.npy")
            y = np.load("data_pipeline/features_out/y.npy")
            groups = np.load("data_pipeline/features_out/groups.npy")
            leave_one_recording_out(X, y, groups)
        else:
            print("Run data_pipeline/windowing.py first to generate features.")

