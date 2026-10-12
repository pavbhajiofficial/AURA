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

import numpy as np
import torch

from fastgrnn_model import train_fastgrnn
from evaluation import evaluate
from ablation_table import log_result


def leave_one_patient_out(patient_data, hidden_size=32, epochs=20, device=None):
    """
    patient_data: {patient_id: (X, y)} from multi_patient.py
    Returns {patient_id: metrics} for each held-out result.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing LOPO validation on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    patient_ids = list(patient_data.keys())
    results = {}

    for held_out in patient_ids:
        print(f"\n=== Holding out {held_out} ===")

        train_X = np.concatenate([patient_data[p][0] for p in patient_ids if p != held_out])
        train_y = np.concatenate([patient_data[p][1] for p in patient_ids if p != held_out])
        test_X, test_y = patient_data[held_out]

        if train_y.sum() < 2 or len(np.unique(train_y)) < 2:
            print(f"Skipping {held_out}: not enough seizure examples in the remaining training data")
            continue

        model, _, _ = train_fastgrnn(train_X, train_y, hidden_size=hidden_size, epochs=epochs, device=device)

        with torch.no_grad():
            preds = model(torch.tensor(test_X, dtype=torch.float32, device=device)).argmax(dim=1).cpu().numpy()

        metrics = evaluate(test_y, preds, model_name=f"LOPO held-out: {held_out}")
        results[held_out] = metrics

        log_result(
            configuration=f"FastGRNN, patient-independent (held out {held_out})",
            accuracy=metrics["accuracy"],
            sensitivity=metrics["sensitivity"],
            params=sum(p.numel() for p in model.parameters()),
            macs_estimate="N/A",
            notes="Leave-one-patient-out validation",
        )

    if results:
        avg_acc = np.mean([r["accuracy"] for r in results.values()])
        avg_sens = np.mean([r["sensitivity"] for r in results.values()])
        print(f"\n=== LOPO summary across {len(results)} patients ===")
        print(f"Average accuracy: {avg_acc:.3f}")
        print(f"Average sensitivity: {avg_sens:.3f}")
        log_result(
            configuration="FastGRNN, patient-independent (LOPO average)",
            accuracy=avg_acc,
            sensitivity=avg_sens,
            params="N/A",
            macs_estimate="N/A",
            notes=f"Averaged across {len(results)} held-out patients",
        )

    return results


if __name__ == "__main__":
    patient_data = np.load(
        "data_pipeline/features_out/multi_patient_data.npy", allow_pickle=True
    ).item()

    if len(patient_data) < 2:
        print("Need at least 2 patients for leave-one-patient-out validation.")
        print("Run data_pipeline/multi_patient.py on more than one patient folder first.")
    else:
        leave_one_patient_out(patient_data)
