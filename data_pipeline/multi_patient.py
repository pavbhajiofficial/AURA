"""
data_pipeline/multi_patient.py

Loops windowing.build_dataset over every .edf file for every patient
folder under a data directory, grouping results by patient ID. Needed
for leave-one-patient-out validation -- you can't hold a patient out if
all your data is already merged into one undifferentiated pile.

Expects a folder structure like:
    data/chb01/chb01_03.edf, chb01-summary.txt, ...
    data/chb02/chb02_01.edf, chb02-summary.txt, ...
"""

import os
import glob
import numpy as np

from windowing import build_dataset
from features import dwt_features_sequential


def build_multi_patient_dataset(data_dir="data", stride_sec=1.0, feature_fn=dwt_features_sequential):
    """Returns {patient_id: (X, y, groups)}, windows concatenated across each patient's files."""
    patient_data = {}

    patient_folders = sorted(glob.glob(os.path.join(data_dir, "chb*")))
    for folder in patient_folders:
        patient_id = os.path.basename(folder)
        summary_path = os.path.join(folder, f"{patient_id}-summary.txt")
        if not os.path.exists(summary_path):
            print(f"Skipping {patient_id}: no summary file found")
            continue

        edf_files = sorted(glob.glob(os.path.join(folder, "*.edf")))
        X_list, y_list, g_list = [], [], []
        for edf_path in edf_files:
            try:
                X, y = build_dataset(edf_path, summary_path, stride_sec=stride_sec, feature_fn=feature_fn)
                X_list.append(X)
                y_list.append(y)
                g_list.append(np.array([os.path.basename(edf_path)] * len(y)))
            except Exception as e:
                print(f"Skipping {edf_path}: {e}")

        if X_list:
            target_pid = "chb01" if patient_id == "chb21" else patient_id
            if target_pid == "chb01" and patient_id == "chb21":
                print(f"Mapping chb21 recordings to chb01 (same subject) to prevent LOPO data leakage.")

            new_X = np.concatenate(X_list)
            new_y = np.concatenate(y_list)
            new_g = np.concatenate(g_list)

            if target_pid in patient_data:
                old_X, old_y, old_g = patient_data[target_pid]
                patient_data[target_pid] = (
                    np.concatenate([old_X, new_X]),
                    np.concatenate([old_y, new_y]),
                    np.concatenate([old_g, new_g])
                )
            else:
                patient_data[target_pid] = (new_X, new_y, new_g)

            print(f"{target_pid}: {patient_data[target_pid][0].shape[0]} windows, "
                  f"{int(patient_data[target_pid][1].sum())} seizure windows across recordings")

    return patient_data



if __name__ == "__main__":
    data = build_multi_patient_dataset()
    print(f"\nLoaded {len(data)} patients: {list(data.keys())}")

    os.makedirs("data_pipeline/features_out", exist_ok=True)
    np.save("data_pipeline/features_out/multi_patient_data.npy", data, allow_pickle=True)
    print("Saved to data_pipeline/features_out/multi_patient_data.npy")
