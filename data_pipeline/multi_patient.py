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
            patient_data[patient_id] = (
                np.concatenate(X_list),
                np.concatenate(y_list),
                np.concatenate(g_list)
            )
            print(f"{patient_id}: {patient_data[patient_id][0].shape[0]} windows, "
                  f"{int(patient_data[patient_id][1].sum())} seizure windows across {len(X_list)} recordings")

    return patient_data



if __name__ == "__main__":
    data = build_multi_patient_dataset()
    print(f"\nLoaded {len(data)} patients: {list(data.keys())}")

    os.makedirs("data_pipeline/features_out", exist_ok=True)
    np.save("data_pipeline/features_out/multi_patient_data.npy", data, allow_pickle=True)
    print("Saved to data_pipeline/features_out/multi_patient_data.npy")
