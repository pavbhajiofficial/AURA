"""
data_pipeline/multi_patient.py

Multi-patient dataset builder focused on wearable behind-the-ear (BTE) EEG.
Prioritizes SeizeIT2 (OpenNeuro ds005873) BIDS patient directories (sub-001, sub-002, ...),
preserving patient isolation and whole-recording groups for leave-one-patient-out (LOPO)
validation without data leakage.

Also retains legacy fallback to CHB-MIT proxy recordings if explicitly requested.
"""

import os
import glob
import argparse
import numpy as np

try:
    from windowing import build_dataset
    from features import dwt_features_sequential
    from seizeit2_loader import build_seizeit2_patient_dataset, generate_mock_seizeit2_dataset
except ImportError:
    from data_pipeline.windowing import build_dataset
    from data_pipeline.features import dwt_features_sequential
    from data_pipeline.seizeit2_loader import build_seizeit2_patient_dataset, generate_mock_seizeit2_dataset


def build_multi_patient_dataset(
    data_dir="data",
    stride_sec=1.0,
    feature_fn=dwt_features_sequential,
    dataset_name="seizeit2",
    channel_mode="single",
    feature_mode="sequential",
    preictal_minutes=0
):
    """
    Returns {patient_id: (X, y, groups)}, windows concatenated across each patient's files.
    Prioritizes SeizeIT2 behind-the-ear wearable recordings.
    """
    patient_data = {}

    # Check for SeizeIT2 BIDS directory layout first
    seizeit2_dir = os.path.join(data_dir, "seizeit2") if os.path.exists(os.path.join(data_dir, "seizeit2")) else data_dir
    sub_folders = sorted(glob.glob(os.path.join(seizeit2_dir, "sub-*")))

    if (dataset_name.lower() == "seizeit2" and sub_folders) or (sub_folders and dataset_name.lower() != "chbmit"):
        print(f"Loading SeizeIT2 Wearable Behind-The-Ear dataset from: {seizeit2_dir}")
        for folder in sub_folders:
            patient_id = os.path.basename(folder)
            X, y, groups = build_seizeit2_patient_dataset(
                folder,
                stride_sec=stride_sec,
                channel_mode=channel_mode,
                feature_mode=feature_mode,
                preictal_minutes=preictal_minutes
            )
            if X is not None and len(y) > 0:
                patient_data[patient_id] = (X, y, groups)
                sz_count = int(np.sum(y == 1))
                pre_count = int(np.sum(y == 2))
                pre_msg = f", {pre_count} preictal" if pre_count > 0 else ""
                print(f"  {patient_id}: {X.shape[0]} windows, {sz_count} seizure windows{pre_msg} across recordings")

        return patient_data
    elif dataset_name.lower() == "seizeit2" and not sub_folders:
        print(f"Notice: No clinical SeizeIT2 recordings found in '{seizeit2_dir}'.")
        print("  To download genuine clinical subjects from OpenNeuro ds005873, run:")
        print("    python data_pipeline/download_seizeit2.py --subjects sub-001 sub-002")
        print(f"  Falling back to real clinical CHB-MIT proxy recordings in '{data_dir}'...")

    # Legacy fallback: CHB-MIT scalp proxy recordings
    print(f"Loading legacy CHB-MIT dataset from: {data_dir}")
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
    parser = argparse.ArgumentParser(description="Multi-Patient Wearable Dataset Builder")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--dataset", type=str, default="seizeit2", choices=["seizeit2", "chbmit"], help="Target dataset")
    parser.add_argument("--channel_mode", type=str, default="single", choices=["single", "bilateral"], help="BTE channel mode")
    parser.add_argument("--preictal_minutes", type=int, default=0, help="Preictal lookback window minutes (0 for ictal detection)")
    args = parser.parse_args()

    data = build_multi_patient_dataset(
        data_dir=args.data_dir,
        dataset_name=args.dataset,
        channel_mode=args.channel_mode,
        preictal_minutes=args.preictal_minutes
    )
    print(f"\nLoaded {len(data)} patients: {list(data.keys())}")

    out_dir = "data_pipeline/features_out"
    os.makedirs(out_dir, exist_ok=True)
    # Compact float32 and unicode groups to eliminate bloat
    compact_data = {
        pid: (X.astype(np.float32), y.astype(np.int32), g.astype("<U43"))
        for pid, (X, y, g) in data.items()
    }
    out_file = os.path.join(out_dir, "multi_patient_data.npy")
    np.save(out_file, compact_data, allow_pickle=True)
    print(f"Saved compact multi-patient dataset to {out_file} ({os.path.getsize(out_file)/(1024*1024):.2f} MB)")

