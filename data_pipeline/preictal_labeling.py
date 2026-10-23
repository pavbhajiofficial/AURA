"""
data_pipeline/preictal_labeling.py

3-Class Seizure Prediction Pipeline for Wearable Behind-The-Ear (BTE) EEG:
Transforms the task from reactive ictal detection into advance seizure forecasting.

Strict Class Definitions (Addressing Clinical Validation Standards):
  0 = Interictal : True normal baseline, outside preictal, ictal, and postictal periods.
  1 = Ictal      : Active clinical seizure occurrence [onset, offset].
  2 = Preictal   : Advance warning window [onset - SPH - SOP, onset - SPH].
                   - SPH (Seizure Prediction Horizon): Intervention window (default: 2 mins / 120s)
                   - SOP (Seizure Occurrence Period): Forecast period (default: 15 mins / 900s)
  Postictal exclusion: Windows in [offset, offset + 60s] are masked to prevent
                       confounding postictal slowing/exhaustion with interictal baseline.
"""

import os
import glob
import argparse
import numpy as np

try:
    from windowing import load_edf, parse_summary_file
    from features import dwt_features_sequential
    from seizeit2_loader import build_seizeit2_patient_dataset
except ImportError:
    from data_pipeline.windowing import load_edf, parse_summary_file
    from data_pipeline.features import dwt_features_sequential
    from data_pipeline.seizeit2_loader import build_seizeit2_patient_dataset


def window_and_label_with_preictal(
    data,
    sfreq,
    seizure_intervals,
    window_sec=4,
    preictal_minutes=15,
    sph_minutes=1,
    postictal_sec=60.0
):
    """
    Slices EEG into windows and assigns clinical 3-class prediction labels:
      0 = Interictal
      1 = Ictal
      2 = Preictal (within [onset - SPH - SOP, onset - SPH])
    Postictal windows are excluded.
    """
    window_size = int(window_sec * sfreq)
    n_windows = data.shape[1] // window_size
    sph_sec = float(sph_minutes * 60)
    sop_sec = float(preictal_minutes * 60)

    windows, labels = [], []
    for i in range(n_windows):
        start_sample = i * window_size
        end_sample = start_sample + window_size
        window = data[:, start_sample:end_sample]

        t_start = start_sample / sfreq
        t_end = end_sample / sfreq

        # Postictal exclusion guard
        is_postictal = any(s_end <= t_start < (s_end + postictal_sec) for s_start, s_end in seizure_intervals)
        if is_postictal:
            continue

        label = 0
        for (s_start, s_end) in seizure_intervals:
            if t_start < s_end and t_end > s_start:
                label = 1  # Ictal -- actively seizing
                break
            elif (s_start - sph_sec - sop_sec) <= t_start < (s_start - sph_sec):
                label = 2  # Preictal -- advance warning horizon

        windows.append(window)
        labels.append(label)

    return windows, labels


def build_prediction_dataset(
    edf_path,
    summary_path,
    feature_fn=dwt_features_sequential,
    window_sec=4,
    preictal_minutes=15,
    sph_minutes=1
):
    """3-class legacy builder for CHB-MIT files."""
    filename = os.path.basename(edf_path)
    data, sfreq, _ = load_edf(edf_path)
    seizure_intervals = parse_summary_file(summary_path, filename)
    windows, labels = window_and_label_with_preictal(
        data, sfreq, seizure_intervals,
        window_sec=window_sec,
        preictal_minutes=preictal_minutes,
        sph_minutes=sph_minutes
    )

    X = [feature_fn(w) for w in windows]
    return np.array(X), np.array(labels)


def build_seizeit2_prediction_dataset(
    data_dir="data/seizeit2",
    preictal_minutes=15,
    channel_mode="single"
):
    """
    Builds 3-class prediction dataset from SeizeIT2 wearable behind-the-ear subjects.
    """
    sub_dirs = sorted(glob.glob(os.path.join(data_dir, "sub-*")))
    if not sub_dirs:
        raise RuntimeError(f"No SeizeIT2 sub-* folders found in {data_dir}")

    X_list, y_list = [], []
    for s_dir in sub_dirs:
        X_s, y_s, _ = build_seizeit2_patient_dataset(
            s_dir,
            channel_mode=channel_mode,
            feature_mode="sequential",
            preictal_minutes=preictal_minutes
        )
        if X_s is not None and len(y_s) > 0:
            X_list.append(X_s)
            y_list.append(y_s)

    return np.concatenate(X_list), np.concatenate(y_list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build 3-Class Seizure Prediction Dataset")
    parser.add_argument("--dataset", type=str, default="seizeit2", choices=["seizeit2", "chbmit"], help="Target dataset")
    parser.add_argument("--data_dir", type=str, default="data/seizeit2", help="Dataset directory")
    parser.add_argument("--preictal_minutes", type=int, default=1, help="Preictal forecast window minutes")
    args = parser.parse_args()

    os.makedirs("data_pipeline/features_out", exist_ok=True)

    if args.dataset == "seizeit2":
        print(f"Building SeizeIT2 Wearable BTE 3-class prediction dataset from {args.data_dir}...")
        X, y = build_seizeit2_prediction_dataset(data_dir=args.data_dir, preictal_minutes=args.preictal_minutes)
    else:
        EDF_PATH = "data/chb01/chb01_03.edf"
        SUMMARY_PATH = "data/chb01/chb01-summary.txt"
        X, y = build_prediction_dataset(EDF_PATH, SUMMARY_PATH, feature_fn=dwt_features_sequential)

    np.save("data_pipeline/features_out/X_seq_3class.npy", X)
    np.save("data_pipeline/features_out/y_3class.npy", y)

    print("\n3-Class Prediction Dataset Built:")
    print("  Feature Shape:", X.shape)
    print("  Interictal   :", int((y == 0).sum()))
    print("  Ictal        :", int((y == 1).sum()))
    print("  Preictal     :", int((y == 2).sum()))
    print("Saved to data_pipeline/features_out/X_seq_3class.npy and y_3class.npy")

