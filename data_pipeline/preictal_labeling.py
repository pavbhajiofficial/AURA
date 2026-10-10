"""
data_pipeline/preictal_labeling.py

Adds a third label class -- "preictal" -- turning the pipeline from
"detect a seizure happening now" into "flag that one might be coming."

Labels:
  0 = interictal (normal, not near a seizure)
  1 = ictal (seizure is actively happening)
  2 = preictal (seizure onset is coming soon, within preictal_minutes)

Reuses windowing.py's file loading and seizure-interval parsing --
only the labeling logic changes.
"""

import os
import numpy as np
from windowing import load_edf, parse_summary_file


def window_and_label_with_preictal(data, sfreq, seizure_intervals, window_sec=4,
                                    preictal_minutes=15):
    window_size = int(window_sec * sfreq)
    n_windows = data.shape[1] // window_size
    preictal_sec = preictal_minutes * 60

    windows, labels = [], []
    for i in range(n_windows):
        start_sample = i * window_size
        end_sample = start_sample + window_size
        window = data[:, start_sample:end_sample]

        t_start = start_sample / sfreq
        t_end = end_sample / sfreq

        label = 0
        for (s_start, s_end) in seizure_intervals:
            if t_start < s_end and t_end > s_start:
                label = 1  # ictal -- overlaps the actual seizure
                break
            elif (s_start - preictal_sec) <= t_start < s_start:
                label = 2  # preictal -- before onset, within the lookback window

        windows.append(window)
        labels.append(label)

    return windows, labels


def build_prediction_dataset(edf_path, summary_path, feature_fn, window_sec=4,
                              preictal_minutes=15):
    """
    3-class version of windowing.build_dataset. feature_fn should be
    features.dwt_features_sequential (or the selective variant) --
    prediction needs the causal FastGRNN, same as detection.
    """
    filename = os.path.basename(edf_path)
    data, sfreq = load_edf(edf_path)
    seizure_intervals = parse_summary_file(summary_path, filename)
    windows, labels = window_and_label_with_preictal(
        data, sfreq, seizure_intervals, window_sec, preictal_minutes
    )

    X = [feature_fn(w) for w in windows]
    y = labels
    return np.array(X), np.array(y)


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from features import dwt_features_sequential

    EDF_PATH = "data/chb01/chb01_03.edf"
    SUMMARY_PATH = "data/chb01/chb01-summary.txt"

    X, y = build_prediction_dataset(EDF_PATH, SUMMARY_PATH, feature_fn=dwt_features_sequential)

    os.makedirs("data_pipeline/features_out", exist_ok=True)
    np.save("data_pipeline/features_out/X_seq_3class.npy", X)
    np.save("data_pipeline/features_out/y_3class.npy", y)

    print("Shape:", X.shape)
    print("Interictal:", int((y == 0).sum()),
          "| Ictal:", int((y == 1).sum()),
          "| Preictal:", int((y == 2).sum()))
    print("\nIf 'Preictal' is 0, this file's seizure(s) start too early in the")
    print("recording for a full preictal_minutes window to fit before them --")
    print("try a different .edf file or a shorter preictal_minutes value.")
