"""
data_pipeline/windowing.py

Loads CHB-MIT EEG files, chops them into fixed-length windows, and labels
each window as seizure/normal using the dataset's own annotation files.
Feature extraction itself lives in features.py -- this file only handles
I/O, slicing, and labeling.
"""

import os
import re
import numpy as np
import mne

from features import dwt_features_flat, dwt_features_sequential


def parse_summary_file(summary_path, target_filename):
    """
    CHB-MIT ships a *-summary.txt file per patient listing seizure start/end
    times (in seconds) for each recording. Pulls out the seizure windows
    for one specific .edf file. Returns [(start_sec, end_sec), ...].
    """
    with open(summary_path, "r") as f:
        text = f.read()

    blocks = text.split("File Name:")
    intervals = []
    for block in blocks:
        if target_filename in block:
            starts = re.findall(r"Seizure Start Time:\s*(\d+)", block)
            ends = re.findall(r"Seizure End Time:\s*(\d+)", block)
            for s, e in zip(starts, ends):
                intervals.append((int(s), int(e)))
    return intervals


def load_edf(filepath):
    """Load one EDF file, return raw signal (channels x samples) and sample rate."""
    raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    return data, sfreq


def window_and_label(data, sfreq, seizure_intervals, window_sec=4):
    """Slice into fixed-length windows; label 1 if it overlaps a seizure interval."""
    window_size = int(window_sec * sfreq)
    n_windows = data.shape[1] // window_size

    windows, labels = [], []
    for i in range(n_windows):
        start_sample = i * window_size
        end_sample = start_sample + window_size
        window = data[:, start_sample:end_sample]

        t_start, t_end = start_sample / sfreq, end_sample / sfreq
        label = 0
        for (s_start, s_end) in seizure_intervals:
            if t_start < s_end and t_end > s_start:
                label = 1
                break

        windows.append(window)
        labels.append(label)

    return windows, labels


def build_dataset(edf_path, summary_path, window_sec=4, feature_fn=dwt_features_flat):
    """
    Full pipeline for one file: load -> window+label -> extract features.
    Pass feature_fn=dwt_features_sequential to get RNN/FastGRNN-ready output.
    """
    filename = os.path.basename(edf_path)
    data, sfreq = load_edf(edf_path)
    seizure_intervals = parse_summary_file(summary_path, filename)
    windows, labels = window_and_label(data, sfreq, seizure_intervals, window_sec)

    X = [feature_fn(w) for w in windows]
    y = labels
    return np.array(X), np.array(y)


if __name__ == "__main__":
    EDF_PATH = "data/chb01/chb01_03.edf"
    SUMMARY_PATH = "data/chb01/chb01-summary.txt"

    os.makedirs("data_pipeline/features_out", exist_ok=True)

    X_flat, y = build_dataset(EDF_PATH, SUMMARY_PATH, feature_fn=dwt_features_flat)
    np.save("data_pipeline/features_out/X_flat.npy", X_flat)
    np.save("data_pipeline/features_out/y.npy", y)
    print("Flat features:", X_flat.shape, "| seizure windows:", int(y.sum()), "/", len(y))

    X_seq, _ = build_dataset(EDF_PATH, SUMMARY_PATH, feature_fn=dwt_features_sequential)
    np.save("data_pipeline/features_out/X_seq.npy", X_seq)
    print("Sequential features:", X_seq.shape)

    print("Saved everything to data_pipeline/features_out/")
