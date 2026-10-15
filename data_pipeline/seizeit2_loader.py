"""
data_pipeline/seizeit2_loader.py

BIDS Dataset Loader for SeizeIT2 (OpenNeuro ds005873).
SeizeIT2 is the premier public wearable behind-the-ear (BTE) epilepsy dataset:
  - 125 patients across 5 European clinical centers
  - 886 focal seizures over >11,000 hours of continuous multi-modal recordings
  - Wearable 4-channel behind-the-ear EEG recorded using Byteflies Sensor Dot
  - Accelerometry, ECG, and EMG recorded concurrently

This loader:
  1. Traverses BIDS directory structure (sub-<id>/eeg/)
  2. Reads BTE channels (e.g. BTE_L, BTE_R, or 10-20 mastoid cross-ear derivations)
  3. Parses BIDS _events.tsv files for seizure onsets and durations
  4. Resamples biopotentials to 256 Hz (matching AURA filterbanks)
  5. Slices into 4s windows with 1s stride (75% overlap for fast 1s latency)
  6. Extracts multi-step sequential DWT features for FastGRNN ingestion.
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
from scipy.signal import resample_poly
from math import gcd

from features import dwt_features_sequential, dwt_features_flat


BTE_CHANNEL_NAMES = [
    "bte_l", "bte_r", "bte_left", "bte_right",
    "bte_l_top", "bte_l_bottom", "bte_r_top", "bte_r_bottom",
    "bte1", "bte2", "bte3", "bte4",
    "eeg_bte1", "eeg_bte2", "eeg_bte3", "eeg_bte4",
    "t7-p7", "t8-p8"
]


def parse_bids_events(events_tsv_path):
    """
    Parses a BIDS _events.tsv file to extract seizure intervals [(onset_s, offset_s), ...].
    """
    if not os.path.exists(events_tsv_path):
        return []

    try:
        df = pd.read_csv(events_tsv_path, sep="\t")
    except Exception as e:
        print(f"Error reading {events_tsv_path}: {e}")
        return []

    intervals = []
    # Column candidates for event identification
    type_col = None
    for col in ["trial_type", "event_type", "value", "type"]:
        if col in df.columns:
            type_col = col
            break

    if "onset" not in df.columns or "duration" not in df.columns:
        return []

    for _, row in df.iterrows():
        is_seizure = False
        if type_col is not None:
            val = str(row[type_col]).lower()
            if any(term in val for term in ["seiz", "sz", "ictal", "focal"]):
                is_seizure = True
        else:
            # If no type col, check all text fields
            row_str = " ".join(str(v).lower() for v in row.values)
            if any(term in row_str for term in ["seiz", "sz", "ictal"]):
                is_seizure = True

        if is_seizure:
            onset = float(row["onset"])
            duration = float(row["duration"])
            intervals.append((onset, onset + duration))

    return intervals


def resample_signal(data, orig_fs, target_fs=256):
    """
    High-fidelity rational polyphase resampling to target_fs (256 Hz).
    """
    if int(orig_fs) == target_fs:
        return data
    g = gcd(int(orig_fs), target_fs)
    up = target_fs // g
    down = int(orig_fs) // g
    return resample_poly(data, up, down, axis=-1)


def load_bids_recording(eeg_file_path, target_fs=256):
    """
    Loads one BIDS EEG file (.edf, .vhdr, or .eeg), isolates behind-the-ear channels,
    and resamples to target_fs (256 Hz).
    """
    raw = mne.io.read_raw(eeg_file_path, preload=True, verbose=False)
    orig_fs = raw.info["sfreq"]
    ch_names = raw.ch_names

    # Identify BTE channels
    bte_picks = []
    for ch in ch_names:
        ch_lower = ch.lower().replace(" ", "").replace("_", "")
        for cand in BTE_CHANNEL_NAMES:
            if cand.replace("_", "") in ch_lower:
                bte_picks.append(ch)
                break

    if not bte_picks:
        # Fall back to picking up to 4 biopotential channels
        bte_picks = ch_names[:4]

    data = raw.get_data(picks=bte_picks)
    if orig_fs != target_fs:
        data = resample_signal(data, orig_fs, target_fs)

    return data, target_fs, bte_picks


def window_seizeit2_recording(data, sfreq, seizure_intervals, window_sec=4, stride_sec=1.0):
    """
    Slices BTE channels with sliding overlapping windows.
    Returns list of windows and binary labels (1=seizure, 0=normal).
    """
    window_samples = int(window_sec * sfreq)
    step_samples = int(stride_sec * sfreq)
    n_samples = data.shape[1]
    if n_samples < window_samples:
        return [], []

    n_windows = (n_samples - window_samples) // step_samples + 1
    windows, labels = [], []

    for ch_idx in range(data.shape[0]):
        ch_signal = data[ch_idx:ch_idx+1, :]
        for i in range(n_windows):
            st = i * step_samples
            en = st + window_samples
            w = ch_signal[:, st:en]

            t_st = st / sfreq
            t_en = en / sfreq
            label = 0
            for (s_st, s_en) in seizure_intervals:
                if t_st < s_en and t_en > s_st:
                    label = 1
                    break

            windows.append(w)
            labels.append(label)

    return windows, labels


def build_seizeit2_patient_dataset(patient_dir, target_fs=256, window_sec=4, stride_sec=1.0):
    """
    Builds dataset for one SeizeIT2 patient folder (e.g. ds005873/sub-001).
    Returns X_seq, y, file_groups.
    """
    eeg_files = sorted(
        glob.glob(os.path.join(patient_dir, "eeg", "*_eeg.edf")) +
        glob.glob(os.path.join(patient_dir, "eeg", "*_eeg.vhdr"))
    )

    X_list, y_list, group_list = [], [], []

    for eeg_path in eeg_files:
        base_name = os.path.basename(eeg_path).replace("_eeg.edf", "").replace("_eeg.vhdr", "")
        events_tsv = os.path.join(patient_dir, "eeg", f"{base_name}_events.tsv")

        intervals = parse_bids_events(events_tsv)
        try:
            data, fs, picks = load_bids_recording(eeg_path, target_fs=target_fs)
            windows, labels = window_seizeit2_recording(data, fs, intervals, window_sec, stride_sec)
            if not windows:
                continue

            feats = [dwt_features_sequential(w) for w in windows]
            X_list.append(np.array(feats))
            y_list.append(np.array(labels))
            group_list.append(np.array([base_name] * len(labels)))

            print(f"  Loaded {base_name}: {len(labels)} windows ({sum(labels)} seizure) across channels {picks}")
        except Exception as e:
            print(f"  Error loading {eeg_path}: {e}")

    if not X_list:
        return None, None, None

    return np.concatenate(X_list), np.concatenate(y_list), np.concatenate(group_list)


if __name__ == "__main__":
    print("="*80)
    print("  SeizeIT2 (OpenNeuro ds005873) Behind-The-Ear BIDS Dataset Loader")
    print("="*80)
    print("\nDataset Info:")
    print("  Dataset ID: OpenNeuro ds005873 (SeizeIT2)")
    print("  Hardware  : Wearable 4-channel Byteflies Sensor Dot behind-the-ear")
    print("  Patients  : 125 patients, 886 focal seizures, >11,000 hours")
    print("\nDownload instructions for OpenNeuro ds005873:")
    print("  1. Using AWS CLI (fastest, no sign-in required):")
    print("     aws s3 sync --no-sign-request s3://openneuro.org/ds005873 ./data/seizeit2 --exclude '*' --include 'sub-001/*'")
    print("  2. Using openneuro-py:")
    print("     pip install openneuro-py")
    print("     openneuro-py download --dataset ds005873 --include 'sub-001/*' --target_dir ./data/seizeit2")
