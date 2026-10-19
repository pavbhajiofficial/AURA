"""
data_pipeline/seizeit2_loader.py

BIDS Dataset Loader for SeizeIT2 (OpenNeuro ds005873).
SeizeIT2 is the premier public wearable behind-the-ear (BTE) epilepsy dataset:
  - 125 patients across 5 European clinical centers
  - 886 focal seizures over >11,000 hours of continuous multi-modal recordings
  - Wearable behind-the-ear EEG recorded using Byteflies Sensor Dot (2-channel BTE montage)
  - Accelerometry, ECG, and EMG recorded concurrently

Key Improvements:
  1. Strict BTE channel resolution: Raises an informative ValueError listing all available
     channels if no BTE channels are recognized, preventing silent fallback to arbitrary
     non-EEG channels (ECG, EMG, motion accelerometer).
  2. Recursive directory traversal: Traverses nested BIDS session structures (e.g. sub-001/ses-01/eeg/).
  3. Physiological amplitude validation: Rejects non-EEG biopotentials (>50 mV or <1 nV).
  4. Explicit event reporting: Warns clearly when event files contain no recognized seizure intervals.
  5. Built-in --inspect CLI mode: Allows probing channel names and event metadata on real BIDS subjects.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import mne
from scipy.signal import resample_poly
from math import gcd

from features import dwt_features_sequential, dwt_features_flat


# Verified behind-the-ear (BTE) channel labels from Byteflies wearable hardware and 10-20 proxies
BTE_CHANNEL_NAMES = [
    "bte_l", "bte_r", "bte_left", "bte_right",
    "bte_l_top", "bte_l_bottom", "bte_r_top", "bte_r_bottom",
    "t7-p7", "t8-p8", "tp7", "tp8", "ft7", "ft8", "m1", "m2"
]

SEIZURE_KEYWORDS = ["seiz", "sz", "ictal", "focal_seiz", "focal_ictal", "clonic", "tonic", "absence"]
NON_SEIZURE_KEYWORDS = ["focal slowing", "focal artifact", "focal sharp wave", "non-epileptic"]


def parse_bids_events(events_tsv_path, return_masked=False):
    """
    Parses a BIDS _events.tsv file to extract seizure intervals [(onset_s, offset_s), ...].
    Safely handles 'n/a' durations by storing them as masked intervals, ensuring unquantified
    seizure windows are excluded rather than silently labeled 'normal'.
    """
    if not os.path.exists(events_tsv_path):
        return ([], []) if return_masked else []

    try:
        df = pd.read_csv(events_tsv_path, sep="\t")
    except Exception as e:
        print(f"Error reading {events_tsv_path}: {e}")
        return ([], []) if return_masked else []

    intervals = []
    masked_intervals = []

    type_col = None
    for col in ["trial_type", "event_type", "value", "type", "description"]:
        if col in df.columns:
            type_col = col
            break

    if "onset" not in df.columns or "duration" not in df.columns:
        print(f"  Warning: {events_tsv_path} missing 'onset' or 'duration' column (found: {list(df.columns)})")
        return ([], []) if return_masked else []

    for _, row in df.iterrows():
        is_seizure = False
        val_str = str(row[type_col]).lower() if type_col is not None else " ".join(str(v).lower() for v in row.values)
        if any(term in val_str for term in SEIZURE_KEYWORDS) and not any(term in val_str for term in NON_SEIZURE_KEYWORDS):
            is_seizure = True

        if is_seizure:
            try:
                onset_raw = row["onset"]
                dur_raw = row["duration"]
                if pd.isna(onset_raw):
                    continue
                onset = float(onset_raw)

                # Check for missing / invalid duration
                dur_str = str(dur_raw).strip().lower()
                if pd.isna(dur_raw) or dur_str in ("n/a", "na", "nan") or float(dur_raw) <= 0:
                    # Mask 60s around onset so unquantified seizure windows are NOT labeled normal
                    masked_intervals.append((onset, onset + 60.0))
                    print(f"  Masked unquantified seizure event (n/a duration) at t={onset:.1f}s in {os.path.basename(events_tsv_path)}")
                    continue

                duration = float(dur_raw)
                intervals.append((onset, onset + duration))
            except (ValueError, TypeError) as e:
                print(f"  Warning: could not parse event interval in {events_tsv_path}: {e}")
                continue

    if not intervals and not masked_intervals:
        print(f"  Warning: No seizure events matched in {os.path.basename(events_tsv_path)} (checked {len(df)} rows).")

    if return_masked:
        return intervals, masked_intervals
    return intervals


def resample_signal(data, orig_fs, target_fs=256):
    """Polyphase resampling to target_fs (256 Hz)."""
    if int(orig_fs) == target_fs:
        return data
    g = gcd(int(orig_fs), target_fs)
    up = target_fs // g
    down = int(orig_fs) // g
    return resample_poly(data, up, down, axis=-1)


def validate_eeg_amplitudes(data, ch_names, file_path):
    """
    Validates that biopotential signals have amplitudes consistent with EEG (volts).
    Uses robust 99.9th percentile amplitude bounds rather than absolute maximum,
    so an isolated single artifact pop (e.g. 80 mV contact spike) does not cause
    whole-file rejection, while genuine non-EEG channels (accelerometer, unscaled
    counts, or ECG) are reliably rejected.
    """
    for i, ch in enumerate(ch_names):
        ch_data = data[i]
        finite_mask = np.isfinite(ch_data)
        if not np.any(finite_mask):
            raise ValueError(f"Channel '{ch}' in '{file_path}' contains only NaN/Inf.")
        clean = ch_data[finite_mask]
        std_val = float(np.std(clean))
        if std_val < 1e-9:
            raise ValueError(
                f"Channel '{ch}' in '{file_path}' is dead or zero (std={std_val:.2e} V). "
                f"Verify electrode contact."
            )
        p99_9 = float(np.percentile(np.abs(clean), 99.9))
        if p99_9 > 0.05:  # > 50 mV sustained amplitude is not scalp/ear biopotential
            raise ValueError(
                f"Channel '{ch}' in '{file_path}' has non-EEG amplitude (99.9th percentile={p99_9:.3f} V, std={std_val:.3f} V). "
                f"Likely accelerometer (m/s^2), unscaled ADC counts, or ECG artifact."
            )


def load_bids_recording(eeg_file_path, target_fs=256):
    """
    Loads one BIDS EEG file (.edf, .vhdr, or .bdf), isolates behind-the-ear channels,
    validates biopotential amplitudes, and resamples to target_fs (256 Hz).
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
        # STRICT ERROR: Do not silently grab first 4 channels (could be ECG or accelerometer)
        raise ValueError(
            f"No recognizable behind-the-ear (BTE) EEG channels in '{eeg_file_path}'.\n"
            f"  Available channels ({len(ch_names)}): {ch_names}\n"
            f"  Expected BTE patterns: {BTE_CHANNEL_NAMES}\n"
            f"  Please verify channel designations or use --inspect to check channel names."
        )

    data = raw.get_data(picks=bte_picks)
    validate_eeg_amplitudes(data, bte_picks, eeg_file_path)

    if orig_fs != target_fs:
        data = resample_signal(data, orig_fs, target_fs)

    return data, target_fs, bte_picks


def window_seizeit2_recording(data, sfreq, seizure_intervals, masked_intervals=None, window_sec=4, stride_sec=1.0):
    """
    Slices BTE channels with sliding overlapping windows.
    Masks and drops windows with NaNs or Infs, or overlapping unquantified seizure intervals.
    Returns (windows, labels, window_times).
    """
    window_samples = int(window_sec * sfreq)
    step_samples = int(stride_sec * sfreq)
    n_samples = data.shape[1]
    if n_samples < window_samples:
        return [], [], np.zeros(0)

    n_windows = (n_samples - window_samples) // step_samples + 1
    windows, labels, window_times = [], [], []

    for ch_idx in range(data.shape[0]):
        ch_signal = data[ch_idx:ch_idx+1, :]
        for i in range(n_windows):
            st = i * step_samples
            en = st + window_samples
            w = ch_signal[:, st:en]

            # Mask/drop windows with NaN or Inf (e.g. packet dropouts / disconnections)
            if np.isnan(w).any() or np.isinf(w).any():
                continue

            t_st = st / sfreq
            t_en = en / sfreq

            # Exclude windows overlapping unquantified seizure intervals (missing duration)
            if masked_intervals:
                if any(t_st < m_en and t_en > m_st for m_st, m_en in masked_intervals):
                    continue

            label = 0
            for (s_st, s_en) in seizure_intervals:
                if t_st < s_en and t_en > s_st:
                    label = 1
                    break

            windows.append(w)
            labels.append(label)
            window_times.append(t_st)

    return windows, labels, np.array(window_times)


def build_seizeit2_patient_dataset(patient_dir, target_fs=256, window_sec=4, stride_sec=1.0):
    """
    Builds dataset for one SeizeIT2 patient folder (e.g. ds005873/sub-001).
    Recursively traverses nested session folders (ses-01, ses-02).
    Fails loudly if > 10% of recording files fail to load.
    Returns X_seq, y, file_groups.
    """
    eeg_files = sorted(
        glob.glob(os.path.join(patient_dir, "**", "*_eeg.edf"), recursive=True) +
        glob.glob(os.path.join(patient_dir, "**", "*_eeg.vhdr"), recursive=True) +
        glob.glob(os.path.join(patient_dir, "**", "*_eeg.bdf"), recursive=True)
    )

    if not eeg_files:
        print(f"No BIDS EEG files found under '{patient_dir}' (searched nested ses-XX folders).")
        return None, None, None

    X_list, y_list, group_list = [], [], []
    failed_files = []
    total_files = len(eeg_files)

    for eeg_path in eeg_files:
        base_no_ext = os.path.splitext(eeg_path)[0]
        events_tsv = base_no_ext.rsplit("_eeg", 1)[0] + "_events.tsv"
        if not os.path.exists(events_tsv):
            events_tsv = base_no_ext + "_events.tsv"

        intervals, masked = parse_bids_events(events_tsv, return_masked=True)
        base_name = os.path.basename(base_no_ext)

        try:
            data, fs, picks = load_bids_recording(eeg_path, target_fs=target_fs)
            windows, labels, w_times = window_seizeit2_recording(
                data, fs, intervals, masked_intervals=masked, window_sec=window_sec, stride_sec=stride_sec
            )
            if not windows:
                continue

            feats = [dwt_features_sequential(w) for w in windows]
            X_list.append(np.array(feats))
            y_list.append(np.array(labels))
            group_list.append(np.array([base_name] * len(labels)))

            print(f"  Loaded {base_name}: {len(labels)} windows ({sum(labels)} seizure) across BTE channels {picks}")
        except Exception as e:
            failed_files.append((eeg_path, str(e)))
            print(f"  Error loading {eeg_path}: {e}")

    # Fail loudly if > 10% of files failed
    if total_files > 0 and (len(failed_files) / total_files) > 0.10:
        raise RuntimeError(
            f"Too many file failures for patient '{patient_dir}': "
            f"{len(failed_files)}/{total_files} files failed (>10% failure threshold).\n" +
            "\n".join(f"  - {os.path.basename(f)}: {err}" for f, err in failed_files[:5])
        )

    if not X_list:
        return None, None, None

    return np.concatenate(X_list), np.concatenate(y_list), np.concatenate(group_list)


def inspect_bids_subject(subject_dir):
    """
    Inspects a BIDS subject directory, printing available files, channel names,
    sampling rates, event columns, and checking whether BTE channels are recognized.
    """
    print("\n" + "="*80)
    print(f"  BIDS Inspection: {os.path.abspath(subject_dir)}")
    print("="*80)

    eeg_files = sorted(
        glob.glob(os.path.join(subject_dir, "**", "*_eeg.edf"), recursive=True) +
        glob.glob(os.path.join(subject_dir, "**", "*_eeg.vhdr"), recursive=True) +
        glob.glob(os.path.join(subject_dir, "**", "*_eeg.bdf"), recursive=True)
    )

    if not eeg_files:
        print(f"  No EEG files found in {subject_dir} (searched *.edf, *.vhdr, *.bdf).")
        return

    print(f"Found {len(eeg_files)} EEG recording(s):")
    for f in eeg_files:
        print(f"\n  File: {f}")
        try:
            raw = mne.io.read_raw(f, preload=False, verbose=False)
            ch_names = raw.ch_names
            sfreq = raw.info["sfreq"]
            n_samples = raw.n_times
            duration_s = n_samples / sfreq

            print(f"    Sample Rate: {sfreq} Hz")
            print(f"    Duration   : {duration_s:.1f} s ({duration_s/3600.0:.2f} hrs)")
            print(f"    Channels ({len(ch_names)}): {ch_names}")

            # Check BTE match
            matched = [c for c in ch_names if any(b in c.lower() for b in ["bte", "t7", "t8", "tp7", "tp8"])]
            print(f"    Matched BTE Channels: {matched if matched else 'NONE MATCHED'}")

        except Exception as e:
            print(f"    Error reading header: {e}")

        # Check events
        base_no_ext = os.path.splitext(f)[0]
        events_tsv = base_no_ext.rsplit("_eeg", 1)[0] + "_events.tsv"
        if os.path.exists(events_tsv):
            try:
                df = pd.read_csv(events_tsv, sep="\t")
                print(f"    Events TSV : {events_tsv}")
                print(f"    Columns    : {list(df.columns)}")
                print(f"    Total Rows : {len(df)}")
                if len(df) > 0:
                    for col in ["trial_type", "event_type", "type", "description"]:
                        if col in df.columns:
                            print(f"    Unique '{col}' values: {list(df[col].unique())}")
            except Exception as e:
                print(f"    Error reading events: {e}")
        else:
            print(f"    Events TSV : NOT FOUND ({events_tsv})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SeizeIT2 BIDS Wearable BTE Dataset Loader")
    parser.add_argument("--inspect", type=str, default=None, help="Inspect a BIDS subject or dataset folder")
    parser.add_argument("--data_dir", type=str, default="data/seizeit2", help="Path to SeizeIT2 dataset")
    args = parser.parse_args()

    if args.inspect:
        inspect_bids_subject(args.inspect)
    else:
        print("="*80)
        print("  SeizeIT2 (OpenNeuro ds005873) Behind-The-Ear BIDS Dataset Loader")
        print("="*80)
        print("\nDataset Info:")
        print("  Dataset ID: OpenNeuro ds005873 (SeizeIT2)")
        print("  Hardware  : Wearable 4-channel Byteflies Sensor Dot behind-the-ear")
        print("  Patients  : 125 patients, 886 focal seizures, >11,000 hours")
        print("\nUsage:")
        print("  Inspect a downloaded BIDS subject folder:")
        print("    python data_pipeline/seizeit2_loader.py --inspect data/seizeit2/sub-001")
        print("\nDownload instructions for OpenNeuro ds005873:")
        print("  aws s3 sync --no-sign-request s3://openneuro.org/ds005873 ./data/seizeit2 --exclude '*' --include 'sub-001/*'")
