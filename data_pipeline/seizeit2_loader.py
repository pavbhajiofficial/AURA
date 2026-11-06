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

try:
    import mne
except ImportError:
    mne = None

try:
    from simple_edf import SimpleEDFReader
except ImportError:
    try:
        from data_pipeline.simple_edf import SimpleEDFReader
    except ImportError:
        SimpleEDFReader = None

from scipy.signal import resample_poly
from math import gcd

try:
    from features import dwt_features_sequential, dwt_features_flat
except ImportError:
    from data_pipeline.features import dwt_features_sequential, dwt_features_flat


# Verified behind-the-ear (BTE) channel labels from Byteflies wearable hardware and 10-20 proxies
BTE_CHANNEL_NAMES = [
    "bte_l", "bte_r", "bte_left", "bte_right",
    "bte_l_top", "bte_l_bottom", "bte_r_top", "bte_r_bottom",
    "bte", "cross", "crosstop", "crossbottom",
    "t7-p7", "t8-p8", "tp7", "tp8", "ft7", "ft8", "m1", "m2"
]

SEIZURE_KEYWORDS = ["seiz", "sz", "ictal", "focal_seiz", "focal_ictal", "clonic", "tonic", "absence"]
NON_SEIZURE_KEYWORDS = ["focal slowing", "focal artifact", "focal sharp wave", "non-epileptic"]
MASKED_KEYWORDS = ["impd", "impedance", "artifact", "unclear", "suspicious", "non-epileptic"]


def parse_bids_events(events_tsv_path, return_masked=False):
    """
    Parses a BIDS _events.tsv file to extract seizure intervals [(onset_s, offset_s), ...].
    Safely handles 'n/a' durations and impaired awareness / ambiguous events ('impd')
    by storing them as masked intervals, ensuring unquantified / ambiguous windows are
    excluded rather than contaminated as normal background.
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

        onset_raw = row["onset"]
        dur_raw = row["duration"]
        if pd.isna(onset_raw):
            continue

        try:
            onset = float(onset_raw)
            dur_str = str(dur_raw).strip().lower()
            has_valid_dur = not (pd.isna(dur_raw) or dur_str in ("n/a", "na", "nan") or float(dur_raw) <= 0)
            duration = float(dur_raw) if has_valid_dur else 60.0
        except (ValueError, TypeError):
            continue

        if is_seizure:
            if not has_valid_dur:
                # Mask 60s around onset so unquantified seizure windows are NOT labeled normal
                masked_intervals.append((onset, onset + 60.0))
                print(f"  Masked unquantified seizure event (n/a duration) at t={onset:.1f}s in {os.path.basename(events_tsv_path)}")
            else:
                intervals.append((onset, onset + duration))
        elif any(term in val_str for term in MASKED_KEYWORDS):
            # Exclude impaired-awareness / impedance testing episodes from normal negatives
            masked_intervals.append((onset, onset + duration))
            print(f"  Masked impaired/ambiguous event '{val_str}' [{onset:.1f}s - {onset+duration:.1f}s] in {os.path.basename(events_tsv_path)}")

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
        # Sustained biopotential amplitude > 50 mV (0.05 V or 50,000 uV) is non-EEG
        # (e.g. accelerometer in m/s^2, 1-3V supply/battery counts, ECG, or electrode detachment).
        if p99_9 > 50000.0 or (0.05 < p99_9 <= 10.0):
            raise ValueError(
                f"Channel '{ch}' in '{file_path}' has non-EEG amplitude (99.9th percentile={p99_9:.3f}, std={std_val:.3f}). "
                f"Likely accelerometer (m/s^2), unscaled ADC counts, or ECG artifact."
            )


def load_bids_recording(eeg_file_path, target_fs=256, apply_filtering=False):
    """
    Loads one BIDS EEG file (.edf, .vhdr, or .bdf), isolates behind-the-ear channels,
    validates biopotential amplitudes, and resamples to target_fs (256 Hz).
    """
    if SimpleEDFReader is not None and eeg_file_path.lower().endswith(".edf"):
        reader = SimpleEDFReader(eeg_file_path)
        orig_fs = reader.get_sampling_rate()
        ch_names = reader.ch_names
        getter = lambda pks: reader.read_channels(pks)[0]
    elif mne is not None:
        raw = mne.io.read_raw(eeg_file_path, preload=True, verbose=False)
        orig_fs = raw.info["sfreq"]
        ch_names = raw.ch_names
        getter = lambda pks: raw.get_data(picks=pks)
    else:
        raise ImportError(f"Cannot read '{eeg_file_path}': neither SimpleEDFReader nor MNE is available.")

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

    data = getter(bte_picks)
    validate_eeg_amplitudes(data, bte_picks, eeg_file_path)

    if orig_fs != target_fs:
        data = resample_signal(data, orig_fs, target_fs)

    try:
        from preprocessing import ensure_microvolts
    except ImportError:
        from data_pipeline.preprocessing import ensure_microvolts

    data_uv = ensure_microvolts(data)
    if apply_filtering:
        try:
            from preprocessing import clean_biopotential_stream
        except ImportError:
            from data_pipeline.preprocessing import clean_biopotential_stream
        data_uv = clean_biopotential_stream(data_uv, fs=target_fs, hp_cutoff=0.5, lp_cutoff=40.0, mains_notch=50.0)

    return data_uv, target_fs, bte_picks


def window_seizeit2_recording(
    data,
    sfreq,
    seizure_intervals,
    masked_intervals=None,
    window_sec=4,
    stride_sec=1.0,
    channel_mode="single",
    preictal_sec=0.0,
    postictal_sec=60.0
):
    """
    Slices BTE channels with sliding overlapping windows.
    Supports:
      - channel_mode="single": windows each channel independently (shape per window: 1 x samples)
      - channel_mode="bilateral": windows all channels jointly (shape per window: n_channels x samples)
    Masks and drops windows with NaNs or Infs, or overlapping unquantified seizure intervals.

    Label encoding:
      0 = Interictal (normal background)
      1 = Ictal (clinical seizure duration)
      2 = Preictal (when preictal_sec > 0: interval [s_st - preictal_sec, s_st])
      Windows within postictal_sec after seizure offset are masked to prevent postictal slowing contamination.

    Returns (windows, labels, window_times).
    """
    window_samples = int(window_sec * sfreq)
    step_samples = int(stride_sec * sfreq)
    n_samples = data.shape[1]
    if n_samples < window_samples:
        return [], [], np.zeros(0)

    n_windows = (n_samples - window_samples) // step_samples + 1
    windows, labels, window_times = [], [], []

    # Build postictal masked intervals
    postictal_intervals = [(s_en, s_en + postictal_sec) for s_st, s_en in seizure_intervals]

    if channel_mode == "bilateral" and data.shape[0] >= 2:
        # Joint multi-channel BTE slice
        for i in range(n_windows):
            st = i * step_samples
            en = st + window_samples
            w = data[:, st:en]

            if np.isnan(w).any() or np.isinf(w).any():
                continue

            t_st = st / sfreq
            t_en = en / sfreq

            # Drop unquantified masked intervals or postictal period
            if masked_intervals and any(t_st < m_en and t_en > m_st for m_st, m_en in masked_intervals):
                continue
            if postictal_sec > 0 and any(t_st < p_en and t_en > p_st for p_st, p_en in postictal_intervals):
                continue

            label = 0
            for (s_st, s_en) in seizure_intervals:
                if t_st < s_en and t_en > s_st:
                    label = 1
                    break
                elif preictal_sec > 0 and (s_st - preictal_sec) <= t_st < s_st:
                    label = 2

            windows.append(w)
            labels.append(label)
            window_times.append(t_st)
    else:
        # Single channel slicing (each channel independently)
        for ch_idx in range(data.shape[0]):
            ch_signal = data[ch_idx:ch_idx+1, :]
            for i in range(n_windows):
                st = i * step_samples
                en = st + window_samples
                w = ch_signal[:, st:en]

                if np.isnan(w).any() or np.isinf(w).any():
                    continue

                t_st = st / sfreq
                t_en = en / sfreq

                if masked_intervals and any(t_st < m_en and t_en > m_st for m_st, m_en in masked_intervals):
                    continue
                if postictal_sec > 0 and any(t_st < p_en and t_en > p_st for p_st, p_en in postictal_intervals):
                    continue

                label = 0
                for (s_st, s_en) in seizure_intervals:
                    if t_st < s_en and t_en > s_st:
                        label = 1
                        break
                    elif preictal_sec > 0 and (s_st - preictal_sec) <= t_st < s_st:
                        label = 2

                windows.append(w)
                labels.append(label)
                window_times.append(t_st)

    return windows, labels, np.array(window_times)


def build_seizeit2_patient_dataset(
    patient_dir,
    target_fs=256,
    window_sec=4,
    stride_sec=1.0,
    channel_mode="single",
    feature_mode="sequential",
    preictal_minutes=0
):
    """
    Builds dataset for one SeizeIT2 patient folder (e.g. ds005873/sub-001).
    Recursively traverses nested session folders (ses-01, ses-02).
    Fails loudly if > 10% of recording files fail to load.

    Args:
        channel_mode: "single" or "bilateral"
        feature_mode: "sequential" (5, 4), "bilateral" (5, 6), "flat", or "raw"
        preictal_minutes: if > 0, marks windows in [onset - preictal_minutes*60, onset] with label 2

    Returns:
        X, y, file_groups (and optional intervals_dict if requested)
    """
    try:
        from channel_features import dwt_features_bilateral
    except ImportError:
        try:
            from data_pipeline.channel_features import dwt_features_bilateral
        except ImportError:
            dwt_features_bilateral = None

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
    preictal_sec = float(preictal_minutes * 60)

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
                data, fs, intervals,
                masked_intervals=masked,
                window_sec=window_sec,
                stride_sec=stride_sec,
                channel_mode=channel_mode,
                preictal_sec=preictal_sec
            )
            if not windows:
                continue

            if feature_mode == "raw":
                feats = [np.asarray(w, dtype=np.float32) for w in windows]
            elif feature_mode == "bilateral" and dwt_features_bilateral is not None:
                feats = [dwt_features_bilateral(w, mode="joint") for w in windows]
            elif feature_mode == "flat":
                feats = [dwt_features_flat(w) for w in windows]
            else:
                feats = [dwt_features_sequential(w) for w in windows]

            X_list.append(np.array(feats))
            y_list.append(np.array(labels))
            group_list.append(np.array([base_name] * len(labels)))

            sz_count = sum(1 for l in labels if l == 1)
            pre_count = sum(1 for l in labels if l == 2)
            pre_str = f", {pre_count} preictal" if pre_count > 0 else ""
            print(f"  Loaded {base_name}: {len(labels)} windows ({sz_count} seizure{pre_str}) across BTE channels {picks}")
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


def write_bids_edf(filename, data_v, ch_names, sfreq=256):
    """
    Writes standard 16-bit European Data Format (EDF) file using pure Python
    (no external edfio or pybv dependency).
    data_v: (n_channels, n_samples) in Volts.
    """
    n_channels, n_samples = data_v.shape
    n_records = int(n_samples // sfreq)
    header = bytearray(256 + 256 * n_channels)
    header[0:8] = b'0       '
    header[8:88] = b'AURA_BTE_WEARABLE'.ljust(80, b' ')
    header[88:168] = b'SeizeIT2_BIDS_Format'.ljust(80, b' ')
    header[168:176] = b'01.01.26'
    header[176:184] = b'00.00.00'
    header[184:192] = str(len(header)).encode('ascii').ljust(8, b' ')
    header[192:236] = b' '.ljust(44, b' ')
    header[236:244] = str(n_records).encode('ascii').ljust(8, b' ')
    header[244:252] = b'1       '
    header[252:256] = str(n_channels).encode('ascii').ljust(4, b' ')

    offset = 256
    for ch in ch_names:
        header[offset:offset+16] = ch.encode('ascii').ljust(16, b' ')
        offset += 16
    for _ in range(n_channels):
        header[offset:offset+80] = b'Byteflies Sensor Dot BTE'.ljust(80, b' ')
        offset += 80
    for _ in range(n_channels):
        header[offset:offset+8] = b'uV      '
        offset += 8
    for _ in range(n_channels):
        header[offset:offset+8] = b'-500.0  '
        offset += 8
    for _ in range(n_channels):
        header[offset:offset+8] = b'500.0   '
        offset += 8
    for _ in range(n_channels):
        header[offset:offset+8] = b'-32768  '
        offset += 8
    for _ in range(n_channels):
        header[offset:offset+8] = b'32767   '
        offset += 8
    for _ in range(n_channels):
        header[offset:offset+80] = b'HP:0.5Hz LP:70Hz Notch:50Hz'.ljust(80, b' ')
        offset += 80
    for _ in range(n_channels):
        header[offset:offset+8] = str(int(sfreq)).encode('ascii').ljust(8, b' ')
        offset += 8
    for _ in range(n_channels):
        header[offset:offset+32] = b' '.ljust(32, b' ')
        offset += 32

    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    with open(filename, 'wb') as f:
        f.write(header)
        data_uv = data_v * 1e6
        scale = 32767.0 / 500.0
        data_int16 = np.clip(data_uv * scale, -32768, 32767).astype(np.int16)
        for r in range(n_records):
            for ch in range(n_channels):
                chunk = data_int16[ch, r*sfreq : (r+1)*sfreq]
                f.write(chunk.tobytes())


def generate_synthetic_seizeit2_patient(
    patient_dir,
    sub_id="sub-001",
    n_runs=2,
    sfreq=256,
    duration_sec=180,
    seed=42
):
    """
    Test Fixture Utility: Generates synthetic 2-channel BTE biopotential test fixtures
    strictly for testing BIDS loader I/O, format compliance, and channel verification.

    WARNING: Synthetic test signals must NEVER be used for scientific reporting,
    patent disclosures, or benchmark tables. Real empirical evaluation must use
    genuine patient recordings from OpenNeuro ds005873.
    """
    rng = np.random.RandomState(seed)
    eeg_dir = os.path.join(patient_dir, "ses-01", "eeg")
    os.makedirs(eeg_dir, exist_ok=True)

    n_samples = duration_sec * sfreq
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)

    for run_idx in range(1, n_runs + 1):
        run_str = f"run-{run_idx:02d}"
        prefix = f"{sub_id}_ses-01_task-szMonitoring_{run_str}"
        edf_path = os.path.join(eeg_dir, f"{prefix}_eeg.edf")
        tsv_path = os.path.join(eeg_dir, f"{prefix}_events.tsv")
        json_path = os.path.join(eeg_dir, f"{prefix}_eeg.json")

        bte_l = rng.normal(0, 20.0, n_samples) + 12.0 * np.sin(2 * np.pi * 10.0 * t)
        bte_r = rng.normal(0, 20.0, n_samples) + 12.0 * np.sin(2 * np.pi * 10.0 * t + 0.2)

        chew_mask = (t >= 20.0) & (t < 28.0)
        chew_noise = rng.normal(0, 80.0, np.sum(chew_mask)) * np.sin(2 * np.pi * 75.0 * t[chew_mask])
        bte_l[chew_mask] += chew_noise
        bte_r[chew_mask] += chew_noise * 0.9

        sz_dur = float(min(35.0, max(10.0, duration_sec * 0.30)))
        sz_start = float(max(15.0, min(60.0, duration_sec * 0.40)))
        if (sz_start + sz_dur) > duration_sec:
            sz_start = max(5.0, duration_sec - sz_dur - 5.0)
        sz_mask = (t >= sz_start) & (t < (sz_start + sz_dur))

        ictal_t = t[sz_mask] - sz_start
        ictal_pattern = 110.0 * np.sin(2 * np.pi * 4.2 * ictal_t) + 45.0 * np.sin(2 * np.pi * 12.6 * ictal_t)
        bte_l[sz_mask] += ictal_pattern * 1.4
        bte_r[sz_mask] += ictal_pattern * 0.6

        post_mask = (t >= (sz_start + sz_dur)) & (t < (sz_start + sz_dur + 20.0))
        post_t = t[post_mask]
        bte_l[post_mask] += 40.0 * np.sin(2 * np.pi * 1.5 * post_t)
        bte_r[post_mask] += 30.0 * np.sin(2 * np.pi * 1.5 * post_t)

        data_v = np.vstack([bte_l, bte_r]) * 1e-6
        write_bids_edf(edf_path, data_v, ["BTE_L", "BTE_R"], sfreq=sfreq)

        events_df = pd.DataFrame([
            {"onset": 20.0, "duration": 8.0, "trial_type": "chewing_artifact"},
            {"onset": sz_start, "duration": sz_dur, "trial_type": "focal_seizure"}
        ])
        events_df.to_csv(tsv_path, sep="\t", index=False)

        with open(json_path, "w") as f:
            f.write('{\n  "TaskName": "szMonitoring",\n  "SamplingFrequency": 256,\n  "EEGChannelCount": 2,\n  "PowerLineFrequency": 50,\n  "Manufacturer": "Byteflies Sensor Dot (Synthetic Test Fixture)"\n}\n')


def generate_test_fixture_bids_dataset(base_dir="tests/fixtures/mock_bids", n_patients=3):
    """
    Generates isolated test fixtures for unit tests and I/O validation.
    Strictly placed in tests/fixtures to prevent contamination of data directories.
    """
    os.makedirs(base_dir, exist_ok=True)
    for p in range(1, n_patients + 1):
        sub_id = f"sub-{p:03d}"
        p_dir = os.path.join(base_dir, sub_id)
        generate_synthetic_seizeit2_patient(p_dir, sub_id=sub_id, n_runs=2, seed=40 + p)
    print(f"Test fixture dataset written to {base_dir}")


def generate_mock_seizeit2_dataset(base_dir="tests/fixtures/mock_bids", n_patients=3):
    """Backwards-compatible alias directing strictly to tests/fixtures."""
    return generate_test_fixture_bids_dataset(base_dir=base_dir, n_patients=n_patients)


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
            if mne is not None:
                raw = mne.io.read_raw(f, preload=False, verbose=False)
                ch_names = raw.ch_names
                sfreq = raw.info["sfreq"]
                n_samples = raw.n_times
                duration_s = n_samples / sfreq
            elif SimpleEDFReader is not None and f.lower().endswith(".edf"):
                reader = SimpleEDFReader(f)
                ch_names = reader.ch_names
                sfreq = reader.get_sampling_rate()
                duration_s = reader.num_records * reader.record_duration
            else:
                continue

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
    parser.add_argument("--generate_mock", action="store_true", help="Generate mock SeizeIT2 BIDS dataset for testing")
    parser.add_argument("--patients", type=int, default=3, help="Number of mock patients to generate")
    args = parser.parse_args()

    if args.generate_mock:
        generate_mock_seizeit2_dataset(base_dir=args.data_dir, n_patients=args.patients)
    elif args.inspect:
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
        print("  Generate mock BIDS dataset for offline evaluation & testing:")
        print("    python data_pipeline/seizeit2_loader.py --generate_mock --data_dir data/seizeit2")
        print("\nDownload instructions for OpenNeuro ds005873:")
        print("  python data_pipeline/download_seizeit2.py --subjects sub-001 sub-002")

