"""
data_pipeline/windowing.py

Loads CHB-MIT EEG files, chops them into fixed-length windows, and labels
each window as seizure/normal using the dataset's own annotation files.
Feature extraction itself lives in features.py -- this file only handles
I/O, slicing, and labeling.
"""

import os
import glob
import re
import warnings
import numpy as np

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

try:
    from features import (
        dwt_features_flat, dwt_features_sequential, fit_normalizer, apply_normalizer, OnlineNormalizer
    )
except ImportError:
    from data_pipeline.features import (
        dwt_features_flat, dwt_features_sequential, fit_normalizer, apply_normalizer, OnlineNormalizer
    )

warnings.filterwarnings("ignore", message="Channel names are not unique")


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
        tokens = block.split()
        if not tokens or tokens[0] != target_filename:
            continue
        starts = re.findall(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", block)
        for st, en in zip(starts, ends):
            intervals.append((int(st), int(en)))
    return intervals


# Clinical scalp EEG proxy channels proximate to the ear (T7-P7, T8-P8, FT9-FT10):
# T7-P7: Left temporal-parietal scalp proxy proximate to left ear (primary wearable proxy)
# T8-P8: Right temporal-parietal scalp proxy proximate to right ear
# Note: T7-P7 and T8-P8 are standard 10-20 scalp positions above and behind the ear.
# While used in the literature as an accessible non-invasive proxy for wearable BTE EEG,
# they record from scalp rather than true mastoid/concha contact sites.
# Duplicate channels (such as MNE's T8-P8-1) are explicitly excluded.
BTE_CHANNEL_CANDIDATES = ["T7-P7", "T8-P8-0", "T8-P8", "FT9-FT10"]


def load_edf(filepath, channel_mode="bte"):
    """
    Load one EDF file.
    If channel_mode in ('bte', 'single_bte'):
        Extracts exclusively a single ear proxy channel pair (primary: T7-P7 for left ear,
        fallback to T8-P8-0 or T8-P8 for right ear) to faithfully model a single wearable device.
    Elif channel_mode == 'bilateral_bte':
        Extracts bilateral ear proxy channels (T7-P7 and at most one T8-P8, never duplicate T8-P8-1).
    Else:
        Loads all channels.
    """
    if SimpleEDFReader is not None and filepath.lower().endswith(".edf"):
        reader = SimpleEDFReader(filepath)
        sfreq = reader.get_sampling_rate()
        ch_names = reader.ch_names
        getter = lambda pks: reader.read_channels(pks)[0]
    elif mne is not None:
        raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
        sfreq = raw.info["sfreq"]
        ch_names = raw.ch_names
        getter = lambda pks: raw.get_data(picks=pks)
    else:
        raise ImportError("Neither SimpleEDFReader nor MNE is available to read EDF files.")

    if channel_mode in ("bte", "single_bte"):
        # Single ear proxy pair modeling a single wearable BTE device
        picks = []
        if "T7-P7" in ch_names:
            picks = ["T7-P7"]
        elif "T8-P8-0" in ch_names:
            picks = ["T8-P8-0"]
        elif "T8-P8" in ch_names:
            picks = ["T8-P8"]
        elif "FT9-FT10" in ch_names:
            picks = ["FT9-FT10"]
        else:
            for c in ch_names:
                if "T7" in c or "T8" in c:
                    picks = [c]
                    break
        if picks:
            data = getter(picks)
            return data, sfreq, picks
    elif channel_mode == "bilateral_bte":
        picks = []
        if "T7-P7" in ch_names:
            picks.append("T7-P7")
        for right_cand in ["T8-P8-0", "T8-P8"]:
            if right_cand in ch_names:
                picks.append(right_cand)
                break
        if picks:
            data = getter(picks)
            try:
                from preprocessing import clean_biopotential_stream, ensure_microvolts
            except ImportError:
                from data_pipeline.preprocessing import clean_biopotential_stream, ensure_microvolts
            data = clean_biopotential_stream(ensure_microvolts(data), fs=sfreq)
            return data, sfreq, picks
    data = getter(ch_names)
    try:
        from preprocessing import clean_biopotential_stream, ensure_microvolts
    except ImportError:
        from data_pipeline.preprocessing import clean_biopotential_stream, ensure_microvolts
    data = clean_biopotential_stream(ensure_microvolts(data), fs=sfreq)
    return data, sfreq, ch_names


def window_and_label(data, sfreq, seizure_intervals, window_sec=4, stride_sec=1.0, channel_mode="bte"):
    """
    Slice into fixed-length windows (with configurable stride/overlap);
    label 1 if it overlaps a seizure interval.
    When stride_sec < window_sec (e.g. stride_sec=1.0 with window_sec=4), windows overlap,
    generating ~4x more seizure samples and enabling low-latency (1.0s) real-time inference.
    When channel_mode == 'bte', slices each proximate ear channel independently,
    producing single-channel (1, n_samples) ear windows.
    """
    window_size = int(window_sec * sfreq)
    step_size = int(stride_sec * sfreq) if stride_sec is not None else window_size
    n_samples = data.shape[1]
    if n_samples < window_size:
        return [], []
    n_windows = (n_samples - window_size) // step_size + 1
    n_channels = data.shape[0]

    windows, labels = [], []
    for ch_idx in range(n_channels):
        ch_data = data[ch_idx:ch_idx+1, :]
        for i in range(n_windows):
            start_sample = i * step_size
            end_sample = start_sample + window_size
            window = ch_data[:, start_sample:end_sample]

            t_start, t_end = start_sample / sfreq, end_sample / sfreq
            label = 0
            for (s_start, s_end) in seizure_intervals:
                if t_start < s_end and t_end > s_start:
                    label = 1
                    break

            windows.append(window)
            labels.append(label)

    return windows, labels


def build_dataset(edf_path, summary_path, window_sec=4, stride_sec=1.0, feature_fn=dwt_features_flat, channel_mode="bte"):
    """
    Full pipeline for one file: load -> window+label -> extract features.
    Pass feature_fn=dwt_features_sequential to get RNN/FastGRNN-ready output.
    """
    filename = os.path.basename(edf_path)
    data, sfreq, ch_picks = load_edf(edf_path, channel_mode=channel_mode)
    seizure_intervals = parse_summary_file(summary_path, filename)
    windows, labels = window_and_label(data, sfreq, seizure_intervals, window_sec=window_sec,
                                       stride_sec=stride_sec, channel_mode=channel_mode)

    X = [feature_fn(w) for w in windows]
    y = labels
    return np.array(X), np.array(y)


def build_multi_file_dataset(edf_paths, summary_path, window_sec=4, stride_sec=1.0, channel_mode="bte"):
    flat_parts, seq_parts, y_parts, group_parts = [], [], [], []
    for path in edf_paths:
        name = os.path.basename(path)
        if not os.path.exists(path):
            print(f"  SKIP {name}: file not found")
            continue
        try:
            data, sfreq, ch_picks = load_edf(path, channel_mode=channel_mode)
        except Exception as e:
            print(f"  SKIP {name}: unreadable ({type(e).__name__}) -- likely an incomplete download")
            continue
        intervals = parse_summary_file(summary_path, name)
        windows, labels = window_and_label(data, sfreq, intervals, window_sec=window_sec,
                                           stride_sec=stride_sec, channel_mode=channel_mode)
        flat_parts.append(np.array([dwt_features_flat(w) for w in windows]))
        seq_parts.append(np.array([dwt_features_sequential(w) for w in windows]))
        y_parts.append(np.array(labels))
        group_parts.append(np.array([name] * len(labels)))
        print(f"  {name}: {len(labels)} single-ear windows (stride {stride_sec}s) across BTE proxy channels {ch_picks}, "
              f"{int(sum(labels))} seizure windows (seizures at {intervals})")
    if not y_parts:
        raise RuntimeError("No EDF files could be loaded -- check data/chb01/")
    return (np.concatenate(flat_parts), np.concatenate(seq_parts),
            np.concatenate(y_parts), np.concatenate(group_parts))



if __name__ == "__main__":
    import argparse
    from seizeit2_loader import build_seizeit2_patient_dataset, generate_mock_seizeit2_dataset

    parser = argparse.ArgumentParser(description="Feature Extraction & Windowing for Wearable EEG")
    parser.add_argument("--dataset", type=str, default="seizeit2", choices=["seizeit2", "chbmit"], help="Target dataset (default: seizeit2)")
    parser.add_argument("--data_dir", type=str, default="data/seizeit2", help="Path to dataset")
    parser.add_argument("--channel_mode", type=str, default="single", choices=["single", "bilateral"], help="Channel mode")
    args = parser.parse_args()

    os.makedirs("data_pipeline/features_out", exist_ok=True)

    sub_dirs = sorted(glob.glob(os.path.join(args.data_dir, "sub-*"))) if os.path.exists(args.data_dir) else []

    if args.dataset == "seizeit2" and sub_dirs:
        print(f"Building SeizeIT2 Wearable BTE Feature Set from {len(sub_dirs)} clinical subjects...")
        X_flat_list, X_seq_list, y_list, g_list = [], [], [], []

        for s_dir in sub_dirs:
            X_s, y_s, g_s = build_seizeit2_patient_dataset(
                s_dir,
                channel_mode=args.channel_mode,
                feature_mode="sequential"
            )
            if X_s is not None and len(y_s) > 0:
                X_seq_list.append(X_s)
                X_flat_list.append(X_s.reshape(len(X_s), -1))
                y_list.append(y_s)
                g_list.append(g_s)

        X_flat = np.concatenate(X_flat_list)
        X_seq_raw = np.concatenate(X_seq_list)
        y = np.concatenate(y_list)
        groups = np.concatenate(g_list)
    else:
        if args.dataset == "seizeit2":
            print(f"Notice: No clinical SeizeIT2 recordings found in '{args.data_dir}'.")
            print("  To download genuine clinical subjects from OpenNeuro ds005873, run:")
            print("    python data_pipeline/download_seizeit2.py --subjects sub-001 sub-002")
            print("  Processing real clinical CHB-MIT proxy recordings from data/chb01 instead...")

        DATA_DIR = "data/chb01"
        SUMMARY_PATH = f"{DATA_DIR}/chb01-summary.txt"
        available_files = [f for f in ["chb01_03.edf", "chb01_04.edf", "chb01_15.edf"] if os.path.exists(f"{DATA_DIR}/{f}")]

        print(f"Building real CHB-MIT proxy feature set from {available_files}:")
        X_flat, X_seq_raw, y, groups = build_multi_file_dataset(
            [f"{DATA_DIR}/{f}" for f in available_files], SUMMARY_PATH
        )

    mean, std = fit_normalizer(X_seq_raw)
    X_seq = apply_normalizer(X_seq_raw, mean, std)

    # Mechanism 1: Self-calibrating online normalization (causal per recording)
    online_parts = []
    for g in np.unique(groups):
        mask = (groups == g)
        raw_g = X_seq_raw[mask]
        y_g = y[mask]
        norm = OnlineNormalizer(mean, std)
        normed_g = norm.transform_sequence(raw_g, y_g == 0)
        online_parts.append(normed_g)
    X_seq_online = np.concatenate(online_parts)

    np.save("data_pipeline/features_out/X_flat.npy", X_flat)
    np.save("data_pipeline/features_out/X_seq_raw.npy", X_seq_raw)
    np.save("data_pipeline/features_out/X_seq.npy", X_seq)
    np.save("data_pipeline/features_out/X_seq_online.npy", X_seq_online)
    np.save("data_pipeline/features_out/y.npy", y)
    np.save("data_pipeline/features_out/groups.npy", groups)
    np.savez("data_pipeline/features_out/norm_stats.npz", mean=mean, std=std)

    print("\nFeature Extraction Complete:")
    print("  Dataset   :", args.dataset.upper(), ("(Wearable BTE)" if args.dataset == "seizeit2" else "(Scalp Proxy)"))
    print("  Flat      :", X_flat.shape, "| seizure windows:", int(y.sum()), "/", len(y))
    print("  Sequential:", X_seq.shape)
    print("Saved raw, frozen, and online normalized features to data_pipeline/features_out/")
