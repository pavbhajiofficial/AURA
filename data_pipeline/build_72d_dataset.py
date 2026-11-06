"""
data_pipeline/build_72d_dataset.py

Constructs and caches the synchronous bilateral 72-D temporal dataset for all
7 clinical SeizeIT2 recordings across 4 patients (sub-001, sub-002, sub-004, sub-011).

Key Pipeline Properties:
  1. Synchronous 2-channel temporal windows (Ch0: BTE, Ch1: CROSSTop) - channels are NEVER stacked sequentially.
  2. Real window timestamps (t_st = 0.0, 1.0, 2.0, ...) continuous within each recording.
  3. Ground-truth BIDS annotations with:
     - Hard labels (0: background, 1: seizure, -100: masked)
     - Soft targets: linear probability ramp from 0.0 to 1.0 over the first 15s after onset
     - Transition margin masking: +-30s around seizure boundaries
     - Semiology tags: extracted directly from BIDS events.tsv (e.g. hyperkinetic, tonic, non-motor)
     - Physical accelerometer motion veto where available
  4. Incremental per-recording caching + master bundle in data_pipeline/features_out/
"""

import os
import sys
import glob
import time
import mne
import numpy as np
import pandas as pd

sys.path.insert(0, "data_pipeline")
sys.path.insert(0, "classifier")

from bilateral_evolution_features import extract_recording_features
from temporal_model import apply_soft_labels_and_masking
from ad8232_emulation import AD8232FrontEndModel

CACHE_DIR = "data_pipeline/features_out"
MASTER_CACHE_PATH = os.path.join(CACHE_DIR, "seizeit2_72d_bilateral.npz")
DATA_DIR = "data/seizeit2"
PATIENT_IDS = ["sub-001", "sub-002", "sub-004", "sub-011"]


def parse_recording_events(events_tsv_path):
    """
    Parses BIDS events.tsv extracting seizure intervals, semiologies, and artifact intervals.
    """
    if not os.path.exists(events_tsv_path):
        return [], [], []

    df = pd.read_csv(events_tsv_path, sep="\t")
    seizure_intervals = []
    semiologies = []
    artifact_intervals = []

    for _, row in df.iterrows():
        onset = float(row["onset"])
        dur_val = row["duration"]
        if pd.isna(dur_val) or str(dur_val).strip() == "n/a":
            continue
        dur = float(dur_val)
        evt = str(row.get("eventType", "")).strip().lower()

        if "sz" in evt or "seiz" in evt:
            seizure_intervals.append((onset, onset + dur))
            semiologies.append(evt)
        elif "impd" in evt or "art" in evt or "mov" in evt:
            artifact_intervals.append((onset, onset + dur))

    return seizure_intervals, semiologies, artifact_intervals


def load_accelerometer_veto(pid, rec_id, n_windows, window_sec=4.0, stride_sec=1.0):
    """
    Loads physical 3D accelerometer data if present for this recording and computes
    high-motion veto mask (z-score > 4.0).
    """
    mov_pattern = os.path.join(DATA_DIR, pid, "ses-01", "mov", f"{rec_id.replace('_eeg', '_mov')}.edf")
    mov_files = glob.glob(mov_pattern)
    if not mov_files:
        return np.zeros(n_windows, dtype=bool), "none"

    try:
        raw_mov = mne.io.read_raw_edf(mov_files[0], preload=True, verbose=False)
        acc_picks = [ch for ch in raw_mov.ch_names if "ACC" in ch.upper()]
        if len(acc_picks) < 3:
            return np.zeros(n_windows, dtype=bool), "none"

        acc = raw_mov.get_data(picks=acc_picks[:3])
        fs_mov = raw_mov.info["sfreq"]
        mag = np.sqrt(np.sum(acc ** 2, axis=0))

        w_len = int(window_sec * fs_mov)
        step = int(stride_sec * fs_mov)
        acc_windows = (len(mag) - w_len) // step + 1

        motion_std = np.zeros(n_windows, dtype=np.float32)
        n_calc = min(n_windows, acc_windows)
        for i in range(n_calc):
            seg = mag[i * step : i * step + w_len]
            motion_std[i] = np.std(seg)

        cal_k = min(900, len(motion_std))
        med_m = np.median(motion_std[:cal_k])
        mad_m = np.median(np.abs(motion_std[:cal_k] - med_m)) * 1.4826
        if mad_m < 1e-4:
            mad_m = 1.0

        z_motion = (motion_std - med_m) / mad_m
        veto_mask = (z_motion > 4.0)
        return veto_mask, "physical_acc"
    except Exception:
        return np.zeros(n_windows, dtype=bool), "none"


def process_single_recording(pid, edf_path, afe):
    """Processes a single EEG recording, saving its cached npz."""
    rec_id = os.path.basename(edf_path).replace(".edf", "")
    single_cache = os.path.join(CACHE_DIR, f"rec_72d_{rec_id}.npz")

    if os.path.exists(single_cache):
        print(f"  [CACHE HIT] Loaded {rec_id} from {single_cache}", flush=True)
        cached = np.load(single_cache, allow_pickle=True)
        return rec_id, {k: cached[k] for k in cached.files}

    tsv_path = edf_path.replace("_eeg.edf", "_events.tsv")
    seizure_intervals, semiologies, artifact_intervals = parse_recording_events(tsv_path)

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    sfreq = raw.info["sfreq"]
    raw_data = raw.get_data() * 1e6  # uV
    dur_sec = raw_data.shape[1] / sfreq

    print(f"\nProcessing [{pid}] {rec_id} ({dur_sec:.1f}s / {dur_sec/3600.0:.2f}h, {len(seizure_intervals)} sz)...", flush=True)

    # AD8232 front-end emulation
    em0, _, _ = afe.emulate_channel(raw_data[0], add_noise=True, quantize=True)
    em1, _, _ = afe.emulate_channel(raw_data[1], add_noise=True, quantize=True)
    em_2ch = np.stack([em0, em1], axis=0)

    # 72-D feature extraction
    t0 = time.time()
    feats, w_times = extract_recording_features(em_2ch, fs=sfreq, window_sec=4.0, stride_sec=1.0)
    elapsed = time.time() - t0
    print(f"  Extracted {len(feats)} windows in {elapsed:.1f}s ({elapsed/max(1, len(feats))*1000:.2f} ms/win)", flush=True)

    # Hard labels
    hard_labels = np.zeros(len(w_times), dtype=np.int64)
    for onset, offset in seizure_intervals:
        sz_mask = (w_times >= onset) & (w_times <= offset)
        hard_labels[sz_mask] = 1

    for a_st, a_en in artifact_intervals:
        art_mask = (w_times >= a_st) & (w_times <= a_en)
        hard_labels[art_mask] = -100

    # Soft targets & boundary masking
    soft_targets, valid_mask = apply_soft_labels_and_masking(
        hard_labels, w_times, seizure_intervals, ramp_sec=15.0, margin_sec=30.0
    )

    # Accelerometer veto
    veto_mask, veto_mode = load_accelerometer_veto(pid, rec_id, len(w_times))

    # Raw line lengths for E0
    raw_ll0 = feats[:, 0]
    raw_ll1 = feats[:, 36]
    afe_ll = np.stack([raw_ll0, raw_ll1], axis=1)

    rec_dict = {
        "patient_id": pid,
        "rec_id": rec_id,
        "feats": feats.astype(np.float32),
        "w_times": w_times.astype(np.float64),
        "hard_labels": hard_labels.astype(np.int64),
        "soft_targets": soft_targets.astype(np.float32),
        "valid_mask": valid_mask.astype(bool),
        "seizure_intervals": np.array(seizure_intervals, dtype=np.float64) if seizure_intervals else np.zeros((0, 2)),
        "semiologies": np.array(semiologies, dtype=object),
        "veto_mask": veto_mask.astype(bool),
        "veto_mode": veto_mode,
        "afe_ll": afe_ll.astype(np.float32),
        "dur_sec": float(dur_sec)
    }

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(single_cache, **rec_dict)
    print(f"  [SAVED] {single_cache}", flush=True)

    return rec_id, rec_dict


def build_and_cache_dataset(force_recompute=False):
    """
    Builds the dataset across all 7 recordings and produces MASTER_CACHE_PATH.
    """
    if os.path.exists(MASTER_CACHE_PATH) and not force_recompute:
        print(f"Loading master 72-D dataset from: {MASTER_CACHE_PATH}", flush=True)
        return np.load(MASTER_CACHE_PATH, allow_pickle=True)["recordings_data"].item()

    print("=" * 80, flush=True)
    print("  BUILDING 72-D BILATERAL DATASET FOR 7 SEIZEIT2 RECORDINGS", flush=True)
    print("=" * 80, flush=True)

    afe = AD8232FrontEndModel(
        sample_rate_hz=256.0,
        gain_v_v=1100.0,
        hp_cutoff_hz=0.5,
        lp_cutoff_hz=40.0,
        input_noise_rms_uv=2.8,
        adc_bits=12,
        seed=42
    )

    t_start = time.time()
    all_recordings = {}
    total_hours = 0.0
    total_seizures = 0

    for pid in PATIENT_IDS:
        p_dir = os.path.join(DATA_DIR, pid, "ses-01", "eeg")
        if not os.path.exists(p_dir):
            continue
        edf_files = sorted(glob.glob(os.path.join(p_dir, "*_eeg.edf")))

        for edf_path in edf_files:
            rec_id, r_dict = process_single_recording(pid, edf_path, afe)
            all_recordings[rec_id] = r_dict
            total_hours += float(r_dict["dur_sec"]) / 3600.0
            total_seizures += len(r_dict["seizure_intervals"])

    np.savez_compressed(MASTER_CACHE_PATH, recordings_data=all_recordings)
    total_elapsed = time.time() - t_start

    print("=" * 80, flush=True)
    print(f"[COMPLETE] Built {len(all_recordings)} recordings ({total_hours:.2f} h, {total_seizures} seizures) in {total_elapsed:.1f}s", flush=True)
    print(f"Master bundle saved to: {MASTER_CACHE_PATH}", flush=True)
    print("=" * 80, flush=True)

    return all_recordings


if __name__ == "__main__":
    build_and_cache_dataset(force_recompute=False)
