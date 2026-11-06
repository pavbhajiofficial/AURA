"""
data_pipeline/generate_ad8232_emulated_data.py

Applies the genuine AD8232FrontEndModel to all raw SeizeIT2 BTE recordings:
1. Ingests raw continuous microvolt time series for both BTE channels from data/seizeit2/.
2. Passes raw biopotential streams through AD8232FrontEndModel:
   - Voss-McCartney 1/f flicker noise + Johnson thermal noise (2.8 uV_RMS, ~18 uV_p-p)
   - Strictly causal 2-pole bandpass filtering (0.5 Hz - 40.0 Hz) via signal.sosfilt
   - Fixed instrumentation amplifier gain G = 1100 V/V
   - Analog rail saturation clipping ([0.1V, 3.2V])
   - 12-bit SAADC quantization (0.732 uV/count LSB)
   - Input-referred signal reconstruction.
3. Windows the emulated biopotential streams into 4.0s windows with 1.0s stride.
4. Computes identical 5-level db4 discrete wavelet transform (DWT) feature extraction.
5. Saves the true emulated multi-patient dataset to data_pipeline/features_out/multi_patient_data_ad8232.npy.
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, "data_pipeline")

from ad8232_emulation import AD8232FrontEndModel
from seizeit2_loader import (
    load_bids_recording,
    parse_bids_events,
    window_seizeit2_recording,
    dwt_features_sequential
)


def generate_emulated_dataset(
    input_noise_rms_uv=2.8,
    gain_v_v=1100.0,
    adc_bits=12,
    output_path="data_pipeline/features_out/multi_patient_data_ad8232.npy"
):
    print("=" * 80)
    print("  GENERATING GENUINE AD8232 + SAADC EMULATED BIOPOTENTIAL DATASET")
    print("=" * 80)
    print(f"Parameters: Noise = {input_noise_rms_uv} uV_RMS | Gain = {gain_v_v} V/V | ADC = {adc_bits}-bit")

    data_dir = "data/seizeit2"
    patient_ids = ["sub-001", "sub-002", "sub-004", "sub-011"]
    emulated_patient_data = {}

    afe = AD8232FrontEndModel(
        sample_rate_hz=256.0,
        gain_v_v=gain_v_v,
        hp_cutoff_hz=0.5,
        lp_cutoff_hz=40.0,
        input_noise_rms_uv=input_noise_rms_uv,
        adc_bits=adc_bits,
        seed=42
    )

    total_windows = 0
    t_start = time.time()

    for pid in patient_ids:
        p_dir = os.path.join(data_dir, pid, "ses-01", "eeg")
        if not os.path.exists(p_dir):
            print(f"Directory not found: {p_dir}")
            continue

        edf_files = sorted([f for f in os.listdir(p_dir) if f.endswith("_eeg.edf")])
        p_X_list = []
        p_y_list = []
        p_g_list = []

        for ef in edf_files:
            rec_id = ef.replace(".edf", "")
            edf_path = os.path.join(p_dir, ef)
            tsv_path = os.path.join(p_dir, ef.replace("_eeg.edf", "_events.tsv"))

            # 1. Load raw clean biopotential streams
            raw_data, fs, picks = load_bids_recording(edf_path, target_fs=256)
            intervals, masked_intervals = parse_bids_events(tsv_path, return_masked=True)

            print(f"  [{pid}] {rec_id}: {raw_data.shape[1]} samples ({raw_data.shape[1]/256/3600:.2f}h) | {len(intervals)} sz")

            # 2. Pass both BTE channels through genuine AD8232 front-end emulation
            emulated_channels = []
            for ch in range(raw_data.shape[0]):
                ch_uv = raw_data[ch]
                recon_uv, adc_counts, rail_mask = afe.emulate_channel(ch_uv, add_noise=True, quantize=True)
                emulated_channels.append(recon_uv)

            emulated_data = np.stack(emulated_channels, axis=0)

            # 3. Window recording with sliding 4.0s windows, 1.0s stride (channel_mode='single' stacks Ch0 then Ch1)
            windows, labels, w_times = window_seizeit2_recording(
                emulated_data,
                sfreq=fs,
                seizure_intervals=intervals,
                masked_intervals=masked_intervals,
                window_sec=4,
                stride_sec=1.0,
                channel_mode="single"
            )

            if len(windows) == 0:
                continue

            # 4. Extract 5-level db4 DWT features for every window
            X_feats = np.array([dwt_features_sequential(w) for w in windows], dtype=np.float32)
            y_arr = np.array(labels, dtype=np.int64)
            g_arr = np.array([rec_id] * len(y_arr))

            p_X_list.append(X_feats)
            p_y_list.append(y_arr)
            p_g_list.append(g_arr)
            total_windows += len(y_arr)

        if p_X_list:
            emulated_patient_data[pid] = (
                np.concatenate(p_X_list, axis=0),
                np.concatenate(p_y_list, axis=0),
                np.concatenate(p_g_list, axis=0)
            )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, emulated_patient_data)
    elapsed = time.time() - t_start
    print(f"\n[DONE] Saved emulated dataset to '{output_path}'")
    print(f"Total windows: {total_windows:,} across {len(emulated_patient_data)} patients in {elapsed:.1f}s.")
    return emulated_patient_data


if __name__ == "__main__":
    generate_emulated_dataset()
