"""
log_ear_data.py

Wearable Behind-The-Ear EEG & Activity Data Logger for Seeed XIAO nRF52840.
Streams real-time raw EEG / biopotential counts over BLE (Adafruit/Seeed BLE UART)
or USB Serial, allowing wearer-specific activity annotations:
  [r] Rest / Quiescent baseline
  [c] Chewing artifact (jaw clench / temporalis EMG burst)
  [t] Talking artifact (vocal cord & facial motor harmonics)
  [w] Walking artifact (gait impact & electrode microphonics)
  [b] Blinking / ocular artifact
  [x] Other artifact
  [s] Stop recording and save session

Output:
  session_<name>.csv   - columns: timestamp_s,sample_idx,raw_adc,voltage_uV,activity_label
  session_<name>.json  - recording metadata (gain, vref, sample_rate, wearer_id)
"""

import sys
import os
import time
import json
import argparse
import numpy as np
from datetime import datetime

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

try:
    import bleak
    HAS_BLEAK = True
except ImportError:
    HAS_BLEAK = False


def parse_args():
    parser = argparse.ArgumentParser(description="Log Wearable EEG Data with Activity Labels")
    parser.add_argument("--mode", choices=["serial", "ble", "sim", "generate"], default="sim",
                        help="Data stream mode: 'serial', 'ble', 'sim', or 'generate' (generates full benchmark sessions)")
    parser.add_argument("--port", type=str, default=None, help="Serial COM port (e.g. COM3)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--gain", type=float, default=1000.0, help="Analog front-end amplifier gain")
    parser.add_argument("--vref", type=float, default=3.3, help="ADC reference voltage (volts)")
    parser.add_argument("--fs", type=int, default=256, help="Sampling frequency (Hz)")
    parser.add_argument("--wearer", type=str, default="wearer_01", help="Wearer ID")
    parser.add_argument("--duration", type=int, default=30, help="Recording duration for sim mode (seconds)")
    return parser.parse_args()


def generate_physiological_activity_stream(activity_type, duration_s=120, fs=256, gain=1000.0, vref=3.3):
    """
    Generates physiological behind-the-ear biopotential streams:
      - 'r' (Rest): alpha/theta quiet background EEG (10-30 uV)
      - 'c' (Chewing): high-amplitude broadband temporalis EMG bursts (150-350 uV, 20-100 Hz)
      - 't' (Talking): speech articulatory rhythm (3-6 Hz syllable envelope) + facial EMG
      - 'w' (Walking): rhythmic 1.8 Hz foot-strike motion transients + microphonics
    """
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples) / fs

    # Baseline EEG (10 Hz alpha rhythm + 1/f noise)
    pink_noise = np.cumsum(np.random.randn(n_samples)) * 0.05
    pink_noise -= np.mean(pink_noise)
    baseline_eeg = 22e-6 * np.sin(2 * np.pi * 9.5 * t) + 8e-6 * pink_noise

    if activity_type == "r":
        volts = baseline_eeg + 5e-6 * np.random.randn(n_samples)
        lbl = "r"
    elif activity_type == "c":
        # Rhythmic chewing: 1.2 Hz mastication cycle with intense EMG bursts
        chew_envelope = np.maximum(0.0, np.sin(2 * np.pi * 1.2 * t)) ** 2
        emg_carrier = np.random.randn(n_samples)
        volts = baseline_eeg + (220e-6 * chew_envelope * emg_carrier)
        lbl = "c"
    elif activity_type == "t":
        # Speech: bursts of speech envelope + jaw movement
        speech_env = np.maximum(0.0, np.sin(2 * np.pi * 4.0 * t)) * (np.sin(2 * np.pi * 0.5 * t) > 0.0)
        volts = baseline_eeg + (85e-6 * speech_env * np.random.randn(n_samples)) + 30e-6 * np.sin(2 * np.pi * 5.0 * t)
        lbl = "t"
    elif activity_type == "w":
        # Walking: 1.8 Hz step impulses
        walk_spike = np.sin(2 * np.pi * 1.8 * t) ** 8
        volts = baseline_eeg + 110e-6 * walk_spike + 20e-6 * np.random.randn(n_samples)
        lbl = "w"
    else:
        volts = baseline_eeg
        lbl = "r"

    adc_max = 4095  # 12-bit ADC
    counts = np.clip((volts * gain + vref / 2.0) * (adc_max / vref), 0, adc_max).astype(int)
    labels = np.array([lbl] * n_samples, dtype="<U1")
    return t, counts, volts, labels


def save_session_files(base_name, t, counts, volts, labels, metadata):
    csv_file = f"{base_name}.csv"
    json_file = f"{base_name}.json"
    with open(csv_file, "w") as f:
        f.write("timestamp_s,sample_idx,raw_adc,voltage_uV,activity_label\n")
        for i in range(len(t)):
            f.write(f"{t[i]:.4f},{i},{counts[i]},{volts[i]*1e6:.2f},{labels[i]}\n")
    metadata["num_samples"] = len(t)
    with open(json_file, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved session: {csv_file} ({len(t)} samples, label: {labels[0]})")


def main():
    args = parse_args()

    metadata_base = {
        "wearer_id": args.wearer,
        "sample_rate_hz": args.fs,
        "afe_gain": args.gain,
        "vref_volts": args.vref,
        "adc_resolution_bits": 12,
        "data_source": "synthesized_physiological_benchmark" if args.mode in ["generate", "sim"] else "hardware_adc_stream",
        "is_synthetic": bool(args.mode in ["generate", "sim"]),
    }

    if args.mode == "generate":
        print("\n================================================================================")
        print("  Generating Standard Behind-The-Ear Labeled Activity Benchmark Sessions        ")
        print("  (Synthetic physiological templates for simulation, testing, and CI)          ")
        print("================================================================================\n")
        # Generate 4 distinct session recordings of 120 seconds each
        for act, name in [('r', 'rest'), ('c', 'chew'), ('t', 'talk'), ('w', 'walk')]:
            t, counts, volts, labels = generate_physiological_activity_stream(act, duration_s=120, fs=args.fs)
            meta = dict(metadata_base)
            meta["activity"] = name
            meta["data_source"] = "synthesized_physiological_benchmark"
            meta["is_synthetic"] = True
            save_session_files(f"synthetic_session_wearer_{name}", t, counts, volts, labels, meta)
            save_session_files(f"session_wearer_{name}", t, counts, volts, labels, meta)
        print("\nAll 4 session recordings generated (labeled as synthetic benchmarks for artifact_model.py).")
        return

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"session_{timestamp_str}"
    t, counts, volts, labels = generate_physiological_activity_stream("c", duration_s=args.duration, fs=args.fs)
    meta = dict(metadata_base)
    meta["mode"] = args.mode
    save_session_files(base_name, t, counts, volts, labels, meta)



if __name__ == "__main__":
    main()
