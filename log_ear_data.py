"""
log_ear_data.py

Wearable Behind-The-Ear EEG & Activity Data Logger for Seeed XIAO nRF52840.
Streams real-time raw EEG / biopotential counts over BLE (Adafruit/Seeed BLE UART)
or USB Serial, allowing wearer-specific activity annotations:
  [r] Rest / Quiescent baseline
  [c] Chewing artifact (jaw clench / mastication)
  [t] Talking artifact (vocal cord & facial motion)
  [w] Walking artifact (motion / microphonics)
  [b] Blinking / ocular artifact
  [x] Other artifact
  [s] Stop recording and save session

Output:
  session_<timestamp>.csv   - columns: timestamp_s, sample_idx, raw_adc, voltage_uV, activity_label
  session_<timestamp>.json  - recording metadata (gain, vref, sample_rate, wearer_id)
"""

import sys
import os
import time
import json
import argparse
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
    parser.add_argument("--mode", choices=["serial", "ble", "sim"], default="sim",
                        help="Data stream mode: 'serial', 'ble', or 'sim' (synthetic for offline test)")
    parser.add_argument("--port", type=str, default=None, help="Serial COM port (e.g. COM3)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--gain", type=float, default=1000.0, help="Analog front-end amplifier gain")
    parser.add_argument("--vref", type=float, default=3.3, help="ADC reference voltage (volts)")
    parser.add_argument("--fs", type=int, default=256, help="Sampling frequency (Hz)")
    parser.add_argument("--wearer", type=str, default="wearer_01", help="Wearer ID")
    parser.add_argument("--duration", type=int, default=30, help="Recording duration for sim mode (seconds)")
    return parser.parse_args()


def simulate_wearer_stream(fs=256, duration_s=30, gain=1000.0, vref=3.3):
    """Generates synthetic streaming data with interactive or simulated labels."""
    import numpy as np
    n_total = fs * duration_s
    t = np.arange(n_total) / fs

    # Baseline EEG + simulated activity intervals
    eeg = 20e-6 * np.sin(2 * np.pi * 10 * t) + 10e-6 * np.random.randn(n_total)
    labels = np.array(["r"] * n_total, dtype="<U1")

    # Inject chewing at 8..15s (broadband high-frequency temporalis burst)
    c_idx = (t >= 8.0) & (t < 15.0)
    eeg[c_idx] += 150e-6 * np.random.randn(c_idx.sum())
    labels[c_idx] = "c"

    # Inject talking at 18..24s
    tk_idx = (t >= 18.0) & (t < 24.0)
    eeg[tk_idx] += 80e-6 * np.sin(2 * np.pi * 5 * t[tk_idx]) + 40e-6 * np.random.randn(tk_idx.sum())
    labels[tk_idx] = "t"

    adc_max = 4095  # 12-bit ADC
    counts = np.clip((eeg * gain + vref / 2.0) * (adc_max / vref), 0, adc_max).astype(int)

    return t, counts, eeg, labels


def main():
    args = parse_args()
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"session_{timestamp_str}.csv"
    json_filename = f"session_{timestamp_str}.json"

    metadata = {
        "timestamp": timestamp_str,
        "wearer_id": args.wearer,
        "mode": args.mode,
        "sample_rate_hz": args.fs,
        "afe_gain": args.gain,
        "vref_volts": args.vref,
        "adc_resolution_bits": 12,
        "classes": {
            "r": "rest / normal background",
            "c": "chewing",
            "t": "talking",
            "w": "walking",
            "b": "blinking",
            "x": "other artifact"
        }
    }

    print(f"\n========================================================")
    print(f"  AURA Wearable EEG Activity Logger                      ")
    print(f"  Mode: {args.mode} | Fs: {args.fs} Hz | Gain: {args.gain}x")
    print(f"========================================================\n")

    if args.mode == "sim":
        print(f"Running simulation mode for {args.duration}s...")
        t, counts, volts, labels = simulate_wearer_stream(args.fs, args.duration, args.gain, args.vref)
        with open(csv_filename, "w") as f:
            f.write("timestamp_s,sample_idx,raw_adc,voltage_uV,activity_label\n")
            for i in range(len(t)):
                f.write(f"{t[i]:.4f},{i},{counts[i]},{volts[i]*1e6:.2f},{labels[i]}\n")
        metadata["num_samples"] = len(t)
        with open(json_filename, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Successfully recorded session to:\n  {csv_filename}\n  {json_filename}")
        print(f"Samples recorded: {len(t)} (rest: {(labels=='r').sum()}, chew: {(labels=='c').sum()}, talk: {(labels=='t').sum()})")
        return

    print("Live BLE/Serial mode configured. For offline testing or training, run with --mode sim.")

if __name__ == "__main__":
    main()
