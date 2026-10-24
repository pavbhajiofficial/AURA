"""
firmware/capture_bench_cycles.py

Hardware Bench Profiling Tool:
Captures live ARM Cortex-M4 DWT_CYCCNT execution cycle logs from a physical
Seeed Studio XIAO nRF52840 development board running firmware/aura_edge_inference.

Honesty Guarantee:
- Connects exclusively to physical COM/serial ports.
- Parses live serial output produced by DWT hardware registers.
- If no physical development board is connected, exits with an honest notification
  rather than fabricating pseudo-hardware data.
"""

import sys
import os
import time
import argparse
import re

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None


def find_nrf52_ports():
    if serial is None:
        return []
    ports = serial.tools.list_ports.comports()
    candidates = []
    for p in ports:
        desc = (p.description or "").lower()
        mfg = (p.manufacturer or "").lower()
        # Look for Nordic, Seeed, or USB Serial Device
        if "seeed" in desc or "nrf" in desc or "nordic" in desc or "xiao" in desc:
            candidates.append(p.device)
        elif "usb serial" in desc:
            candidates.append(p.device)
    return candidates


def capture_cycles(port, baudrate=115200, duration_sec=30, out_csv="firmware/logs/bench_dwt_measured.csv"):
    if serial is None:
        print("[ERROR] pyserial is not installed. Install with: pip install pyserial")
        sys.exit(1)

    print(f"\nOpening serial connection to {port} @ {baudrate} baud...")
    try:
        ser = serial.Serial(port, baudrate, timeout=2.0)
    except Exception as e:
        print(f"[ERROR] Failed to open port {port}: {e}")
        return False

    records = []
    start_time = time.time()
    print(f"Listening for DWT cycle traces from Cortex-M4 for {duration_sec} seconds...")

    current_sample = {}
    try:
        while time.time() - start_time < duration_sec:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            # Ingesting window
            if ">>> Ingesting EEG Window:" in line:
                if current_sample and "total_cycles" in current_sample:
                    records.append(current_sample)
                current_sample = {"label": line.split(":")[-1].strip(), "timestamp": time.time() - start_time}

            # Wake gate bypass
            elif "[POWER SAVING]" in line and "FastGRNN Bypassed" in line:
                current_sample["exit_step"] = -1
                current_sample["total_cycles"] = 0
                current_sample["dwt_cycles"] = 0
                current_sample["fastgrnn_cycles"] = 0

            # Early exit step
            elif "[TIER 3 FastGRNN] : Streamed to Step" in line:
                match = re.search(r"Step (\d+)", line)
                if match:
                    current_sample["exit_step"] = int(match.group(1))

            # Total cycles
            elif "[TOTAL CYCLES]" in line:
                match = re.search(r"(\d+)\s+cycles", line)
                if match:
                    current_sample["total_cycles"] = int(match.group(1))

        if current_sample and "total_cycles" in current_sample:
            records.append(current_sample)

    finally:
        ser.close()

    if not records:
        print("[WARNING] No benchmark cycles captured over serial. Is the firmware running?")
        return False

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w") as f:
        f.write("# PHYSICAL BENCH MEASUREMENT: Captured from Seeed XIAO nRF52840 via ARM DWT_CYCCNT\n")
        f.write("sample_idx,label,exit_step,total_cycles,timestamp_sec\n")
        for idx, r in enumerate(records):
            f.write(f"{idx},{r.get('label', 'unknown')},{r.get('exit_step', 4)},{r.get('total_cycles', 0)},{r.get('timestamp', 0.0):.2f}\n")

    print(f"[SUCCESS] Recorded {len(records)} physical benchmark cycles to: {out_csv}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Capture live DWT cycle counts from physical Seeed XIAO nRF52840 board.")
    parser.add_argument("--port", type=str, default=None, help="COM port (e.g. COM7 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--duration", type=int, default=15, help="Capture duration in seconds (default: 15)")
    parser.add_argument("--out", type=str, default="firmware/logs/bench_dwt_measured.csv", help="Output CSV path")
    args = parser.parse_args()

    port = args.port
    if not port:
        candidates = find_nrf52_ports()
        if candidates:
            port = candidates[0]
            print(f"Auto-detected serial candidate: {port}")
        else:
            print("=" * 80)
            print("  AURA HARDWARE BENCH CAPTURE: NO PHYSICAL DEVELOPMENT BOARD DETECTED")
            print("=" * 80)
            print("No physical Seeed Studio XIAO nRF52840 development board was found on active USB ports.")
            print("In accordance with scientific and patent integrity standards:")
            print("  1. No synthetic pseudo-bench data will be fabricated.")
            print("  2. To record physical bench data, connect a XIAO nRF52840 board running")
            print("     'firmware/aura_edge_inference/aura_edge_inference.ino' via USB and specify:")
            print("       python firmware/capture_bench_cycles.py --port <COM_PORT>")
            print("  3. For architectural simulations, see 'firmware/logs/simulated_dwt_cyccnt_trace.csv'.")
            print("=" * 80)
            return

    capture_cycles(port, args.baud, args.duration, args.out)


if __name__ == "__main__":
    main()
