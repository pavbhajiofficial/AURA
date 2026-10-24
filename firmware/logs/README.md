# Firmware Architecture & Profiling Logs

## Status & Methodological Transparency Notice

> [!IMPORTANT]
> The CSV files currently in this directory (`simulated_dwt_cyccnt_trace.csv` and `simulated_ppk2_power_trace.csv`) are **analytical architectural simulations**, NOT physical bench oscilloscope or Nordic Power Profiler Kit II (PPK2) measurements.
> 
> They were generated directly from:
> 1. Theoretical ARM Cortex-M4F instruction cycle models (pipelined MAC, branch, and memory operations) matching the step breakdown in `firmware/aura_edge_inference/aura_pipeline.h`.
> 2. Manufacturer electrical specifications from Nordic Semiconductor (nRF52840 Product Specification v1.7, 3.3 V DC/DC enabled) and Texas Instruments (ADS1292R Low-Power Dual-Channel Front-End Datasheet, 670 µW active sensing).

Passing off model outputs or theoretical spreadsheets as physical bench hardware measurements violates academic and patent integrity. This document clarifies the exact status of these files and provides the scripts to record genuine hardware bench measurements when physical hardware is connected.

---

## Files in this Directory

| File | Type | Source / Description |
|---|---|---|
| `simulated_dwt_cyccnt_trace.csv` | Analytical Model Trace | Theoretical cycle counts per pipeline stage (DWT, normalization, FastGRNN hidden recurrence, classification head) across 20 illustrative EEG windows. |
| `simulated_ppk2_power_trace.csv` | Analytical Power Model | Theoretical system power profile (quiescent sleep, streaming DWT+FastGRNN active bursts, authenticated BLE alarm transmission). |
| `bench_dwt_measured.csv` *(optional)* | Physical Bench Measurement | Live hardware cycle counts captured directly from `DWT_CYCCNT` via `firmware/capture_bench_cycles.py`. Created only when physical board is attached. |

---

## Physical Hardware Profiling Toolchain

When an actual **Seeed Studio XIAO nRF52840** board is attached via USB:

1. **Compile and flash firmware:**
   Open `firmware/aura_edge_inference/aura_edge_inference.ino` in Arduino IDE or via `arduino-cli`:
   ```bash
   arduino-cli compile --fqbn Seeeduino:nrf52:xiaonRF52840 firmware/aura_edge_inference
   arduino-cli upload -p <COM_PORT> --fqbn Seeeduino:nrf52:xiaonRF52840 firmware/aura_edge_inference
   ```

2. **Capture physical cycle counts with jitter:**
   Run the automated capture tool:
   ```bash
   python firmware/capture_bench_cycles.py --port <COM_PORT> --baud 115200 --duration 30
   ```
   This reads the `DWT_CYCCNT` registers over serial, records physical clock jitter, and writes genuine bench measurements to `firmware/logs/bench_dwt_measured.csv`.

3. **Physical Power Profiling (PPK2):**
   Attach the Nordic Power Profiler Kit II in *Source Meter* mode at 3.30 V supplying VDD to the XIAO nRF52840 and ADS1292R evaluation board. Export the raw CSV using the nRF Connect Power Profiler app.
