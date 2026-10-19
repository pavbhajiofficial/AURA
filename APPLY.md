# AURA Methodological Fixes & Verification Guide

This document summarizes the fixes implemented across data handling, clinical evaluation, cross-patient validation, and edge hardware profiling for the **AURA** project.

---

## 1. Summary of Problems & Applied Fixes

### A. Leave-One-Patient-Out (LOPO) Normalization & Threshold Selection
* **Problem**:
  * Un-normalized features (`line_length` $\sim 10^{-3}$, `energy` $\sim 10^{-12}$) were passed directly into FastGRNN during LOPO, while every other script log-scaled and z-scored.
  * Operating thresholds were swept directly against the held-out test patient's own labels to achieve the target false-alarm rate (FAR), which is an oracle operating point that cannot be deployed on real hardware.
  * The summary row mixed default operating point statistics (FAR 89/hr) with tuned values (0.11/hr).
* **Fix (`optimization/patient_independent_validation.py`)**:
  * Fitted `mean` and `std` normalizers strictly on the **training patients only**, applying them out-of-sample to validation and test splits.
  * Selected deployable operating threshold $\theta_{\text{val}}$ on validation data (held-out training patient or held-out training recording) to achieve $\text{FAR} \le 1.0/\text{hr}$, and **froze** $\theta_{\text{val}}$ before evaluating the test patient.
  * Added an explicitly labeled `[ORACLE / NOT DEPLOYABLE]` diagnostic report for transparency.
  * Aligned the summary row to average the actual deployable operating points across patients.

### B. Event-Based Clinical Metrics, Hours Accounting & Delay Sentinel
* **Problem**:
  * The delay metric read `-1.0 s` everywhere because the legacy code assumed single-channel windows spaced 4 s apart, whereas the pipeline used a 1.0 s stride across stacked 3-channel BTE proxy recordings.
  * Using numeric sentinels (`-1.0` or `-1`) for missed seizures collided with legitimate negative delays (preictal/early warnings).
  * Hours were calculated as $N_{\text{windows}} \times 4\text{ s}$, which inflated recording hours $4\times$ to $12\times$ and artificially deflated false-alarm rates.
  * Single-window flicker false positives inflated false alarm event counts (e.g. 138 flicker alarms).
* **Fix (`optimization/eval_utils.py`, `optimization/evaluation.py`, `optimization/onset_latency.py`)**:
  * Built `optimization/eval_utils.py` to evaluate events from real window start timestamps per recording and channel.
  * Added temporal persistence alarm filter: **8.0 s** sustained detection to raise an alarm, **20.0 s** to clear, and **60.0 s** refractory period.
  * Added gap detection (`max_gap_sec=2.5s`) so recording gaps in wearable streams do not count as consecutive windows.
  * Set missed seizure sentinel strictly to `None` (never numeric `-1.0`), supporting negative latencies for early preictal detection.
  * Calculated `total_hours` strictly from real elapsed recording time ($\Delta t / 3600$).

### C. SeizeIT2 Wearable Behind-The-Ear BIDS Loader
* **Problem**:
  * Silently grabbed the first 4 channels of a file when no BTE channel names matched, risking contamination from ECG, EMG, or accelerometer data.
  * Failed to locate EEG files in nested BIDS session structures (`sub-XX/ses-YY/eeg/`).
  * Did not warn when event files contained zero recognized seizures.
* **Fix (`data_pipeline/seizeit2_loader.py`)**:
  * Raises an informative `ValueError` listing all available channels when no BTE/mastoid channel names are recognized.
  * Traverses nested `ses-XX` folders recursively.
  * Validates biopotential amplitudes (`validate_eeg_amplitudes`) to reject non-EEG amplitudes ($> 50\text{ mV}$ or flatline $< 1\text{ nV}$).
  * Added `--inspect` CLI mode (`python data_pipeline/seizeit2_loader.py --inspect <dir>`) to inspect BIDS subject channels and events.

### D. CHB-MIT Downloader
* **Problem**:
  * Only downloaded seizure-containing recordings, leaving insufficient seizure-free background EEG to measure clinical false-alarm rates.
  * Failed to account for `chb21` being a follow-up recording of `chb01` (same subject).
* **Fix (`data_pipeline/download_chbmit.py`, `data_pipeline/multi_patient.py`)**:
  * Added `--background N` parameter (default 3) to download seizure-free background recordings.
  * Added disk space check before initiating multi-megabyte EDF downloads.
  * Mapped `chb21` to `chb01` to prevent patient identity leakage during LOPO validation.

### E. Ablation Matrix & Normalizer Resets
* **Problem**:
  * The ablation stream ran through 3 stacked channels without resetting the online normalizer between channels.
  * The energy savings table quoted modeled cycle counts as physical measurements.
* **Fix (`run_ablation_matrix.py`)**:
  * Resets `OnlineNormalizer` at the start of each channel.
  * Computes event-based alarms, false alarms, and onset delays with real window timestamps via `eval_utils`.
  * Explicitly disclaims ARM Cortex-M4 energy numbers as modeled estimates, noting bench power instrumentation requirements.

### F. Duplicate Synthetic Files
* **Action**:
  * Removed duplicate `session_wearer_*` files (`session_wearer_chew.csv`, etc.).
  * Updated `log_ear_data.py` to only output `synthetic_session_wearer_*` files in `--mode generate`.
  * Updated `classifier/artifact_model.py` to load synthetic benchmark sessions and hardware sessions without duplicate entries.

---

## 2. Running Verification Test Suites

All 4 test suites can be run via Python's standard `unittest` framework:

```bash
# 1. Event Evaluation & Persistence Alarm Tests
python -m unittest tests/test_eval_utils.py

# 2. SeizeIT2 BIDS Loader & Channel/Amplitude Validation Tests
python -m unittest tests/test_seizeit2_loader.py

# 3. LOPO Out-of-Sample Normalization & Validation Threshold Tests
python -m unittest tests/test_lopo_validation.py

# 4. CHB-MIT Download & Ablation Stream Normalizer Tests
python -m unittest tests/test_download_and_ablation.py
```

---

## 3. Recommended Next Steps

1. **Download Seizure-Free Background Data**:
   ```bash
   python data_pipeline/download_chbmit.py --patients chb02 chb03 chb04 chb05 chb06 --background 3
   ```
2. **Re-build Multi-Patient Dataset & Re-run LOPO**:
   ```bash
   python data_pipeline/multi_patient.py
   python optimization/patient_independent_validation.py
   ```
3. **Inspect Real SeizeIT2 Subject (when downloaded)**:
   ```bash
   python data_pipeline/seizeit2_loader.py --inspect data/seizeit2/sub-001
   ```
