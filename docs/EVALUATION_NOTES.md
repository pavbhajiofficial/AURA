# AURA Technical & Scientific Evaluation Notes (Generated from JSON of Record)

> **Auto-Generated Report:** Every table and numeric claim below is generated directly by `scripts/validate_results_json.py` from `optimization/tier0_factorial_ablation_results.json` and `optimization/warmup_exclusion_audit.json`. No numbers are hand-typed.

---

## 1. Provenance, Pre-Registration & Archive Integrity

- **Status:** `PRE-REGISTERED_MULTI-BUDGET_RUN_V5_COMPLETE`
- **Pre-Registration Config:** `configs/pre_registered_factorial_config_v5.json` (SHA-256: `dcdef01e34083d4ef6c509ae1989ca0bfb6891d55227ea8a256f79a8735acde1`)
- **Harness Script:** `optimization/ablation_normalizer_tier0.py` (SHA-256: `de68bd929dab4b6efe2df67f7f500fc73ae17f8b57f945cf2a07c74b003fcdd7`)
- **Archived Prior Results:** `optimization/archive/tier0_factorial_ablation_results_bf2fe6ef.json` (SHA-256: `bf2fe6eff0ec13027b256416bde0760183f02f2d8d29739c82aefe4885010b79`)
- **Warm-Up Exclusion Rule:** `warmup_sec = 60.0 s`
- **Evaluated Cohort:** $K = 6$ patients (`sub-001, sub-002, sub-004, sub-011, sub-013, sub-036`), 9 recordings, 19 seizures; OpenNeuro `ds005873` (SeizeIT2, **CC0 1.0 Universal**).
- **Exact Patient-Cluster Permutation Floor:** $p = 0.0312$ (`cluster_significance_achievable_at_0_05 = True`).

---

## 2. Dynamically Generated Evaluation Tables

### Table 1: Task 1 Precondition - FIFO vs P^2 Tracker Correlation

| Recording ID | Post-Warmup Windows | Cumulative P^2 Med r | Cumulative P^2 MAD r | P^2 Status | SBP2 Med r | SBP2 MAD r | SBP2 Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sub-001_ses-01_run-02_eeg` | 19,753 | 0.4653 / 0.3049 | 0.2861 / -0.0402 | **FAILED** | 0.9963 / 0.9925 | 0.9859 / 0.9774 | **PASSED** |
| `sub-001_ses-01_run-07_eeg` | 29,455 | 0.3566 / 0.3990 | 0.2636 / 0.2315 | **FAILED** | 0.9944 / 0.9940 | 0.9896 / 0.9816 | **PASSED** |
| `sub-002_ses-01_run-01_eeg` | 11,317 | 0.8085 / 0.7805 | -0.1614 / -0.0572 | **FAILED** | 0.9979 / 0.9970 | 0.9936 / 0.9959 | **PASSED** |
| `sub-002_ses-01_run-02_eeg` | 23,931 | 0.5232 / 0.4776 | 0.4914 / 0.3118 | **FAILED** | 0.9928 / 0.9957 | 0.9865 / 0.9904 | **PASSED** |
| `sub-002_ses-01_run-09_eeg` | 28,669 | 0.5828 / 0.3739 | -0.1357 / -0.2312 | **FAILED** | 0.9985 / 0.9970 | 0.9950 / 0.9941 | **PASSED** |
| `sub-004_ses-01_run-01_eeg` | 66,537 | 0.7971 / 0.4685 | 0.3052 / -0.0010 | **FAILED** | 0.9970 / 0.9966 | 0.9901 / 0.9926 | **PASSED** |
| `sub-011_ses-01_run-02_eeg` | 20,864 | 0.8495 / 0.8499 | -0.0066 / 0.0097 | **FAILED** | 0.9986 / 0.9985 | 0.9963 / 0.9958 | **PASSED** |
| `sub-013_ses-01_run-01_eeg` | 69,325 | 0.6548 / 0.6274 | 0.5444 / 0.4780 | **FAILED** | 0.9986 / 0.9985 | 0.9921 / 0.9857 | **PASSED** |
| `sub-036_ses-01_run-01_eeg` | 72,293 | 0.9322 / 0.3769 | 0.7502 / -0.4511 | **FAILED** | 0.9999 / 0.9965 | 0.9827 / 0.9934 | **PASSED** |

### Table 2: Task 3 Multi-Budget Factorial Blanking Tradeoff

| Budget | Pipeline Arm | Blanked Sens | Blanked FAR | Unblanked Sens | Unblanked FAR | Seizures Lost | Paired vs FIFO Unclamped | Paired vs FIFO Clamped | Verdict |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **5.0** | `FIFO_unclamped_no_freeze` | 15.8% (3/19) | 2.77/24h | 21.1% (4/19) | 2.77/24h | 1 | +0.0% (p=1.000) | +14.0% (p=0.250) | Baseline |
| **5.0** | `FIFO_clamped_no_freeze` | 0.0% (0/19) | 1.26/24h | 0.0% (0/19) | 1.26/24h | 0 | -14.0% (p=0.250) | +0.0% (p=1.000) | Baseline |
| **5.0** | `SlidingBlockP2_unclamped_both_k5_timeout30s` | 10.5% (2/19) | 4.54/24h | 21.1% (4/19) | 4.29/24h | 2 | -5.4% (p=1.000) | +8.6% (p=0.500) | Comparable to primary FIFO comparators (not statistically superior to both unclamped and clamped FIFO baselines) |
| **10.0** | `FIFO_unclamped_no_freeze` | 10.5% (2/19) | 8.07/24h | 15.8% (3/19) | 8.07/24h | 1 | +0.0% (p=1.000) | -4.3% (p=1.000) | Baseline |
| **10.0** | `FIFO_clamped_no_freeze` | 15.8% (3/19) | 9.33/24h | 15.8% (3/19) | 9.58/24h | 0 | +4.3% (p=1.000) | +0.0% (p=1.000) | Baseline |
| **10.0** | `SlidingBlockP2_unclamped_both_k5_timeout30s` | 15.8% (3/19) | 6.81/24h | 21.1% (4/19) | 6.81/24h | 1 | +4.3% (p=1.000) | +0.0% (p=1.000) | Comparable to primary FIFO comparators (not statistically superior to both unclamped and clamped FIFO baselines) |
| **24.0** | `FIFO_unclamped_no_freeze` | 10.5% (2/19) | 18.91/24h | 15.8% (3/19) | 19.66/24h | 1 | +0.0% (p=1.000) | -5.4% (p=1.000) | Baseline |
| **24.0** | `FIFO_clamped_no_freeze` | 15.8% (3/19) | 18.66/24h | 21.1% (4/19) | 18.91/24h | 1 | +5.4% (p=1.000) | +0.0% (p=1.000) | Baseline |
| **24.0** | `SlidingBlockP2_unclamped_both_k5_timeout30s` | 5.3% (1/19) | 18.15/24h | 21.1% (4/19) | 12.10/24h | 4 | -4.3% (p=1.000) | -9.7% (p=0.625) | Comparable to primary FIFO comparators (not statistically superior to both unclamped and clamped FIFO baselines) |

### Table 2b: Seizures Lost to Blanking (Proposed Arm Across Budgets)

| Budget (FA/24h) | Seizure Global ID | Patient ID | Recording ID | Onset (s) | Offset (s) |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **5.0** | `3` | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-01_eeg` | 10629.0 | 10810.0 |
| **5.0** | `11` | `sub-004` | `sub-004_ses-01_task-szMonitoring_run-01_eeg` | 8300.0 | 8381.0 |
| **10.0** | `3` | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-01_eeg` | 10629.0 | 10810.0 |
| **24.0** | `3` | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-01_eeg` | 10629.0 | 10810.0 |
| **24.0** | `6` | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 16790.0 | 16849.0 |
| **24.0** | `7` | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 22216.0 | 22334.0 |
| **24.0** | `8` | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 27736.0 | 27836.0 |

### Table 3: Task 2 Per-Event-Type Induced False Alarms & Recovery Latency

| Arm ID | Blanking? | Total Induced FA (95% CI) | Pop FA (95% CI) | Rail Drop FA (95% CI) | Lead-Off FA (95% CI) | Pop Recov Mean/p95 | Rail Recov Mean/p95 | Lead-Off Recov Mean/p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unfrozen` | NO | 40.2 [32.7, 49.1] | 9.4 [9.0, 10.0] | 3.8 [3.0, 4.9] | 27.0 [18.8, 35.2] | 715.8s / 900.0s | 714.6s / 900.0s | 736.7s / 900.0s |
| `freeze_outlier_k5` | NO | 52.0 [48.1, 59.2] | 18.6 [11.7, 22.0] | 8.2 [5.2, 11.7] | 25.2 [21.2, 29.8] | 0.1s / 0.0s | 0.0s / 0.0s | 1.0s / 0.0s |
| `freeze_contact` | NO | 42.4 [36.3, 51.3] | 10.0 [8.1, 11.9] | 4.6 [3.1, 5.9] | 27.8 [22.2, 35.3] | 497.3s / 900.0s | 524.7s / 900.0s | 536.8s / 900.0s |
| `freeze_both` | NO | 49.6 [46.1, 56.4] | 14.0 [9.1, 18.7] | 7.2 [4.3, 9.8] | 28.4 [22.3, 33.9] | 182.2s / 900.0s | 198.4s / 900.0s | 149.7s / 900.0s |
| `unfrozen_with_contact_blanking` | YES | 13.4 [10.2, 16.8] | 13.4 [10.2, 16.8] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 715.8s / 900.0s | 714.6s / 900.0s | 736.7s / 900.0s |
| `freeze_contact_with_blanking` | YES | 15.8 [11.2, 20.8] | 15.8 [11.2, 20.8] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 497.3s / 900.0s | 524.7s / 900.0s | 536.8s / 900.0s |
| `freeze_both_with_blanking` | YES | 24.4 [19.4, 28.8] | 24.4 [19.4, 28.8] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 182.2s / 900.0s | 198.4s / 900.0s | 149.7s / 900.0s |

### Table 4: Per-Fold Calibration - Training FAR vs Test FAR (Proposed Arm)

| Budget | Fold (Patient) | Selected Threshold | Training FAR (/24h) | Test Hits | Test Seizures | Test Sensitivity | Test FAR (/24h) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5.0** | `sub-001` | 484.56 | 4.12 | 0 | 1 | 0.0% | 5.25 |
| **5.0** | `sub-002` | 539.29 | 4.65 | 2 | 8 | 25.0% | 0.00 |
| **5.0** | `sub-004` | 400.29 | 4.69 | 0 | 4 | 0.0% | 6.49 |
| **5.0** | `sub-011` | 527.53 | 3.49 | 0 | 1 | 0.0% | 8.26 |
| **5.0** | `sub-013` | 518.78 | 3.48 | 0 | 2 | 0.0% | 4.98 |
| **5.0** | `sub-036` | 308.56 | 4.79 | 0 | 3 | 0.0% | 4.78 |
| **10.0** | `sub-001` | 484.56 | 5.89 | 0 | 1 | 0.0% | 5.25 |
| **10.0** | `sub-002` | 489.03 | 7.13 | 3 | 8 | 37.5% | 0.00 |
| **10.0** | `sub-004` | 264.62 | 8.14 | 0 | 4 | 0.0% | 11.68 |
| **10.0** | `sub-011` | 527.53 | 5.10 | 0 | 1 | 0.0% | 8.26 |
| **10.0** | `sub-013` | 518.78 | 4.43 | 0 | 2 | 0.0% | 8.72 |
| **10.0** | `sub-036` | 263.99 | 9.27 | 0 | 3 | 0.0% | 7.16 |
| **24.0** | `sub-001` | 187.70 | 18.26 | 0 | 1 | 0.0% | 14.01 |
| **24.0** | `sub-002` | 81.64 | 23.57 | 1 | 8 | 12.5% | 21.56 |
| **24.0** | `sub-004` | 174.43 | 16.27 | 0 | 4 | 0.0% | 23.35 |
| **24.0** | `sub-011` | 314.20 | 13.43 | 0 | 1 | 0.0% | 4.13 |
| **24.0** | `sub-013` | 414.52 | 8.22 | 0 | 2 | 0.0% | 21.17 |
| **24.0** | `sub-036` | 174.88 | 18.22 | 0 | 3 | 0.0% | 14.33 |

### Table 5: Task 4 Warm-up Exclusion Decomposition (Evaluation-Only vs Recalibrated)

| Model / Pipeline | Condition | Hits / Seizures | Sensitivity (%) | False Alarms (/24h) | Operating Thresholds (Per Fold) | Flipped Seizures / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **E0 Persistence** | Evaluation-Only | 6/14 | 42.9% | 47.72 | sub-001: 7.9, sub-002: 8.0, sub-004: 8.0, sub-011: 8.0 | Archived thresholds frozen; warmup rule applied |
| | Recalibrated | 8/14 | 57.1% | 64.06 | sub-001: 7.8, sub-002: 7.9, sub-004: 7.1, sub-011: 7.9 | Persistence false alarm rate rises from 47.72 to 64.06 FA/24h (+16.34 FA/24h) upon recalibration because operating thresholds are lowered from 8.0 to 7.1-7.9, exceeding the 24.0 FA/24h budget. |
| **E0 CUSUM** | Evaluation-Only | 6/14 | 42.9% | 19.35 | sub-001: 61.0, sub-002: 95.0, sub-004: 61.0, sub-011: 64.0 | Archived thresholds frozen; warmup rule applied |
| | Recalibrated | 8/14 | 57.1% | 20.21 | sub-001: 71.0, sub-002: 72.0, sub-004: 70.0, sub-011: 71.0 | CUSUM false alarm rate shifts from 19.35 to 20.21 FA/24h (+0.86 FA/24h) while remaining within the 24.0 FA/24h budget. |
| **E1 Neural Model** | Evaluation-Only | 0/14 | 0.0% | 20.21 | sub-001: 19.5, sub-002: 20.0, sub-004: 19.0, sub-011: 11.0 | Drops 1->0: sub-011 sz14 occurred at t=39s (<60s) |
| | Recalibrated | 0/14 | 0.0% | 20.21 | sub-001: 19.5, sub-002: 20.0, sub-004: 19.0, sub-011: 11.0 | In archived run, sole hit was sub-011 sz14 at t=39.0s. Applying warmup_sec=60.0 exclusion during scoring eliminates this detection (0/14), turning that early alert into an additional false alarm (raising FA/24h from 19.78 to 20.21). |

---

## 3. Mechanistic Findings (Computed from JSON of Record)

### Task 1: Adaptation Horizon Precondition
- **Cumulative $P^2$:** `FAILED` (`DIFFERENT_ESTIMATOR`) — Infinite-horizon cumulative P^2 quantile estimator passes 0/9 recordings (running MAD r in [-0.4511, 0.7502], median r in [0.3049, 0.9322] across 9 clinical recordings). Reported as a DIFFERENT ESTIMATOR, not as a memory-saving equivalent of FIFO.
- **SlidingBlockP2:** `PASSED` (`FAIR_MEMORY_SAVING_EQUIVALENT`) — Fixed-horizon SlidingBlockP2 (10 blocks x 90s = 900s horizon) matches the 900-window FIFO adaptation horizon, passing 9/9 recordings with median r >= 0.9925 and MAD r >= 0.9774 across all 9 clinical recordings while requiring only 644 bytes SRAM (11.18x reduction vs 7,200 bytes FIFO). Validated as FAIR MEMORY-SAVING EQUIVALENT.

### Task 2: Artifact Injection & Blanking Analysis
- **Normalizer for `unfrozen` arm:** `P2Normalizer(clamp=False, freeze_mode='none', warmup_windows=60, mad_floor=1.0)`
- **Suppression Percentages (Unfrozen -> Contact/Rail Blanked):** Pop = `-42.6%`, Rail Drop = `100.0%`, Lead-Off = `100.0%`. (Negative pop suppression reflects that blanking rail drops and lead-offs preserves downstream `LeakyBucketGovernor` tokens for sub-saturating electrode pops, which do not trigger AD8232 LO+/LO- or rail saturation flags.)
- **Outlier Freeze Elevation Mechanism:** Freezing baseline during sustained artifacts holds median/MAD at low pre-artifact scale, causing prolonged elevated z-scores across multi-window bursts (total induced FAs: unfrozen=40.2, freeze_outlier_k5=52.0, freeze_both=49.6; lead-off FAs: unfrozen=27.00 vs freeze_outlier_k5=25.20, freeze_both=28.40). Freezing only on hardware contact flags (freeze_contact) yields total=42.4 and lead-off=27.80 FAs.
- **Freeze Benefit with Blanking:** None

### Task 3: Threshold Calibration & Governor Token Exhaustion
- **Selection Rule:** Training-pool thresholds calibrated to sit at budget while enforcing non-increasing thresholds $\theta(24) \le \theta(10) \le \theta(5)$ across budgets.
- **Governor Exhaustion Finding:** 
- **Unique Seizures Lost to Blanking (Proposed Arm Across All Budgets):** `5`

### Task 4: Warm-Up Decomposition
- Evaluation-only effect (frozen thresholds with warmup exclusion applied): E1 drops from 1/14 to 0/14 because sub-011 sz14 was caught at t=39.0s (t<60s). E0 persistence remains at 6/14 (47.72 FA/24h) and E0 CUSUM remains at 6/14 (19.35 FA/24h). Recalibration effect: E0 persistence shifts to 8/14 (64.06 FA/24h, exceeding 24 FA/24h budget) and E0 CUSUM shifts to 8/14 (20.21 FA/24h).

---

## 4. Hardware Verification & Physical Measurement Status

- **Standalone Bare-Metal Sizing Harness (`docs/verification/size_test.map`, `docs/verification/size_test.elf`):** `StreamingNormalizer` = 396 B SRAM; `SlidingBlockP2Normalizer` = 644 B SRAM (vs 7200 B FIFO). Note: `size_test.elf` is a standalone algorithm-isolation harness compiled with `arm-none-eabi-gcc 9.2.1` (see `docs/verification/build_command.txt`).
- **Full Arduino Sketch Builds (`Seeeduino:nrf52:xiaonRF52840`, `docs/verification/arduino_sketch_sizes.txt`):**
  - `aura_ad8232_firmware`: Flash = 57,912 B (7.0%), RAM = 28,888 B (12.0%), Free RAM = 208,680 B.
  - `aura_edge_inference`: Flash = 165,084 B (20.0%), RAM = 20,716 B (8.0%), Free RAM = 216,852 B.
- **Analytical Instruction Estimates (NOT hardware-measured):** Cortex-M4F analytical cycle estimates = 340 cyc/step (`SlidingBlockP2`) vs 1820 cyc/step (`FIFO`).
- **Physical Board Status (Task 7):** No physical Seeed XIAO nRF52840 or Nordic PPK2 is attached to this host (`COM3`/`COM4` are virtual Bluetooth links). No analytical or datasheet-derived figure is labeled as "measured"; DWT_CYCCNT cycle counts and PPK2 current profiles remain pending physical bench access.

---

## 5. Itemized Harness Changes Made After Seeing Results

1. Added `SlidingBlockP2Normalizer` (10 blocks x 90s = 900s horizon, 644 B SRAM) after observing cumulative $P^2$ failed the $r \ge 0.95$ adaptation precondition.
2. Replaced all hardcoded summary literals in `optimization/ablation_normalizer_tier0.py` with dynamically computed metrics from the run.
3. Fixed threshold calibration in `evaluate_lopo_arm_at_budget` to sit at budget on training folds (`sort(key=lambda c: (-c['hits'], -c['far']))`), enforce non-increasing candidate thresholds $\theta(B) \le \theta(B_{\text{prev}})$, and record per-fold `training_far_24h` and `test_far_24h`.
4. Documented `task3_governor_token_exhaustion_finding` after observing that lowering thresholds at Budget 24 increases raw detections on `sub-002` while exhausting `LeakyBucketGovernor` tokens prior to seizure onset.
5. Expanded evaluation cohort to $K=6$ patients (9 recordings, 19 seizures, 95.20h) under `configs/pre_registered_factorial_config_v5.json`.
6. Vectorized `fast_notifs_from_trace` and artifact slot selection (`pick_nonoverlapping_slot`) with exact bit-for-bit equivalence (no algorithmic changes) for fast reproducibility.
7. Added `scripts/validate_results_json.py` to enforce source-data consistency and generate all report tables directly from JSON.
