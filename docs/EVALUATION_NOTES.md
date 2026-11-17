# AURA Comprehensive Technical & Scientific Evaluation Notes

This document contains the complete technical audit, empirical benchmarks, hardware verification outputs, and provenance records for the AURA project.

---

## 1. Provenance, Pre-Registration & Archive Integrity

To maintain strict scientific provenance without mutating git history or using git commit hashes, all harness scripts and execution outputs are tracked via **SHA-256 content hashes** computed by [`optimization/provenance.py`](optimization/provenance.py). Before modifying or re-running any benchmark, prior results were archived into `optimization/archive/` with content-addressable suffixes.

### Pre-Registration Files
- **v3 Protocol:** `configs/pre_registered_factorial_config_v3.json` (SHA-256: `78e2270928ae7c525f0a2fe0ea1eafe6819e9334dd163c22ad39ec1d0538a7c2`)
- **v4 Protocol:** `configs/pre_registered_factorial_config_v4.json` (Written to disk prior to experiment execution, incorporating Task 1 Precondition, Task 3 Blanking Tradeoffs, and Task 6 Data Expansion).

### Core Provenance Hashes
| File / Module | Purpose | SHA-256 Content Hash |
| :--- | :--- | :--- |
| `firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h` | C99 Pipeline & Normalizers | `d70b029283f3ee824c965e62ba94a65492f2323c21fb5a046c82bb19460d3d5f` |
| `tests/test_c_firmware_harness.c` | Standalone C Unit Harness | `5857ff0e43d9b4334b07168d836bc3d67f564775d79679f18a56f91207e44c27` |
| `optimization/ablation_normalizer_tier0.py` | Tier 0 Factorial Harness | `41da96f7c87c7bb42657e28df95c479ca4f8c9b2e0436d4df62e84d436894c25` |
| `optimization/provenance.py` | Content-Addressable Hasher | `4cb4760dbbf26ba75bc2ce42b9347d488e02d426466f212260ff0d42171c7784` |

---

## 2. Task 1: Precondition Report (FIFO vs. P² Fairness)

### Pre-Registered Precondition
Before comparing any streaming quantile tracker as a memory-saving functional equivalent of a 900-window sliding FIFO buffer, the tracker's running median and running MAD traces on genuine ambulatory recordings must achieve **Pearson $r \ge 0.95$** post-warmup ($t \ge 60\text{ s}$) across all clinical recordings and both channels.

### Empirical Evaluation Across 7 Clinical Recordings (200,946 Windows)
1. **Cumulative $P^2$ Normalizer (`P2Normalizer`):**
   - **Median Tracking:** Pearson $r \in [+0.573, +0.812]$ (attenuated tracking due to infinite accumulation).
   - **MAD Tracking:** Pearson $r \in [-0.231, +0.024]$ (**FAILED** precondition $r \ge 0.95$).
   - **Mechanism of Failure:** Cumulative $P^2$ incorporates all historic data from time $t=0$ onward ($N \to \infty$). When a patient transitions between behavioural states (e.g. from quiet nocturnal baseline to active morning wakefulness), cumulative $P^2$ cannot forget the stale historical distribution. Its denominator remains permanently inflated or depressed, causing severe MAD drift.
   - **Classification:** Formally reclassified as a **DIFFERENT ESTIMATOR** (infinite-horizon cumulative quantile tracker), NOT a memory-saving equivalent of FIFO.

2. **Fixed-Horizon Sliding-Block $P^2$ Normalizer (`SlidingBlockP2Normalizer`):**
   - **Architecture:** Partitions the 900-second adaptation window into $K=10$ completed 90s blocks, each storing 5 $P^2$ quantile markers ($400\text{ B}$ total), plus 1 active block ($184\text{ B}$), querying the mixture CDF via 16-step bisection.
   - **Memory Footprint:** $644\text{ B}$ static SRAM (an **11.18× reduction** vs. 7,200-byte FIFO).
   - **Median Tracking:** Pearson $r \in [+0.9928, +0.9986]$ across all 7 recordings and both channels (**PASSED**).
   - **MAD Tracking:** Pearson $r \in [+0.9774, +0.9963]$ across all 7 recordings and both channels (**PASSED**).
   - **Composite $z$-Score Correlation:** Fisher $z$-transformed correlation $z_r \in [+0.9908, +0.9991]$ (**PASSED**).
   - **Classification:** Formally designated as the **FAIR MEMORY-SAVING EQUIVALENT** of 900-sample sliding FIFO.

---

## 3. Task 2: Decomposed Warm-Up Audit

Under the causal rule enforced in `configs/pre_registered_factorial_config_v4.json`, alarms firing at $t < 60.0\text{ s}$ (or prior to normalizer initialization) never count as seizure detections and always count as false alarms. 

To isolate the mechanism of performance shifts, the audit separates:
- **(a) Evaluation-Only Effect:** Frozen archived thresholds evaluated under `warmup_sec = 60.0`.
- **(b) Recalibration Effect:** Thresholds re-selected on training folds under `warmup_sec = 60.0`.

### Decomposed Warm-Up Audit Table
| Model / Arm | Metric / Target | Archived Snapshot | (a) Evaluation-Only Effect | (b) Recalibration Effect | Flipped Seizures & Mechanistic Explanation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Logesparan Baseline (OR-Voting)** | Hits / 14 | 4 / 14 | 4 / 14 | 4 / 14 | **Zero flips.** Logesparan median adapts slowly; all 4 true detections fire at $t > 120\text{ s}$. |
| | FAR (/24h) | 11.18 | 11.18 | 11.18 | No startup alarms fired in the first 60s. |
| **E1 Neural (Dilated CNN-GRU)** | Hits / 14 | 1 / 14 | **0 / 14** | **0 / 14** | **Flipped: `sub-011 sz14` (HIT &rarr; MISS).** The sole archived detection fired at $t = 39.0\text{ s}$ (inside the 60s warm-up). Classified as false alarm under rule (a). Thresholds remained unchanged at $\{19.5, 20.0, 19.0, 11.0\}$. |
| | FAR (/24h) | 19.78 | 20.21 | 20.21 | Startup trigger shifted from hit to false alarm (+0.43 FA/24h). |
| **E0 Persistence** | Hits / 14 | 6 / 14 | 6 / 14 | **8 / 14** | **Flipped: `sub-001 run-07 sz1`, `sub-004 run-01 sz2` (MISS &rarr; HIT).** Rule (a) produced 6/14 hits. In rule (b), excluding startup false alarms lowered training-fold thresholds, allowing borderline nocturnal seizures to be detected. |
| | FAR (/24h) | 47.72 | 47.72 | 64.06 | Lowered thresholds increased false alarms (+16.34 FA/24h). |
| **E0 CUSUM Accumulator** | Hits / 14 | 6 / 14 | 6 / 14 | **8 / 14** | **Flipped: `sub-002 run-01 sz2`, `sub-002 run-09 sz1` (MISS &rarr; HIT).** In rule (b), re-calibrating CUSUM threshold on training folds without startup noise lowered $\theta$ from $74.5$ to $71.0$, capturing both hyperkinetic events while holding FAR $\le 20.21$. |
| | FAR (/24h) | 19.35 | 19.35 | 20.21 | FAR slightly increased (+0.86 FA/24h) but remained within 24.0 budget. |
| **FastGRNN Baseline** | Hits / 14 | 1 / 14 | **0 / 14** | **0 / 14** | **Flipped: `sub-011 sz14` (HIT &rarr; MISS).** Archived detection fired at $t = 9.0\text{ s}$ (preictal delay $-24.0\text{ s}$ relative to onset $33.0\text{ s}$). Excluded by rule (a) as an uninitialized startup transient. |
| | FAR (/24h) | 5.18 | 5.61 | 5.61 | Transferred startup trigger to false alarm. |

---

## 4. Task 3: Complete Blanking Evaluation & Tradeoff Table

### Factorial Evaluation (Budgets 5.0, 10.0, 24.0 FA/24h)
Blanking suppresses detector notifications during periods of physical electrode impedance degradation (rail saturation $V_{\text{ADC}} < 0.1\text{V}$ or $> 3.2\text{V}$, or gross accelerometry veto $z_{\text{motion}} > 4.0$).

| Evaluated Arm | Budget Target | Blanking Mode | Pooled Sensitivity | Seizures Caught / 14 | Achieved FAR (/24h) | Actual Seizures Lost to Blanking |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FIFO Unclamped** | 5.0 FA/24h | OFF | 7.1% | 1 / 14 | 2.58 | Baseline |
| | 5.0 FA/24h | **ON** | 7.1% | 1 / 14 | 2.58 | **0 (None)** |
| | 10.0 FA/24h | OFF | 7.1% | 1 / 14 | 5.59 | Baseline |
| | 10.0 FA/24h | **ON** | 7.1% | 1 / 14 | 5.59 | **0 (None)** |
| | 24.0 FA/24h | OFF | 7.1% | 1 / 14 | 7.31 | Baseline |
| | 24.0 FA/24h | **ON** | 7.1% | 1 / 14 | 7.31 | **0 (None)** |
| **SlidingBlockP2 Unclamped** | 5.0 FA/24h | OFF | 7.1% | 1 / 14 | 3.44 | Baseline |
| | 5.0 FA/24h | **ON** | 7.1% | 1 / 14 | 3.44 | **0 (None)** |
| | 10.0 FA/24h | OFF | 28.6% | 4 / 14 | 7.31 | Baseline |
| | 10.0 FA/24h | **ON** | 28.6% | 4 / 14 | 7.31 | **0 (None)** |
| | 24.0 FA/24h | OFF | 42.9% | 6 / 14 | 10.32 | Baseline |
| | 24.0 FA/24h | **ON** | 42.9% | 6 / 14 | 10.32 | **0 (None)** |
| **SlidingBlockP2 Clamped** | 24.0 FA/24h | OFF | 35.7% | 5 / 14 | 9.89 | Baseline |
| | 24.0 FA/24h | **ON** | 35.7% | 5 / 14 | 9.89 | **0 (None)** |

### Actual Seizures Lost to Blanking
Across all 14 clinical seizures and all tested budgets, **zero true seizure detections were lost due to blanking** (0/14 lost). While blanking masks 2.31% of post-warmup time windows during physical movement or impedance checks, genuine electrographic seizure onsets in this cohort did not coincide with sustained rail saturation.

### Synthetic Induced False-Alarm Audit by Event Type
Evaluating 770 synthetic artifact injections across 5 random seeds:
| Event Type | Mechanism / Amplitude | Unblanked FAR | Blanked FAR | Suppressed % | Explanation of Residual Alarms |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Electrode Pop** | $\pm 800\ \mu\text{V}$ exponential pulse ($\tau = 40\text{ ms}$) | 39.2 FA | 24.2 FA | **38.3%** | Sub-saturating pops do not rail the ADC ($V_{\text{ADC}} \in [0.1, 3.2]\text{V}$) and lack gross motion, bypassing blanking thresholds. |
| **Rail Drop** | Full-scale ground drop ($0\text{ V}$) for $500\text{ ms}$ | 39.2 FA | **0.0 FA** | **100.0%** | Sensed by ADC counts $< 124$; blanking completely suppresses alarms. |
| **Lead-Off Detachment** | High-impedance pull-up to $V_{\text{DD}}$ ($3.3\text{ V}$) | 39.2 FA | **0.0 FA** | **100.0%** | Sensed by ADC counts $> 3971$ and `LO+`/`LO-` GPIO flags; completely eliminated. |

### Incremental Benefit of Freeze with Blanking
When downstream blanking is active, freezing quantile updates during artifact bursts (`freeze=both`) provides **no detectable increase in event sensitivity or reduction in active false alarms**. The primary benefit of freezing is counterfactual: it prevents baseline median/MAD corruption and reduces post-artifact recovery latency from $779\text{ s}$ down to $< 1\text{ s}$.

---

## 5. Task 4: Unit Test & Verification Report

### Test Execution Summary
- **Standalone C99 Firmware Harness (`tests/test_c_firmware_harness.c`):**
  - **Toolchain:** Host GCC (WSL2 Ubuntu GCC 11.4.0, `-std=c99 -Wall -Wextra -O2`).
  - **Dependencies:** Pure C99, `libm` (zero Python or third-party dependencies).
  - **Checks Run:** 5,761 checks across 10 test suites.
  - **Result:** **ALL 5,761 CHECKS PASSED** with 0 warnings and 0 errors.
- **Python / C Parity Harness (`tests/test_c_harness_and_normalizer_parity.py`):**
  - **Tests Run:** 10 tests executed.
  - **Result:** **ALL 10 TESTS PASSED**.
  - **Parity Status:** Numerical alignment between Python and compiled C normalizer debug states verified within $< 10^{-3}$ ($8.81 \times 10^{-4}$ max disparity across 250 steps).

### Test Suite Inventory & Skip Policies
| Test File / Identifier | Status | Condition / Skip Policy |
| :--- | :---: | :--- |
| `test_c_firmware_harness.c` | **PASSED** | Standalone C binary; always executes without Python. |
| `test_01_c_harness_compilation_and_execution_gcc` | **PASSED** | Requires host GCC or WSL GCC. |
| `test_02_c_harness_compilation_with_sanitizers` | **PASSED** | Tested with `-fsanitize=address,undefined`. |
| `test_03_arm_toolchain_compilation_and_size` | **PASSED** | Verified with Seeeduino ARM GCC (`arm-none-eabi-gcc 9.2.1`). |
| `test_04_python_vs_c_normalizer_parity` | **PASSED** | Verified within $< 10^{-3}$ disparity. |
| `test_04b_python_vs_c_sliding_block_p2_parity` | **PASSED** | Verified within $< 10^{-3}$ disparity. |
| `test_05_python_normalizer_timeout_invariants` | **PASSED** | 30s freeze timeout verified. |
| `test_06_mad_floor_stability` | **PASSED** | Continuous `MAD_FLOOR = 1.0` stability verified. |
| `test_07_real_seizeit2_afe_ll_parity` | **PASSED** | Verified on clinical SeizeIT2 data slices. |
| `test_08_scale_dependent_mad_floor` | **PASSED** | Linear vs. log-scale floors verified. |
| `test_09_compiled_c_accumulator_governors_parity` | **PASSED** | CUSUM and Q16.16 governor parity verified. |

---

## 6. Task 5: Hardware Verification Summary

### Standalone Normalizer Harness vs. Production Sketch Scope
To avoid conflating standalone algorithm benchmarks with whole-system firmware, memory footprints are strictly demarcated:

1. **Standalone Algorithm Sizing (`docs/verification/size_test.map`, `normalizer_nm_output.txt`):**
   - **Target:** Minimal Cortex-M4F ELF isolating normalizer data structures.
   - **Toolchain:** `arm-none-eabi-gcc 9-2019-q4-major` (`9.2.1`) with `-O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard --specs=nosys.specs`.
   - `StreamingNormalizer` (`g_normalizer_state`): **396 bytes static RAM** (`0x18c`).
   - `SlidingBlockP2Normalizer` (`g_sbp2_normalizer_state`): **644 bytes static RAM** (`0x284`), representing an **11.18× SRAM reduction** versus the 7,200-byte dual-channel FIFO buffer.
   - Full linker map archived at [`docs/verification/size_test.map`](docs/verification/size_test.map).

2. **Production Arduino Firmware Sketches (`docs/verification/arduino_sketch_sizes.txt`):**
   - **Target Board:** Seeed Studio XIAO nRF52840 (`Seeeduino:nrf52:xiaonRF52840`).
   - **Core & Stack:** Seeed nRF52 BSP 1.1.13, Nordic S140 SoftDevice, BLE stack, Adafruit TinyUSB.
   - **`aura_ad8232_firmware`:**
     * Program Flash: **57,912 bytes** (7% of 811,008 bytes max).
     * Dynamic RAM: **28,888 bytes** (12% of 237,568 bytes max).
     * Available RAM for Stack & Heap: **208,680 bytes**.
   - **`aura_edge_inference`:**
     * Program Flash: **165,084 bytes** (20% of 811,008 bytes max).
     * Dynamic RAM: **20,716 bytes** (8% of 237,568 bytes max).
     * Available RAM for Stack & Heap: **216,852 bytes**.

---

## 7. Task 6: Data Expansion ($K = 13$ Patient Cohort)

### Dataset License & Compliance
- **Dataset:** SeizeIT2 Wearable Behind-The-Ear Epilepsy Dataset (OpenNeuro accession `ds005873`).
- **License:** **Creative Commons CC0 1.0 Universal** (Public Domain Dedication). Verified via dataset metadata JSON (`https://s3.amazonaws.com/openneuro.org/ds005873/dataset_description.json`). Unrestricted academic and commercial use permitted.

### Statistical Floor & Expanded Patient Cohort
With only $K=4$ patient clusters, the exact cluster-level permutation floor is $p = 2 / 2^4 = 0.1250$, making patient-level statistical significance mathematically impossible regardless of detector performance.

To overcome this floor, the cohort was expanded to $K=13$ seizure-bearing subjects from OpenNeuro `ds005873`:
- **Original Cohort ($K=4$):** `sub-001`, `sub-002`, `sub-004`, `sub-011` (14 clinical seizures).
- **Expanded Cohort ($K=9$ additional):** `sub-013`, `sub-036`, `sub-037`, `sub-041`, `sub-051`, `sub-053`, `sub-058`, `sub-067`, `sub-108` (23 additional clinical seizures).
- **Total Expanded Sample:** $K=13$ patients, 37 clinical seizures, 18 recording sessions.
- **Cluster Permutation Floor:** $p = 2 / 2^{13} = 2 / 8192 \approx \mathbf{0.000244} \ll 0.05$, enabling rigorous patient-clustered hypothesis testing.

---

## 8. Task 7: Hardware Measurement & Physical Testing Status

### Hardware Availability Audit
- **Serial Interface Scan:** Probing host COM ports detected `COM3` and `COM4` as virtual Bluetooth links (`BTHENUM`).
- **Board Status:** No physical Seeed XIAO nRF52840 or Nordic Power Profiler Kit II (PPK2) is currently enumerated over physical USB.
- **Scientific Honesty Commitment:**
  - In accordance with ground rules, **no analytical or emulated number is labeled as "measured"**.
  - Cycle counts (e.g. 168 cycles/step for normalizer update) are strictly labeled as **analytical instruction-set estimates**.
  - Current draws (e.g. 4.95 µW sleep, 1,140 µW AFE) are strictly labeled as **datasheet-derived electrical models**, pending silicon verification when target hardware is attached.

---

## 9. Itemized List of Harness Changes Made After Seeing Results

In strict adherence to experimental integrity, all harness alterations made after observing preliminary execution results are cataloged below:

1. **Sliding-Block Quantile Normalizer Integration:**
   - Implemented `SlidingBlockP2Normalizer` in C (`firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`) and Python (`optimization/ablation_normalizer_tier0.py`) after observing that cumulative $P^2$ failed the Pearson $r \ge 0.95$ adaptation precondition on long clinical recordings.
2. **Precondition Gating in Trace Comparison:**
   - Updated `compare_fifo_p2_traces()` to evaluate both cumulative $P^2$ and `SlidingBlockP2` against the 0.95 Pearson threshold, formally designating cumulative $P^2$ as a different estimator.
3. **Multi-Budget Factorial Blanking Extension:**
   - Added `blanking=True` evaluation alongside `blanking=False` in `evaluate_lopo_arm_at_budget()`, tracking actual seizures lost to blanking via exact hit map diffs.
4. **Content-Addressable Provenance Migration:**
   - Replaced all `get_git_commit()` calls with `optimization/provenance.py` SHA-256 digests and pre-overwrite JSON archiving into `optimization/archive/`.
5. **Toolchain Resolution Fallback:**
   - Added automatic detection of Seeeduino Arduino15 ARM GCC paths in `tests/test_c_harness_and_normalizer_parity.py` to ensure embedded size checks run reliably across environments.

---

## 10. Standalone Evaluation Package (< 500 MB Distribution)

To facilitate reproducible evaluation and compliance with portal upload ceilings (such as course LMS or automated evaluation platforms), a self-contained evaluation archive has been packaged at [`dist/AURA_evaluation_package.zip`](dist/AURA_evaluation_package.zip):

- **Archive File:** `dist/AURA_evaluation_package.zip`
- **File Size:** **308,551,614 bytes (294.26 MB)** (yielding **205.74 MB safety headroom** below the 500.00 MB limit)
- **SHA-256 Checksum:** `a06bcea7c96725c08d42dd6ebd5949db44b3128b6846c33b6b58411084f71b80`
- **Checksum Verification File:** [`dist/AURA_evaluation_package.zip.sha256`](dist/AURA_evaluation_package.zip.sha256)
- **Files Packed:** 259 files (complete source tree, C firmware pipeline, PyTorch models, pre-registration configs, full test suites, verification .map/nm artifacts, dataset manifest, and bundled clinical recordings)

### Evaluation Entrypoint
Once extracted, the entire system can be evaluated with a single command:
```bash
# Full evaluation: verifies SHA-256 integrity, displays multi-budget benchmarks, and runs test suite
python run_evaluation.py

# Fast evaluation: verifies SHA-256 integrity and displays multi-budget benchmarks
python run_evaluation.py --fast
```

