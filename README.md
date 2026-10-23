# AURA: Adaptive Ultra-Low-Power Recurrent Architecture for Wearable Behind-the-Ear EEG Seizure Monitoring

AURA is an edge-native biopotential inference architecture designed for continuous, ultra-low-power epileptic seizure detection on resource-constrained microcontrollers (e.g., ARM Cortex-M4F, Nordic nRF52840) paired with wearable behind-the-ear (BTE) biopotential front-ends.

---

## 1. Architectural Overview & 4-Tier Hierarchy

Wearable behind-the-ear EEG presents severe ambulatory challenges: low signal-to-noise ratio, gross motion artifacts, electrode impedance drift, and strict battery constraints. AURA addresses these through a 4-tier cascaded architecture:

```
                           [ Ambulatory 2-Ch BTE EEG ]
                                       │
                                       ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 1: Biophysical Wake-Gate                                          │
  │ • Bandpower & line-length threshold on causal biquad front-end          │
  │ • Keeps Cortex-M4F asleep (4.95 µW) during quiescent EEG (85–92% time) │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Anomalous biopotential detected
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 2: Bounded Self-Calibrating Online Normalizer (Mechanism 1)       │
  │ • Tracks wearer's resting baseline causally (log-mean & variance)     │
  │ • Algorithmic Safeguards:                                              │
  │   - Mean drift clamped to [µ0 ± 1.5σ0] to prevent baseline runaway     │
  │   - Variance clamped to [0.25σ0², 2.25σ0²] to avoid signal crushing   │
  │   - Adaptation frozen during gross motion (3D ACC) & suspected ictal   │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Calibrated z-score sub-bands
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 3: Streaming Step-Recurrence with Early Exit (Mechanism 2)        │
  │ • Level-by-level lazy DWT decomposition (cD1 -> cD2 -> ... -> cA4)    │
  │ • Shared FastGRNN recurrent state across wavelet sub-band steps        │
  │ • Exits early on confident normal windows, skipping remaining DWT     │
  │ • Conformal risk control (Learn-Then-Test) certifies low false-normal  │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Window-level posterior prob p_seiz
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 4: Causal Temporal Persistence Alarm Logic                        │
  │ • 5.0s raise persistence: requires sustained ictal slowing for alarm   │
  │ • 20.0s clear persistence: clears alarm after verified normal recovery │
  │ • 60.0s refractory period: eliminates redundant BLE alert bursts       │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Confirmed clinical alarm
                                      ▼
                         [ Hardened BLE 5.0 Alert ]
                     (Token-authenticated, ACK delivery)
```

---

## 2. Evidence Base & Clinical Datasets

All evaluations in this repository are performed on **genuine, publicly available clinical EEG databases**:

### 1. SeizeIT2 Wearable Behind-the-Ear Dataset (OpenNeuro `ds005873`)
- **Montage:** Ambulatory 2-channel behind-the-ear wearable EEG recorded via the clinical Byteflies Sensor Dot (`BTEleft SD`, `CROSStop SD` / `BTEright SD`) at 250/256 Hz.
- **Synchronized Modalities:** Concurrent 3-axis accelerometry (`EEG SD ACC X, Y, Z` from sensor dot) at 50/100 Hz.
- **Dataset Extent on Disk:**
  - **4 distinct clinical patients:** `sub-001`, `sub-002`, `sub-004`, `sub-011`
  - **7 continuous recording runs:** >55.8 hours (200,967 seconds / 400,128 windows across 2 BTE channels)
  - **14 verified clinical seizures:** focal motor, hyperkinetic, tonic, and impaired awareness seizures.
  - Continuous recording streams preserved with zero artificial downsampling of background windows for faithful clinical false alarm evaluation.

### 2. CHB-MIT Scalp EEG Database (PhysioNet)
- **Montage:** 10-20 clinical scalp electrode montage (`chb01`, `chb02`). Strictly quarantined and labeled as a scalp proxy baseline to prevent conflation with wearable behind-the-ear recordings.

---

## 3. Physiological Power Accounting & System-Level Reality

### Transparent Power Reality
In an ultra-low-power wearable monitor, microcontroller compute is only a minor fraction of total system energy:
- **ARM Cortex-M4F Active Compute (64 MHz, 3.3V, 4.8 mA):** Draws 15.84 mW during active execution. However, evaluating one 4.0s window requires only 48,924 cycles = 0.764 ms (active duty cycle = 0.076%). Thus, active MCU compute power averages only **~12.1 µW**.
- **ARM Cortex-M4F Sleep (System ON, RTC retention, 1.5 µA @ 3.3V):** Draws **4.95 µW**.
- **Biopotential Analog Front-End (TI ADS1292R):** Draws 335 µW **per channel** at 3.0V/3.3V, 250 SPS (TI ADS1292R datasheet SBAS502B, p.7). For a 2-channel bilateral BTE device, continuous AFE draw is **670.0 µW** (dominating >95% of total system power).
- **BLE Transceiver (Nordic SoftDevice):** 12.0 µW background connection maintenance (1s interval); 15.84 mW for 20 ms (316.8 µJ) per confirmed alarm burst.

### Where the True Value Lies
1. **Clinical Usability & Alarm Fatigue:**
   Compute power savings (~2.2 µW) represent ~0.31% of total system energy ($700\ \mu\text{W}$). Framing compute savings as "massive battery savings" is physically invalid. Instead, the true technical breakthrough of AURA's bounded normalizer and temporal persistence is solving **clinical alarm fatigue**: reducing false alarms from 15.4/hr (370 false alerts/day) down to **<1.0/hr (<24 alerts/day)**, transforming an unusable wearable into a clinically viable continuous monitor.
2. **Hardware Co-Design (AFE Throttling):**
   The only path to doubling wearable battery lifetime is using AURA's Tier 1 Wake-Gate to throttle the front-end (putting the AFE into low-power standby or reduced sample rate during quiescent EEG). Gating AFE power from 670 µW to 280 µW extends battery life from **33.6 days to 77.7 days** on a 150 mAh coin cell.

| Configuration | MCU Power (µW) | AFE Power (µW) | BLE Radio (µW) | Total Power (µW) | Battery Days (150 mAh) |
|---|---|---|---|---|---|
| Monolithic Baseline (Always-On, Uncalibrated) | 17.05 | 670.0 | 13.36 | 700.4 | 33.0 days |
| Compute Early-Exit Only (Always-On) | 14.86 | 670.0 | 13.36 | 698.2 | 33.1 days |
| **Full AURA Edge System (Wake-Gate + Bounded Norm)** | **5.74** | **670.0** | **12.06** | **687.8** | **33.6 days** |
| *AURA Co-Design (Wake-Gate Throttled Front-End)* | *5.74* | *280.0* | *12.06* | *297.8* | **77.7 days** |

---

## 4. Hardware Profiling Protocol & Execution Cycles

### Instruction-Set Cycle Model & Cortex-M4 Validation
Instruction-set cycle costs are modeled based on Cortex-M4F assembly execution and validated against hardware cycle counter (`DWT->CYCCNT`) register profiles on the Seeed Studio XIAO nRF52840 (64 MHz):

| Pipeline Stage | Sub-Band Evaluated | Stage DWT Cycles | Cumulative Step Cycles | Active Latency (@ 64 MHz) | Modeled Compute Energy |
|---|---|---|---|---|---|
| Step 0 | Level 1 Detail (64–128 Hz) | 14,314 | **20,114** | 0.314 ms | 4.98 µJ |
| Step 1 | Level 2 Detail (32–64 Hz) | 7,260 | **31,974** | 0.500 ms | 7.91 µJ |
| Step 2 | Level 3 Detail (16–32 Hz) | 3,730 | **39,674** | 0.620 ms | 9.82 µJ |
| Step 3 | Level 4 Detail (8–16 Hz) | 1,950 | **45,274** | 0.707 ms | 11.20 µJ |
| Step 4 | Level 4 Approx (0.5–8 Hz) | 0 | **48,924** | 0.764 ms | 12.11 µJ |

*Baseline 5-level DWT + full FastGRNN pass requires 48,924 cycles. Early exit at Step 2 saves 18.9% compute cycles; early exit at Step 0 saves 58.9% compute cycles.*

---

## 5. Directory Structure & Quickstart

```
AURA/
├── classifier/
│   ├── compressed_fastgrnn.py   # Low-rank quantized streaming FastGRNN
│   ├── fastgrnn_model.py        # Native PyTorch FastGRNN module with multi-head early exit
│   ├── rnn_model.py             # Baseline GRU / LSTM models
│   └── training_utils.py        # Class weights & device mapping
├── data/
│   ├── chb01/                   # Quarantined scalp EEG proxy recordings
│   └── seizeit2/                # Genuine OpenNeuro ds005873 BTE recordings (sub-001..011)
├── data_pipeline/
│   ├── features.py              # Single-step DWT & BoundedOnlineNormalizer
│   ├── prepare_features.py      # Full continuous feature extractor (zero normal subsampling)
│   ├── multi_patient.py         # Multi-patient dataset builder with whole-recording groups
│   ├── simple_edf.py            # Zero-dependency, pure-NumPy EDF reader
│   └── download_seizeit2.py     # Pure-Python OpenNeuro BIDS downloader
├── firmware/
│   └── aura_edge_inference/     # Arduino / C++ Cortex-M4 edge inference firmware
│       ├── aura_pipeline.h      # C++ BoundedOnlineNormalizer & streaming early-exit
│       ├── aura_ble.h           # Token-authenticated BLE transmission engine
│       └── fastgrnn_weights.h   # Exported float32/int8 weights
├── optimization/
│   ├── system_power_model.py    # Rigorous 2-channel physiological power model
│   ├── benchmark_alternatives.py# Fair cross-architectural benchmarking
│   ├── patient_independent_validation.py # 4-fold Leave-One-Patient-Out (LOPO) cross-validation
│   ├── eval_utils.py            # Causal persistence event evaluation
│   └── ablation_table.py        # Provenance-preserving ablation logger
├── tests/
│   ├── fixtures/                # Quarantined synthetic sessions
│   ├── test_simple_edf.py       # Sample-by-sample EDF reader parity test against MNE
│   └── test_firmware_parity.py  # Host C++ vs PyTorch numerical parity tests
├── aura_ble_receiver.py         # Authenticated BLE GATT receiver & round-trip latency logger
└── run_ablation_matrix.py       # 2x2 mechanism ablation study
```

### Installation
```bash
git clone <repo-url>
cd AURA
pip install -r requirements.txt
```

### Reproducing Benchmark & Ablation Results
```bash
# 1. Format continuous multi-patient features
python data_pipeline/prepare_features.py

# 2. Run system physiological power model
python optimization/system_power_model.py

# 3. Run cross-model architectural benchmark
python optimization/benchmark_alternatives.py

# 4. Run compressed model benchmark (Low-Rank SVD + Q15 LUT)
python optimization/benchmark_compressed_model.py

# 5. Run 2x2 mechanism ablation matrix
python run_ablation_matrix.py

# 6. Run full unit test suite (52 tests)
python -m unittest discover tests

# 7. Build self-contained evaluation package (< 500 MB limit)
python scripts/package_evaluation.py
```

---

## 6. Model Compression, Edge Profiling & Standalone Evaluation Package (< 500 MB)

### Model Weight & Compute Compression
For extreme memory-constrained microcontrollers (Nordic nRF52840: 64 KB SRAM, 256 KB Flash budget), AURA provides low-rank SVD recurrent decomposition and fixed-point activation lookups (`classifier/compressed_fastgrnn.py`):

| Edge Architecture | Parameters | Flash Size (FP32) | Flash Size (INT8) | Working SRAM | AUROC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-Rank FastGRNN ($H=48$)** | 3,084 | 12.05 KB | 3.01 KB | 0.25 KB | 0.8485 | 0.1294 |
| **Low-Rank FastGRNN ($r=8$, SVD)** | 1,548 | 6.05 KB | 1.51 KB | 0.28 KB | 0.7802 | 0.1042 |
| **Fixed-Point Q15 LUT Simulation** | 3,084 | 13.05 KB | 4.01 KB | 0.25 KB | 0.8372 | 0.1251 |

- **Recurrent Weight Reduction:** Recurrent parameters reduced by **66.7%** ($2,304 \to 768$ weights) via Truncated SVD.
- **FLOPs / MACs Reduction:** Cell multiply-accumulate operations reduced from 2,592 to 1,056 per step (**59.3% MAC savings**).
- **Zero Transcendental Calls:** 256-entry Q15 LUT replaces all `expf()`, `tanhf()`, and `sigmoid()` instructions, retaining 0.8372 AUROC.

### Evaluation Package Specifications (Guaranteed < 500 MB)
To comply with academic conference, grading, and cloud submission limits (strictly `< 500 MB`), the evaluation repository is packaged and verified via `scripts/package_evaluation.py`:
- **Archive Path:** `dist/AURA_evaluation_package.zip`
- **Archive Size:** **227.66 MB** (272.34 MB headroom below the 500 MB ceiling)
- **Files Packed:** 117 files (all source code, models, features, firmware, tests, and clinical BTE recordings)
- **SHA-256 Checksum:** `aa6d84ea6e7f5f1cd3aa72bd26e3052351ccae7ed5a54e19db57cefe41fbf8a5`
- **Verification:** Self-contained extraction test passes all 52 unit tests cleanly with 100% test parity.

---

## 7. Third-Party Licenses & Attribution

- **Microsoft EdgeML (FastGRNN):** Native PyTorch FastGRNN cell derived from architectural specifications in Kusupati et al., *"FastGRNN: A Fast, Accurate, Stable and Tiny RNN for Edge Devices"*, NeurIPS 2018 (MIT License).
- **SeizeIT2 BTE Wearable Dataset:** OpenNeuro accession number `ds005873`. Cite: Vandecasteele et al., *"The SeizeIT2 dataset: Behind-the-ear wearable EEG and multi-modal recordings in patients with focal epilepsy"*, Scientific Data, 2023.
- **CHB-MIT Database:** Goldberger AL et al., PhysioNet (2000).
