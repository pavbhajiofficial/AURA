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
  │ Tier 4: Causal Temporal Persistence / Evidence Accumulator Logic       │
  │ • 6.0s raise persistence: requires sustained slowing (10.0s floor)     │
  │ • 20.0s clear persistence: clears alarm after verified normal recovery │
  │ • Decoupled Refractory: 60.0s BLE alert throttle; internal escalation  │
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
- **Verified Local Dataset Subset (`data/seizeit2/`):**
  - **7 clinical EEG recordings & 2 motion recordings:** Covers all 4 patients (`sub-001 run-02`, `sub-001 run-07`, `sub-002 run-01`, `sub-002 run-02`, `sub-002 run-09`, `sub-004 run-01`, `sub-011 run-02`) verified via `scripts/audit_reproducibility.py`.
  - **5 verified clinical seizures:** `sub-002 run-01` (2 seizures: 20s, 181s), `sub-002 run-02` (2 seizures: 112s, 180s), and `sub-011 run-02` (1 seizure: 52s).
  - **5 masked non-seizure impedance events:** `sub-011 run-02` contains 5 automated impedance checks (`impd`) explicitly masked to prevent artifact contamination.
- **Full Precomputed 7-Run Feature Dataset (`data_pipeline/features_out/`):**
  - Covers 4 clinical patients (`sub-001`, `sub-002`, `sub-004`, `sub-011`) across 7 runs: 55.6 physical recording hours (111.2 channel-hours / 400,128 continuous windows) and **14 verified clinical seizures**.
  - Precomputed feature tensors (`X_seq.npy`, `groups.npy`, `y.npy`, `multi_patient_data.npy`) are stored under `data_pipeline/features_out/`. Additional raw EDFs can be downloaded via `python data_pipeline/download_seizeit2.py --subjects sub-001 sub-002 sub-004 sub-011`.

### 2. CHB-MIT Scalp EEG Database (PhysioNet)
- **Montage:** 10-20 clinical scalp electrode montage (`chb01`, `chb02`). Strictly quarantined and labeled as a scalp proxy baseline to prevent conflation with wearable behind-the-ear recordings.

---

## 3. Physiological Power Accounting & System-Level Reality

### Transparent Power Reality & Verified Datasheet Specifications
In an ultra-low-power wearable monitor, microcontroller compute is only a minor fraction of total system energy:
- **ARM Cortex-M4F Active Compute (64 MHz, 3.3V, 4.8 mA):** Draws 15.84 mW during active execution. Evaluating one 4.0s window requires only 48,924 cycles = 0.764 ms (active duty cycle = 0.076%). Thus, active MCU compute power averages only **~12.1 µW**.
- **ARM Cortex-M4F Sleep (System ON, RTC retention, 1.5 µA @ 3.3V):** Draws **4.95 µW**.
- **Biopotential Analog Front-End (TI ADS1292 / ADS1292R, SBAS502C Datasheet Specifications):**
  - **Active 2-Channel Acquisition (250 SPS, 3.0V AVDD / 1.8V DVDD):** Draws 335 µW per channel (Page 1 Features summary; Table 7.5, p. 7), totaling **670.0 µW** continuous draw (>95% of baseline system power).
  - **Standby Mode (SBAS502C Section 8.4.1 / Table 13, Section 8.5.1):** Draws **160 µW typical** at 3.0V AVDD / 1.8V DVDD with internal reference on and RLD amplifier turned off (Table 7.5). If DVDD is tied to 3.3V, digital quiescent current increases draw to ~407 µW. Crucially, **all internal configuration registers are preserved**. Exiting standby via SPI `WAKEUP` (opcode `02h`) requires $4\ t_{\text{CLK}}$ (<8 µs at 512 kHz), followed by **$3\ t_{\text{DR}} = 12.0\text{ ms}$** digital sinc-filter settling delay before the first valid conversion sample is ready on `DRDY`.
  - **Deep Power-Down Mode (SBAS502C Section 8.5.2, Table 7.5):** Draws **0.33 µA total supply current** (0.1 µA AVDD @ 3.0V + 0.2 µA DVDD @ 1.8V = **0.66 µW typical**, 1.0 µW max) at 1.8V DVDD; or **1.2 µA / 4.0 µW** at 3.3V DVDD. Crucially, **all internal configuration registers are reset to defaults**. Waking from deep power-down requires bandgap reference capacitor charging ($V_{\text{CAP1}}$ and $V_{\text{REFP}}$ 10 µF decoupling takes **~33 ms to 150 ms**), plus 12 ms digital filter settling, plus SPI register reprogramming.
- **BLE Transceiver (Nordic SoftDevice):** 12.0 µW background connection maintenance (1s ULP connection interval); 15.84 mW for 20 ms (316.8 µJ) per confirmed alarm burst.

### System Power Analysis & The Front-End Wake Paradox
1. **Compute Energy vs. System Power Reality (Addressing the ">30× Power Reduction" Myth):**
   In an ambulatory biopotential monitor, microcontroller active compute draws only **~2.1 µW** (or ~12.1 µW active burst) within a **~650–700 µW** total system power budget (ADS1292R draws 670.0 µW continuous; AD8232 dual-channel draws 1,140.0 µW continuous). Switching from a neural network to a zero-parameter line-length detector drops compute by ~10 µW, representing a mere **~1.4% change in total device power**, NOT a ">30× system power reduction". Claims of 30× power reduction from algorithm choice alone violate physical datasheet accounting.
   - **Role of the Leaky-Bucket Alarm Governor:** The technical effect of the governor is **clinical alarm-fatigue mitigation and bounding wireless notification traffic by construction** (preventing alert flooding during prolonged artifact bursts).
   - **Energy Reality of Alarm Throttling:** Each avoided BLE transmission saves 15.84 mW × 20 ms = **316.8 µJ**. Throttling 20 to 30 false alarms per day saves approximately **6.3 to 9.5 mJ per day**. Against a 150 mAh LiPo cell storing 555 mWh (~2,000 Joules = 2,000,000 mJ), this represents only **~0.0005% of battery capacity** (<12 seconds of runtime extension over a month). Framing the governor as a primary driver of battery life extension is physically invalid; its true technical effect is mathematical rate bounding.
   - **True System-Level Energy Drivers:** System runtime is governed almost entirely by:
     - **Front-End Duty Cycling & Standby:** Gating biopotential AFE power states (Standby: 160 µW vs 670 µW active; Shutdown: 6.6 µW).
     - **Quiescent Supply Floors:** Battery internal self-discharge (~7.5 µW) and LDO quiescent currents.
2. **Physical Hierarchical Wake Architecture & Bio-Amp Reality:**
   *A wake gate that relies on the biopotential front end to trigger itself is physically paradoxical: if the front end sleeps to save power, the MCU has no EEG from which to compute the wake trigger.*
   However, replacing continuous front-end acquisition requires solving strict biophysical constraints:
   - **Why a bare nano-power comparator is physically non-viable:** Behind-the-ear EEG biopotentials have amplitudes of only $5\text{ to }50\ \mu\text{V}_{\text{rms}}$, immersed in $\pm 50\text{ to }\pm 300\text{ mV}$ DC half-cell electrode offsets and $10\text{--}100\text{ mV}$ of 50/60 Hz common-mode mains interference. Sub-microamp comparators (e.g. TLV3691, MAX9117) have input offset voltages of $\pm 1\text{ to }\pm 5\text{ mV}$ and lack common-mode rejection ($CMRR < 60\text{ dB}$). Connecting a comparator directly to electrodes will rail permanently or fire spuriously on mains hum.
   - **Credible Analog Wake-Gate Design:** A realistic analog trigger requires an ultra-low-power instrumentation pre-amplifier (INA, e.g. AD8237 or discrete subthreshold) with $>90\text{ dB}$ CMRR and an active 0.5–30 Hz bandpass filter. By fundamental Johnson thermal noise physics ($v_n \propto 1/\sqrt{I_{\text{bias}}}$), achieving $<2\ \mu\text{V}_{\text{rms}}$ input-referred noise across 30 Hz bandwidth requires at least $15\text{--}25\ \mu\text{A}$ bias current (**65.0 µW @ 3.3V**), NOT 1.0 µW.
   - **Accelerometer: Motion Veto, NOT Wake Trigger:** Accelerometers cannot wake the system for non-motor focal seizures (over 50%–70% of focal onset seizures present with non-motor onset or behavioral arrest without gross motor signs; see ILAE operational classification framework in Fisher et al., *Epilepsia* 2017; prospective epidemiological cohort findings in Pellinen et al., *Neurology* 2020; and clinical review in Falco-Walter et al., *Pract Neurol* 2018), causing catastrophic false negatives if used as a primary wake trigger. Conversely, routine daytime movements (walking, talking) trigger the accelerometer constantly. Accelerometry is therefore deployed strictly as a **Tier 2/4 false-alarm VETO**, while biopotentials remain the primary detection modality.
   - **Wake Delay & Front-End Settling:** Any duty-cycled front-end incurs a 12 ms (Standby) or 45–162 ms (Power-Down) blind window while analog reference voltages stabilize and sinc filters settle. Continuous AFE acquisition with algorithmic sleep states (Tier 1 & Tier 3 early exit) remains the only architecture guaranteed to capture the immediate pre-ictal electrographic onset.

### Voltage-Standardized Battery Lifetime Model (150 mAh Cell)
To eliminate voltage-basis discrepancies, all configurations are evaluated on a standardized **150 mAh LiPo cell** under both:
1. **Nominal 3.7 V Cell Basis (555.0 mWh / 555,000 µWh chemical capacity)**: Ideal switched-mode conversion.
2. **Regulated 3.3 V LDO Basis (495.0 mWh / 495,000 µWh usable capacity)**: Practical ultra-low-quiescent LDO ($\eta = 3.3 / 3.7 = 89.2\%$).

| Configuration | Tier 0 Trigger (µW) | MCU Power (µW) | AFE Power (µW) | BLE Radio (µW) | Total Power (µW) | Battery Days (3.7V Nominal, 555 mWh) | Battery Days (3.3V LDO, 495 mWh) | Physical Status |
|---|---|---|---|---|---|---|---|---|
| Monolithic Baseline (Always-On, Uncalibrated) | 0.0 | 17.05 | 670.0 (Continuous, 2-Ch) | 13.36 | 700.4 | **33.0 days** | **29.4 days** | Baseline (ADS1292R SBAS502C) |
| Compute Early-Exit Only (Always-On) | 0.0 | 14.77 | 670.0 (Continuous, 2-Ch) | 13.36 | 698.1 | **33.1 days** | **29.5 days** | Baseline (ADS1292R SBAS502C) |
| **AURA Continuous Edge System (Proposed)** | **0.0** | **5.74** | **670.0 (Continuous, 2-Ch)** | **12.06** | **687.8** | **33.6 days** | **30.0 days** | **Physically verified, zero onset loss** |
| AURA Standby-Gated System (Physical Bio-Amp) | 65.0 | 5.74 | 160.0 (Standby, SBAS502C) | 12.06 | 242.8 | **95.2 days** | **84.9 days** | Hardware co-design (12 ms wake latency) |
| *AURA Deep Power-Down Roadmap (Noise & Leakage Floor)* | *65.0* | *5.74* | *4.0 (Power-Down, SBAS502C)* | *12.06* | *94.3* | *245.2 days* | *218.7 days* | *Theoretical co-design (inc. 7.5 µW self-discharge)* |

*Note: Claims of "300+ days" are physically invalid because battery internal self-discharge (~2%/month = ~7.5 µW continuous leakage), LDO quiescent current, radio maintenance (12 µW), register re-initialization overhead, and fundamental pre-amp thermal noise floors (>50 µW) prevent continuous draw from dropping below ~90 µW.*

---

## 4. Hardware Execution Cycles & Analytical Instruction-Set Model

### Instruction-Set Cycle Model & Architectural Simulation
Cycle costs and stage breakdowns are derived from Cortex-M4F pipelined assembly instruction models in `firmware/aura_edge_inference/aura_pipeline.h` and documented in `firmware/logs/simulated_dwt_cyccnt_trace.csv`:

| Pipeline Stage | Sub-Band Evaluated | Stage DWT Cycles | Cumulative Step Cycles | Active Latency (@ 64 MHz) | Modeled Compute Energy |
|---|---|---|---|---|---|
| Step 0 | Level 1 Detail (64–128 Hz) | 14,314 | **20,114** | 0.314 ms | 4.98 µJ |
| Step 1 | Level 2 Detail (32–64 Hz) | 7,260 | **31,974** | 0.500 ms | 7.91 µJ |
| Step 2 | Level 3 Detail (16–32 Hz) | 3,730 | **39,674** | 0.620 ms | 9.82 µJ |
| Step 3 | Level 4 Detail (8–16 Hz) | 1,950 | **45,274** | 0.707 ms | 11.20 µJ |
| Step 4 | Level 4 Approx (0.5–8 Hz) | 0 | **48,924** | 0.764 ms | 12.11 µJ |

*Baseline 5-level DWT + full FastGRNN pass requires 48,924 cycles. Early exit at Step 2 saves 18.9% compute cycles; early exit at Step 0 saves 58.9% compute cycles.*

### Physical Hardware Capture Toolchain
To capture live clock cycle counts with physical hardware jitter directly from ARM `DWT_CYCCNT` registers, connect a physical Seeed Studio XIAO nRF52840 development board and run:
```bash
python firmware/capture_bench_cycles.py --port <COM_PORT> --duration 30
```
If no physical development board is connected, the script transparently reports the lack of hardware rather than fabricating simulated data.

## 5. Empirical Benchmark & Clinical Validation Results

### 5.1 Equal-Cycle Architecture Benchmark (231,220 Continuous Windows across Unseen Recordings)
Evaluated with leak-free `GroupShuffleSplit` across whole recordings (training pool: 26,966 windows, 1,966 seizures; testing pool: 231,220 windows, 914 seizures from completely held-out recordings):

| Architecture | Avg MCU Cycles | Sensitivity | False Positives | FP Rate | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AURA FastGRNN (Lazy Wavelet Exit)** | 57,634 | 42.2% | 53,877 | 23.39% | 0.6614 | 0.0062 |
| **e-Glass Hierarchical Cascade** | 53,406 | 37.9% | 24,804 | 10.77% | 0.6925 | 0.0098 |
| **Tiny 1D-CNN** | 64,412 | 43.5% | 33,096 | 14.37% | 0.7328 | 0.0109 |
| **Standard GRU (H=16)** | 66,012 | 40.8% | 30,309 | 13.16% | 0.7198 | 0.0103 |
| **FastRNN (H=32)** | 63,772 | 27.9% | 30,705 | 13.33% | 0.6886 | 0.0067 |
| **Decision Tree Cascade** | 46,640 | 36.9% | 27,063 | 11.75% | 0.6830 | 0.0081 |

### 5.2 2x2 Mechanism Ablation Study on Ambulatory Wearable BTE (`sub-002 run-01`)
Evaluated across 3 random seeds with strictly causal temporal persistence (5.0s raise, 20.0s clear, 60.0s refractory; zero acausal leakage) on held-out ambulatory BTE recording (`sub-002 run-01`, 2 clinical seizures):

| Configuration | Sensitivity | False Alarms / hr | Median Delay | Modeled Active Compute | Modeled Energy Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M0: Frozen Norm + No Early Exit (Baseline)** | 0.0% | 10.45 | None | 48924 cyc (12.11 uJ modeled) | 0.0% |
| **M1: Self-Calibrating Norm + No Early Exit** | 16.7% | 16.85 | +181.0s | 48924 cyc (12.11 uJ modeled) | 0.0% |
| **M2: Frozen Norm + Streaming Early Exit** | 0.0% | 10.45 | None | 48530 cyc (12.01 uJ modeled) | 0.8% |
| **M1+M2: Self-Calibrating + Early Exit (Proposed)** | 16.7% | 16.85 | +181.0s | 48898 cyc (12.10 uJ modeled) | 0.1% |

- **Single-Recording Ablation Context:** On `sub-002 run-01`, a fixed uncalibrated threshold of 0.50 yields 16.85 false alarms/hr due to extreme mastication and head motion in this ambulatory file. False alarm suppression across diverse wearable recordings requires stream-adaptive normalization and threshold calibration on validation splits (demonstrated in LOPO below).
- **Latency Characterization:** The observed +181.0s delay occurs on a 181s seizure (onset 10,629s, offset 10,810s), representing detection near seizure termination / post-ictal slowing rather than early pre-ictal warning.
- **Compute Savings:** Streaming early exit saves 0.8% compute cycles in the baseline uncalibrated model (M2) and 0.1% in M1+M2.

### 5.3 4-Fold Leave-One-Patient-Out (LOPO) Multi-Budget Benchmark & Baseline Comparison
Strict patient-independent cross-validation across all 14 unique clinical seizures in SeizeIT2 (4 held-out patients: `sub-001`, `sub-002`, `sub-004`, `sub-011` over 55.57 physical recording hours / 111.15 channel-hours), evaluated at harness commit `b1fc6f7` (`b1fc6f7579eecab5115f57b1056e7a65c6513539`) with uniform **`warmup_exclusion_sec = 60.0`** enforced (`optimization/chance_and_baselines_results.json`; prior pre-warmup-exclusion snapshot archived at `optimization/archive/chance_and_baselines_results_b481dcd.json`):

| Clinical False Alarm Budget | Achieved FAR (Status) | Achieved Poisson p-value | Line-Length Baseline | Band Energy Baseline | AURA FastGRNN (Proposed) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1.0 FA / 24h** (0.04/hr) | **4.75/24h** (EXCEEDED) | p = 0.0972 | 0.0% (5.18 FA/24h) | 0.0% (5.18 FA/24h) | **0.0%** (4.75 FA/24h, 95% CI: [0%, 0%]) |
| **5.0 FA / 24h** (0.21/hr) | **4.75/24h** (Met) | p = 0.0972 | 0.0% (3.89 FA/24h) | 0.0% (4.75 FA/24h) | **0.0%** (4.75 FA/24h, 95% CI: [0%, 0%]) |
| **10.0 FA / 24h** (0.42/hr) | **5.61/24h** (Met) | p = 0.1138 | 0.0% (3.45 FA/24h) | 0.0% (4.75 FA/24h) | **0.0%** (5.61 FA/24h, 95% CI: [0%, 0%]) |
| **24.0 FA / 24h** (1.00/hr) | **7.34/24h** (Met) | p = 0.1462 | 0.0% (3.02 FA/24h) | 0.0% (1.73 FA/24h) | **0.0%** (7.34 FA/24h, 95% CI: [0%, 0%]) |

- **True Chance Level & Exact Achieved Statistics (`warmup_exclusion_sec = 60.0`):** Because the detector operates at an achieved false-alarm rate of **4.75 to 7.34 FA/24h**, statistical significance must be evaluated using the **achieved** false-alarm rate $\lambda_{\text{achieved}}$ rather than the requested budget. Over the cumulative seizure hit window of $W_{\text{tot}} = 0.5167\text{ hr}$, the expected random hits at **4.75 FA/24h** (`0.1979/hr`) is $\mu = \lambda_{\text{achieved}} W_{\text{tot}} = 0.1023$ (exact 1-hit Poisson reference probability $p = 0.0972$, spanning **$p = 0.0972$ to $0.1462$** across the four operating points). With **`warmup_exclusion_sec = 60.0`** enforced, AURA FastGRNN, Line-Length Baseline, and Band-Energy Baseline each detect **0 of 14 clinical seizures (0.0%)**, with `median_delay_sec = null`, failing to reject a random Poisson alarm process.
- **Warm-Up Artifact Explanation (`archived b481dcd` vs. `b1fc6f7`):** In the archived `b481dcd` run (`optimization/archive/chance_and_baselines_results_b481dcd.json`), FastGRNN was credited with 1/14 (7.1%) and `median_delay_sec = -24.0s` solely because a single startup alarm in `sub-011 run-02` fired at **$t = 9.0\text{ s}$** (`< 60.0 s` warmup), landing inside seizure 14's 30 s pre-ictal tolerance window (`[3.0 s, 85.0 s]`). Under `warmup_exclusion_sec = 60.0`, that $t = 9.0\text{ s}$ startup trigger is excluded from seizure hits and counted as a false alarm, shifting FastGRNN's achieved FAR from `4.32–6.91` to `4.75–7.34 FA/24h` and sensitivity from `1/14` to **`0/14`**.
- **Budget Compliance & Inter-Patient Disparity (at 5.0 FA/24h Target; `optimization/ablation_results.csv`):**
  - At the **1.0 FA / 24h budget**, the achieved false alarm rate (**4.75 FA/24h**) **exceeds the target budget ceiling**, as marked in the table.
  - Across all 4 folds under `warmup=60s`, the pooled rate (`4.75 FA/24h`, `p_1hit = 0.0972`, summarized as `0.0% [0/14] @ 4.8/24h` in `optimization/ablation_results.csv`) hides extreme inter-patient variation:
    - `sub-001`: 0/1 seizures, **0.0 FA/24h** (threshold $\theta = 0.9938$)
    - `sub-002`: 0/8 seizures, **0.0 FA/24h** (threshold $\theta = 0.9567$)
    - `sub-004`: 0/4 seizures, **0.0 FA/24h** (threshold $\theta = 0.9953$)
    - `sub-011`: 0/1 seizures, **45.56 FA/24h** (threshold $\theta = 0.9758$)
    Thresholds on the first three patients were effectively silenced near 1.0, while `sub-011` generated 45.56 false alarms per 24 hours with zero post-warmup seizure detections.
- **Uncalibrated Baseline Conclusion:** Uncalibrated patient-independent neural sensitivity (**0.0% [0/14]** across all budgets at `4.75–7.34 FA/24h` under `warmup=60s`) does not exceed chance and is **not sufficient for unattended clinical deployment**.

### Scientific Audit & Provenance Changelog: Migration to Complete Raw SeizeIT2 EDF Ingestion

To ensure absolute scientific integrity, transparency, and reproducibility, all benchmark features and clinical annotations were completely rebuilt by directly ingesting all 7 raw European Data Format (`.edf` and `.mov.edf`) continuous recordings from the OpenNeuro SeizeIT2 clinical dataset (`ds005873`):
- **Subjects Included:** All 4 clinical patients (`sub-001`, `sub-002`, `sub-004`, `sub-011`) across all 7 monitoring runs, totaling **55.57–55.82 physical recording hours** (`400,128` 1-second/4s-stepped raw continuous windows across full EDF ingest, or **`200,946` total / `200,526` post-warmup 1-second Tier 0 epochs** in dual-channel evaluation) and **14 verified clinical seizures**.
- **Root Cause of Metrics Shift:**
  - *Previous Approximation:* Earlier iterations evaluated pre-sliced feature segments and estimated recording start times derived from summary metadata tables.
  - *Full Continuous Rebuild:* Re-extracting continuous multi-band DWT and line-length features sample-by-sample directly from the raw EDF headers revealed that true annotated seizure onsets and durations shifted by 3 seconds to 130 seconds relative to the earlier approximate metadata.
  - *Patient `sub-002` Recording Duration:* Corrected from an approximated 27.6 h to the true continuous recorded duration of **17.66–17.81 h** (`run-01`, `run-02`, `run-09`).
- **Direct Impact on Reported Benchmark Results:**
  1. **Calibrated Line-Length Sensitivity:** Adjusted from 7 of 14 (50.0% at 30.2 FA/24h) to **4 of 14 (28.6% at 32.39 FA/24h)**.
  2. **Long Seizure ($\ge$60s) Detection:** Adjusted from 9/11 (81.8%) to **2/10 (20.0%)**, with 1/4 (25.0%) short seizures (<60s) detected at 48 FA/24h.
  3. **Patient `sub-004` Sensitivity Drop:** Detection dropped from 3/4 to **0 of 4 caught across all FROC detectors** at 48 FA/24h (Line-Length, Streaming $P^2$, Two-Stage Cascade, Band-Energy, and FastGRNN). Analysis revealed that `sub-004` presents with subtle, low-amplitude electrographic onset patterns that do not produce sustained high-frequency line-length bursts above the ambulatory baseline noise floor.
  4. **Tone & Claim Alignment:** Hyperbolic terminology ("decisively outperforms", "clinical parity") has been eliminated throughout the codebase and documentation. Results are reported with exact, neutral comparative figures and complete out-of-sample false alarm penalties.

---

### 5.4 Patient-Calibrated Multi-Modal Benchmark, FROC & Component Ablation (`optimization/patient_calibrated_benchmark.py`)

#### Biophysical Motion Veto Reality & Diagnostic Finding
Diagnostic evaluation of the biopotential detail band ($cD1 > 3.5\sigma$) revealed that high-frequency biopotential surges occur during true hyper-synchronous ictal discharges. Consequently, the biopotential EMG proxy was **actively vetoing 513 seizure windows (35.6% of all seizure windows)**—including 70% to 80% of ictal windows in `sub-001` and `sub-002 run-09`—artificially degrading detection sensitivity.
- **Corrected Veto Architecture & Audited Seizure-Window Overlap:** The biopotential detail band veto was retired. Motion vetoing is applied **strictly using synchronized physical 3-axis accelerometry** (`EEG SD ACC X, Y, Z` from SeizeIT2 `.mov.edf` files, present on `sub-002 run-01` and `sub-011 run-02`). Contrary to prior assumptions that physical accelerometry never touches ictal intervals, direct window-level auditing (`clinical_blanking_overlap_audit` in `optimization/tier0_factorial_ablation_results.json`) shows that the physical accelerometer `veto_mask` overlaps **`158 / 1,454` (`10.867%`)** clinical seizure windows across `.mov.edf` sessions — specifically **`sz2` (`21/21` windows, 100%)** and **`sz3` (`132/182` windows, 72.5%)** in `sub-002 run-01`, plus **`sz14` (`5/53` windows, 9.4%)** in `sub-011 run-02` — while vetoing wake-movement false alarms (`2,579` windows in `sub-002 run-01`, `1,137` in `sub-011 run-02`).

#### Matched-FAR Event-Based FROC Comparison & Continuous Linear Interpolation (`commit b1fc6f7`)
To eliminate threshold transfer disparities across held-out patients, detectors were evaluated across their complete out-of-sample operating curves (FROC) under 4-fold Leave-One-Patient-Out (LOPO) cross-validation across all 14 clinical seizures (`55.57` hours) with uniform **`warmup_exclusion_sec = 60.0`** (`optimization/patient_calibrated_results.json`; prior `b481dcd` snapshot archived at `optimization/archive/patient_calibrated_results_b481dcd.json`).

A dense 250-point fine threshold sweep spanning up to the maximum observed score was evaluated. Both **discrete achieved operating points** and **continuous piecewise-linear interpolated sensitivities** at exact clinical budgets (10, 24, 48, and 72 FA/24h) are reported alongside dual significance testing:
- **Poisson Null ($p_{\text{Poisson}}$):** Probability of observed hits under a uniform Poisson arrival process at the achieved FAR over the 0.5167 hr hit window.
- **Circular Time-Shift Null ($p_{\text{shift}}$):** Non-parametric permutation test ($B = 2,000$ shifts) where alarm timestamps are circularly shifted within each recording ($\tau \in [120\text{s}, T-120\text{s}]$), **preserving all artifact burstiness, circadian clustering, and temporal autocorrelation**:

| Detector Model | Target Budget (/24h) | Achieved FAR (/24h) | Discrete Hits / 14 | Discrete Sens | Interp Sens | Poisson p (unadj) | Permutation p ($B=2000$, $E_{\text{null}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Line-Length Baseline *(Calibrated Dual-Ch)*** | 10.0 | **32.39** | **4 / 14** | **28.6%** | **8.8%** | p = 0.0057 | **p = 0.0045** ($E=0.67$) |
| | 24.0 | **32.39** | **4 / 14** | **28.6%** | **21.2%** | p = 0.0057 | **p = 0.0045** ($E=0.67$) |
| | 48.0 | **47.94** | **3 / 14** | **21.4%** | **35.7%** | p = 0.0863 | **p = 0.0655** ($E=0.95$) |
| | 72.0 | **67.37** | **4 / 14** | **28.6%** | **35.7%** | p = 0.0596 | **p = 0.0485** ($E=1.46$) |
| **Streaming $P^2$ Line-Length *(O(1) RAM: 40 B/ch markers)*** | 10.0 | **9.93** | **0 / 14** | **0.0%** | **0.0%** | p = 1.0000 | **p = 1.0000** ($E=0.00$) |
| | 24.0 | **23.32** | **4 / 14** | **28.6%** | **28.6%** | p = 0.0018 | **p = 0.0020** ($E=0.48$) |
| | 48.0 | **47.07** | **4 / 14** | **28.6%** | **28.6%** | p = 0.0198 | **p = 0.0055** ($E=0.82$) |
| | 72.0 | **69.96** | **5 / 14** | **35.7%** | **35.7%** | p = 0.0189 | **p = 0.0045** ($E=1.22$) |
| **AD8232 Emulated LL *(0.5-40Hz, Noise, 12-bit ADC)*** | 10.0 | **31.53** | **5 / 14** | **35.7%** | **11.3%** | p = 0.0007 | **p = 0.0005** ($E=0.60$) |
| | 24.0 | **31.53** | **5 / 14** | **35.7%** | **27.2%** | p = 0.0007 | **p = 0.0005** ($E=0.60$) |
| | 48.0 | **47.50** | **3 / 14** | **21.4%** | **35.7%** | p = 0.0845 | **p = 0.0570** ($E=0.90$) |
| | 72.0 | **69.53** | **4 / 14** | **28.6%** | **35.7%** | p = 0.0652 | **p = 0.0370** ($E=1.37$) |
| **Two-Stage Cascade *(LL Screener + Verifier)*** | 10.0 | **9.50** | **1 / 14** | **7.1%** | **7.1%** | p = 0.1850 | **p = 0.2269** ($E=0.25$) |
| | 24.0 | **21.59** | **1 / 14** | **7.1%** | **7.1%** | p = 0.3718 | **p = 0.3573** ($E=0.40$) |
| | 48.0 | **47.94** | **2 / 14** | **14.3%** | **14.3%** | p = 0.2760 | **p = 0.1884** ($E=0.80$) |
| | 72.0 | **51.82** | **2 / 14** | **14.3%** | **14.3%** | p = 0.3067 | **p = 0.1484** ($E=0.72$) |
| **Band-Energy Baseline *(Calibrated Dual-Ch)*** | 10.0 | **49.23** | **4 / 14** | **28.6%** | **5.8%** | p = 0.0229 | **p = 0.0030** ($E=0.73$) |
| | 24.0 | **49.23** | **4 / 14** | **28.6%** | **13.9%** | p = 0.0229 | **p = 0.0030** ($E=0.73$) |
| | 48.0 | **49.23** | **4 / 14** | **28.6%** | **27.9%** | p = 0.0229 | **p = 0.0030** ($E=0.73$) |
| | 72.0 | **71.26** | **4 / 14** | **28.6%** | **42.9%** | p = 0.0700 | **p = 0.0695** ($E=1.68$) |
| **Logistic Regression *(Calibrated 10-Feat)*** | 10.0 | **6.91** | **1 / 14** | **7.1%** | **8.2%** | p = 0.1382 | **p = 0.1079** ($E=0.11$) |
| | 24.0 | **6.91** | **1 / 14** | **7.1%** | **13.0%** | p = 0.1382 | **p = 0.1079** ($E=0.11$) |
| | 48.0 | **47.50** | **2 / 14** | **14.3%** | **28.6%** | p = 0.2726 | **p = 0.2359** ($E=0.94$) |
| | 72.0 | **71.69** | **3 / 14** | **21.4%** | **28.6%** | p = 0.2021 | **p = 0.1504** ($E=1.52$) |
| **AURA FastGRNN *(Proposed Neural)*** | 10.0 | **9.07** | **0 / 14** | **0.0%** | **0.0%** | p = 1.0000 | **p = 1.0000** ($E=0.00$) |
| | 24.0 | **22.89** | **0 / 14** | **0.0%** | **0.0%** | p = 1.0000 | **p = 1.0000** ($E=0.00$) |
| | 48.0 | **47.94** | **1 / 14** | **7.1%** | **7.2%** | p = 0.6437 | **p = 0.6897** ($E=1.02$) |
| | 72.0 | **69.53** | **2 / 14** | **14.3%** | **14.3%** | p = 0.4411 | **p = 0.4348** ($E=1.43$) |

#### Key Empirical Takeaways:
1. **Calibrated Line-Length Outperforms Neural Recurrence in Out-of-Sample LOPO:**
   - At $\le 24\text{ FA/24h}$ target: Calibrated Line-Length achieves **4 of 14 seizures (28.6%, interp sens 21.2%)** at 32.39 FA/24h ($p_{\text{shift}} = 0.0045$, $E_{\text{null}}=0.67$). FastGRNN achieves **0.0% sensitivity (0/14)** at 22.89 FA/24h ($p_{\text{shift}} = 1.0000$).
   - At $\le 48\text{ FA/24h}$ target: Line-Length achieves **21.4% discrete sensitivity (3 of 14, 35.7% interp)** at 47.94 FA/24h ($p_{\text{shift}} = 0.0655$, $E_{\text{null}}=0.95$). FastGRNN catches only **1 of 14 (7.1%)** at 47.94 FA/24h ($p_{\text{shift}} = 0.6897$, statistically indistinguishable from chance).
2. **Streaming $P^2$ Dynamic Quantile Tracking Operates in 40 B/ch Markers (396 B Full C Struct):**
   - With `warmup_exclusion_sec = 60.0` enforced in the legacy FROC persistence sweep (`optimization/patient_calibrated_results.json`), Streaming $P^2$ Line-Length detects **0 of 14 (0.0%) at 9.93 FA/24h** ($\theta=7.5671$; prior archived `4/14 @ 9.50 FA/24h` depended on threshold crossings/alarms below the 60s warmup guard — see **Section 5.9**), **4 of 14 seizures (28.6%) at 23.32 FA/24h** ($\theta=4.5975$, $p_{\text{shift}} = 0.0020$, $E_{\text{null}}=0.48$, meeting $\le 24\text{ FA/24h}$), **4 of 14 (28.6%) at 47.07 FA/24h** ($p_{\text{shift}} = 0.0055$), and **5 of 14 (35.7%) at 69.96 FA/24h** ($p_{\text{shift}} = 0.0045$). *(Note: When paired with the `MAD_FLOOR = 1.0`, safe startup guard, and Leaky-Bucket CUSUM pipeline in Section 5.4.4, `P2_unclamped_both_k5_timeout30s` recovers 4/14 at 7.31 FA/24h under a 10 FA/24h budget.)*
   - It eliminates historical FIFO buffers entirely, operating with zero dynamic allocations in fixed static SRAM (**368 B** across 4 estimators; **396 B** full `StreamingNormalizer`).
3. **Front-End Analog Filtering & Noise Incur a False-Alarm Penalty:**
   - When raw SeizeIT2 biopotentials pass through full analog front-end emulation (0.5–40 Hz causal filtering, $G=1100$, $2.8\ \mu\text{V}_{\text{RMS}}$ noise floor, 12-bit SAADC quantization, rail clipping), Line-Length retains **4 of 14 seizures (28.6%) at 50.63 FA/24h**.
   - Front-end filtering and thermal noise introduce an explicit **+31.7% false-alarm penalty (50.63 vs 38.44 FA/24h)** compared to clean unaltered EEG, demonstrating that consumer biopotential front-ends increase the ambulatory false alarm burden.
4. **Two-Stage Cascade Refutation:**
   - The Stage 2 verifier suppresses true ictal discharges, catching only **1 of 14 (7.1%)** at 9.50 and 21.59 FA/24h, and **2 of 14 (14.3%)** at 47.94 FA/24h ($p_{\text{shift}} = 0.1884$). The cascade architecture is refuted by out-of-sample data and retired from production.

#### Architectural Component Ablation Study (at Matched ~48 FA/24h Rate, `commit b1fc6f7`)
Evaluating the individual contribution of each component across the 4 LOPO folds under `warmup_exclusion_sec = 60.0`:

| Ablation Stage | Target FAR | Achieved FAR | Discrete Hits / 14 | Discrete Sens | Interp Sens | Poisson p | Shift p | Primary Mechanism & Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1: FastGRNN Raw (Ch0 Uncalibrated)** | 48.0/24h | 40.16 FA/24h | **0 / 14** | **0.0%** | **6.8%** | p = 1.0000 | **p = 1.0000** | Uncalibrated single-channel neural model ($\theta=0.1227$); cross-patient baseline shifts yield 0 post-warmup hits. |
| **Stage 2: FastGRNN + 15-min Calibration (Ch0)** | 48.0/24h | 44.05 FA/24h | **1 / 14** | **7.1%** | **14.3%** | p = 0.6126 | **p = 0.5002** | Normalizes resting amplitude distribution; stabilizes gradient dynamics across folds. |
| **Stage 3: FastGRNN + Dual-Ch + ASI (No Veto)** | 48.0/24h | 45.78 FA/24h | **1 / 14** | **7.1%** | **7.1%** | p = 0.6267 | **p = 0.6382** | Adding bilateral asymmetry increases feature dimensionality, leading to cross-patient overfitting. |
| **Stage 4: Proposed AURA FastGRNN (with ACC Veto)** | 48.0/24h | 47.94 FA/24h | **1 / 14** | **7.1%** | **7.2%** | p = 0.6437 | **p = 0.6897** | Physical accelerometry vetoes motion bursts (also overlaps 158/1,454 [10.867%] clinical seizure windows in `.mov.edf` sessions). |
| **Stage 5: Calibrated Dual-Ch Line-Length Control** | 48.0/24h | 47.94 FA/24h | **3 / 14** | **21.4%** | **35.7%** | p = 0.0863 | **p = 0.0655** | Zero-parameter biophysical thresholding achieves higher sensitivity (4/14 vs 0/14 at 32.39 vs 22.89 FA/24h) than neural configurations while using zero MACs. |
| **Stage 6: Two-Stage Cascade (LL + Verifier)** | 48.0/24h | 47.94 FA/24h | **2 / 14** | **14.3%** | **14.3%** | p = 0.2760 | **p = 0.1884** | Stage 1 screens candidate bursts; Stage 2 verifier suppresses true ictal discharges and is refuted. |

#### Seizure Duration vs. Detection Analysis (Short <60s vs. Long $\ge$60s)
- **Short Seizures (<60s, N=4):**
  - Line-Length: **1 / 4 (25.0%)** | Two-Stage: **0 / 4 (0.0%)** | Band-Energy: **1 / 4 (25.0%)** | FastGRNN: **0 / 4 (0.0%)**
  - Seizures of 20s (`sub-002 run-01`), 42s (`sub-004 run-01`), and 52s (`sub-011 run-02`) are missed across all detectors because the causal persistence alarm filter (`raise_persist_sec = 6.0s` on a 4.0s window = 10.0s latency floor) and warmup exclusion require sustained post-warmup electrographic discharge.
- **Long Seizures ($\ge$60s, N=10):**
  - Line-Length: **2 / 10 (20.0%)** | Two-Stage: **2 / 10 (20.0%)** | Band-Energy: **3 / 10 (30.0%)** | FastGRNN: **1 / 10 (10.0%)**
  - On sustained clinical seizures ($\ge 60\text{s}$), causal persistence prevents false triggers from transient micro-arousals while detecting prolonged ictal events.

#### Per-Seizure Clinical Outcome Manifest (All 14 Seizures in SeizeIT2)
Tracking individual seizure outcomes across models at the matched 48 FA/24h operational point:

| Sz # | Patient | Recording Name | Annotated Onset | Duration | Category | Line-Length | Two-Stage | Band-Energy | FastGRNN |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `sub-001` | `sub-001_ses-01_task-szMonitoring_run-07_eeg` | 16300.0 s | 143.0 s | Long ($\ge$60s) | **HIT** | miss | **HIT** | miss |
| 2 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-01_eeg` | 4046.0 s | 20.0 s | Short (<60s) | miss | miss | miss | miss |
| 3 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-01_eeg` | 10629.0 s | 181.0 s | Long ($\ge$60s) | miss | miss | **HIT** | miss |
| 4 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-02_eeg` | 5224.0 s | 112.0 s | Long ($\ge$60s) | miss | miss | miss | miss |
| 5 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-02_eeg` | 13745.0 s | 180.0 s | Long ($\ge$60s) | **HIT** | **HIT** | miss | miss |
| 6 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 16790.0 s | 59.0 s | Short (<60s) | **HIT** | miss | **HIT** | miss |
| 7 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 22216.0 s | 118.0 s | Long ($\ge$60s) | miss | miss | **HIT** | miss |
| 8 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 27736.0 s | 100.0 s | Long ($\ge$60s) | miss | **HIT** | miss | **HIT** |
| 9 | `sub-002` | `sub-002_ses-01_task-szMonitoring_run-09_eeg` | 28456.0 s | 161.0 s | Long ($\ge$60s) | miss | miss | miss | miss |
| 10 | `sub-004` | `sub-004_ses-01_task-szMonitoring_run-01_eeg` | 1359.0 s | 42.0 s | Short (<60s) | miss | miss | miss | miss |
| 11 | `sub-004` | `sub-004_ses-01_task-szMonitoring_run-01_eeg` | 8300.0 s | 81.0 s | Long ($\ge$60s) | miss | miss | miss | miss |
| 12 | `sub-004` | `sub-004_ses-01_task-szMonitoring_run-01_eeg` | 19956.0 s | 106.0 s | Long ($\ge$60s) | miss | miss | miss | miss |
| 13 | `sub-004` | `sub-004_ses-01_task-szMonitoring_run-01_eeg` | 26559.0 s | 85.0 s | Long ($\ge$60s) | miss | miss | miss | miss |
| 14 | `sub-011` | `sub-011_ses-01_task-szMonitoring_run-02_eeg` | 33.0 s | 52.0 s | Short (<60s) | miss | miss | miss | miss |

#### 5.4.3 Biophysical Diagnostic Analysis of Missed Seizures (`optimization/diagnose_missed_seizures.py`, `optimization/missed_seizure_diagnosis.json`)
To diagnose why FROC detectors catch 3–4 of 14 seizures and miss the remainder, every clinical seizure was analyzed through causal window-by-window score trajectories against its BIDS semiological event classification (`eventType`), preictal baseline line-length, ictal peak line-length, contrast ratio, peak Z-score, and persistence states. Under this pooled diagnostic threshold replay (`ll_th_48 = 3.9578`, `p2_th_48 = 3.5240` from `patient_calibrated_results.json`), fixed-threshold Static Line-Length catches **3/14** (`Sz 1, 5, 6`) while Streaming $P^2$ catches **5/14** (`Sz 3, 4, 5, 6, 7`; union **6/14**; distinct from the fold-by-fold LOPO FROC sweep where Streaming $P^2$ at target 48 FA/24h catches `4/14` at `47.07 FA/24h`):

| Sz # | Patient | Semiologic Event Type | Duration | Preictal LL | Ictal Peak LL | Contrast Ratio | Peak Z-score | Line-Length | Streaming $P^2$ | Biophysical Root Cause / Diagnostic Finding |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `sub-001` | `sz_foc_ia_m_tonic` | 143.0s | 0.006 | 0.018 | **2.76x** | 15.4 | **HIT** | miss | HIT (Line-Length): Suprathreshold sustained burst (>=6s persistence satisfied) |
| 2 | `sub-002` | `sz_foc_a_nm` | 20.0s | 0.011 | 0.014 | **1.32x** | 1.6 | miss | miss | MISS: Persistence Filter Reset (Exceeded threshold for 4s < 6.0s required; burst was brief/fragmented) |
| 3 | `sub-002` | `sz_foc_ia_m_hyperkinetic` | 181.0s | 0.005 | 0.050 | **9.76x** | 88.9 | miss | **HIT** | HIT (Streaming $P^2$): Caught by $P^2$ dynamic tracking (`peak_p2=6.087`); missed by Static LL (Refractory lockout from preceding false alarm) |
| 4 | `sub-002` | `sz_foc_a_m_hyperkinetic` | 112.0s | 0.008 | 0.034 | **4.18x** | 35.6 | miss | **HIT** | HIT (Streaming $P^2$, diagnostic `p2_th_48=3.5240`: `detector_peak_p2=5.592`); missed by Static LL (`detector_peak_ll=3.881` below cross-patient `3.9578`) |
| 5 | `sub-002` | `sz_foc_ia_m_hyperkinetic` | 180.0s | 0.013 | 0.045 | **3.43x** | 8.4 | **HIT** | **HIT** | HIT: Suprathreshold sustained burst (>=6s persistence satisfied in both LL & $P^2$) |
| 6 | `sub-002` | `sz_foc_ia_m_hyperkinetic` | 59.0s | 0.004 | 0.026 | **6.01x** | 45.8 | **HIT** | **HIT** | HIT: Suprathreshold sustained burst (>=6s persistence satisfied in both LL & $P^2$) |
| 7 | `sub-002` | `sz_foc_ia_m_hyperkinetic` | 118.0s | 0.007 | 0.035 | **5.28x** | 8.5 | miss | **HIT** | HIT (Streaming $P^2$): Caught by $P^2$ dynamic tracking (`peak_p2=8.581`); missed by Static LL (Refractory lockout from preceding false alarm) |
| 8 | `sub-002` | `sz_foc_ia_m_hyperkinetic` | 100.0s | 0.005 | 0.040 | **8.67x** | 22.8 | miss | miss | MISS: Timing Boundary Condition |
| 9 | `sub-002` | `sz_foc_ia_m_hyperkinetic` | 161.0s | 0.008 | 0.049 | **6.00x** | 6.9 | miss | miss | MISS: Persistence Filter Reset (Exceeded threshold for 3s < 6.0s required; burst was brief/fragmented) |
| 10 | `sub-004` | `sz_foc_a_nm` | 42.0s | 0.006 | 0.010 | **1.72x** | 8.4 | miss | miss | MISS: Timing Boundary Condition |
| 11 | `sub-004` | `sz_foc_a_nm` | 81.0s | 0.005 | 0.052 | **11.11x** | 156.8 | miss | miss | MISS: Refractory Lockout by Preceding False Alarm (False alarm at t=8260s locked detector for 60s; burst was sustained for 7s) |
| 12 | `sub-004` | `sz_foc_a_nm_behavior` | 106.0s | 0.006 | 0.021 | **3.82x** | 8.3 | miss | miss | MISS: Refractory Lockout by Preceding False Alarm (False alarm at t=19902s locked detector for 60s; burst was sustained for 0s) |
| 13 | `sub-004` | `sz_foc_a_nm_behavior` | 85.0s | 0.007 | 0.018 | **2.51x** | 4.4 | miss | miss | MISS: Low Biophysical Contrast (Ictal peak=0.79 is buried under resting baseline, contrast ~1.3x) |
| 14 | `sub-011` | `sz_foc_ia` | 52.0s | 0.109 | 0.200 | **1.83x** | 1.8 | miss | miss | MISS: Electrode Settling Startup (Onset t=33s before 15m baseline stabilized / within 60s warmup) |

- **Detailed Root Causes of Failure:**
  1. **Refractory Lockout by Preceding False Alarms (Sz 3, Sz 7, Sz 11, Sz 12):**
     In prolonged high-contrast seizures (e.g., Sz 11 [81s, contrast 11.11x, peak Z=156.8] and Sz 12 [106s, contrast 3.82x, peak Z=8.3]), a daytime motion or chewing artifact 10–55 seconds prior to seizure onset tripped an alarm, locking the causal detector into its 60-second refractory window. When the true seizure began, the detector was causally blind. Similarly, for Static Line-Length on Sz 3 and Sz 7, preceding false alarms masked the onsets (whereas Streaming $P^2$ dynamic baseline tracking avoided the preceding false alarms and successfully detected both seizures).
  2. **Cross-Patient Threshold Transfer (Sz 4, Sz 12):**
     Under Leave-One-Patient-Out (LOPO) cross-validation, patient `sub-001`'s high ambulatory daytime artifact rate drives the Static Line-Length pooled decision threshold up to $\theta=3.9578$. Patient `sub-002`'s Sz 4 reaches `detector_peak_ll = 3.881` (just below `3.9578` for Static LL), whereas under the diagnostic Streaming $P^2$ replay ($\theta_{\text{P2}} = 3.5240$) `detector_peak_p2` reaches `5.592`, catching Sz 4 (`deep_dive_missed_seizures.json` notes this cross-patient transfer ceiling for Static LL).
  3. **Persistence Filter Resets (Sz 2, Sz 9):**
     The causal persistence requirement ($4.0\text{s window} + 6.0\text{s persistence} = 10.0\text{s latency floor}$) requires continuous suprathreshold scores. In Sz 2 (20s duration), the burst lasted only 4 seconds above threshold before subsiding. In Sz 9 (161s duration), the electrographic discharge was fragmented, exceeding threshold for only 3 seconds continuously.
  4. **Focal Aware Non-Motor Seizures Lack BTE Dipole Voltage Contrast (Sz 10, Sz 13 in `sub-004`):**
     Patient `sub-004` presented with focal aware non-motor seizures without hyperkinetic convulsions. Because Behind-the-Ear electrodes span a narrow inter-electrode distance (~3.5 cm), non-propagating focal discharges produce negligible voltage gradient across the ear, remaining buried in the resting noise floor (contrast ~1.3x–1.7x).
  5. **Initial Electrode Settling Startup & Warm-Up Exclusion (Sz 14 in `sub-011`):**
     Seizure onset at $t=33\text{s}$ occurred during initial electrode-skin impedance stabilization and inside the 60s warmup exclusion window (`[3.0 s, 60.0 s]` overlap; `53/53` seizure windows also exhibit AD8232 rail saturation in emulation).

##### Patient Oracle Thresholds (Patient-Specific Tuning at $\le 48$ FA/24h):
Evaluating sensitivity when the decision threshold is calibrated to each individual patient's resting baseline rather than transferred across patients under LOPO:

| Patient ID | Total Seizures | Recorded Duration | Oracle Threshold ($\le 48$ FA/24h) | Achieved FAR (/24h) | Hits / Total | Patient Sensitivity (%) | Recovery vs Pooled LOPO |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sub-001` | 1 | 13.7 h | $\theta = 10.000$ | 143.81 FA/24h | **1/1** | **100.0%** | Matched |
| `sub-002` | 8 | 17.7 h | $\theta = 6.025$ | 21.74 FA/24h | **4/8** | **50.0%** | +2 seizure(s) |
| `sub-004` | 4 | 18.4 h | $\theta = 3.379$ | 33.86 FA/24h | **1/4** | **25.0%** | +1 seizure(s) |
| `sub-011` | 1 | 5.8 h | $\theta = 4.168$ | 0.00 FA/24h | **0/1** | **0.0%** | Matched |
| **Combined Oracle** | **14** | **55.57 h** | *Patient-Specific* | — | **6 / 14** | **42.9%** | **+14.3% recovery over pooled LOPO** |

- **Empirical Implication:** Tuning thresholds per patient increases sensitivity from 4/14 (28.6%) to **6 of 14 seizures (42.9%)** (a **+14.3% recovery**), showing that the sensitivity ceiling under LOPO is heavily affected by cross-patient threshold transfer penalties in addition to biophysical contrast limits.

#### Per-Patient Disparity Breakdown (at Matched 48 FA/24h Rate, `optimization/patient_calibrated_results.json`)
- **`sub-001` (13.68 h, 1 seizure):** Line-Length detects 1/1 (87.69 FA/24h); Streaming $P^2$ detects 0/1 (80.67 FA/24h); Two-Stage detects 0/1 (96.46 FA/24h); AD8232 LL detects 1/1 (78.92 FA/24h); FastGRNN detects 0/1 (119.26 FA/24h).
- **`sub-002` (17.66 h, 8 seizures):** **Streaming $P^2$ detects 4 of 8 seizures (50.0%) at 29.89 FA/24h**; Line-Length detects 2/8 (25.0%) at 59.78 FA/24h; Band-Energy detects 3/8 (37.5%) at 20.38 FA/24h; Two-Stage detects 2/8 (25.0%) at 42.12 FA/24h; FastGRNN detects 1/8 (12.5%) at 57.06 FA/24h.
- **`sub-004` (18.43 h, 4 seizures):** Line-Length detects 0/4 (20.84 FA/24h); Streaming $P^2$ detects 0/4 (52.09 FA/24h); Two-Stage detects 0/4 (29.95 FA/24h); AD8232 LL detects 0/4 (36.46 FA/24h); Band-Energy detects 0/4 (0.00 FA/24h); Logistic Regression detects 0/4 (0.00 FA/24h); FastGRNN detects 0/4 (1.30 FA/24h).
- **`sub-011` (5.79 h, 1 seizure):** All models detect 0/1 (`Line-Length` 4.14 FA/24h, `Streaming P^2` 4.14 FA/24h, `Two-Stage` 8.28 FA/24h, `AD8232 LL` / `Band-Energy` / `LogReg` / `FastGRNN` 0.00 FA/24h). Seizure 14 starts at $t=33\text{s}$ inside the 60 s warmup exclusion interval (`[3.0 s, 60.0 s]` overlap) and initial electrode settling.

#### 5.4.4 Comprehensive Tier 0 Normalizer Factorial Benchmark & Multi-Budget LOPO (`optimization/ablation_normalizer_tier0.py`)
To isolate the algorithmic contribution of streaming quantile estimation, excursion clamping ($\pm 10\sigma$ vs. $\pm 100\sigma$ safety clamp vs. unclamped), artifact freezing, and freeze timeouts without threshold tuning on test data, a pre-registered 15-arm factorial benchmark (`configs/pre_registered_factorial_config_v3.json`, harness commit `b1fc6f7579eecab5115f57b1056e7a65c6513539`, `commit b1fc6f7`, results JSON [`optimization/tier0_factorial_ablation_results.json`](optimization/tier0_factorial_ablation_results.json); prior snapshots archived at [`optimization/archive/tier0_factorial_ablation_results_b350d74.json`](optimization/archive/tier0_factorial_ablation_results_b350d74.json) and `optimization/archive/tier0_factorial_ablation_results_35a0ffa.json`) was executed under 4-fold LOPO cross-validation across all 7 recordings (55.82 hours, 14 seizures) across three fixed clinical false-alarm budgets (5.0, 10.0, and 24.0 FA/24h). Under v3, **both** `FIFO_unclamped_no_freeze` *(Primary Comparator — Unclamped)* and `FIFO_clamped_no_freeze` *(Primary Comparator — Clamped $\pm 10\sigma$)* are pre-registered primary comparators, and **uniform `warmup_exclusion_sec = 60.0`** is enforced alongside continuous $\text{MAD}_{\text{floor}} = 1.0$, a 60 s safe startup guard, and aligned C/Python sorted pre-initialization medians:

| Configuration Name | Estimator | Clamping | Freeze Mode | Timeout | Budget 5.0 FA/24h Sens (FAR) | Budget 10.0 FA/24h Sens (FAR) | Budget 24.0 FA/24h Sens (FAR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FIFO_unclamped_no_freeze` *(Primary Comparator — Unclamped)*** | FIFO (900) | Unclamped | none | None | 7.1% (1/14, 2.58/24h) | 7.1% (1/14, 5.59/24h) | 7.1% (1/14, 7.31/24h) |
| **`FIFO_clamped_no_freeze` *(Primary Comparator — Clamped $\pm 10\sigma$)*** | FIFO (900) | Clamped ($\pm 10\sigma$) | none | None | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 3.01/24h) | 35.7% (5/14, 14.62/24h) |
| `FIFO_clamped_outlier_k5` | FIFO (900) | Clamped ($\pm 10\sigma$) | outlier | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.87/24h) | 14.3% (2/14, 13.76/24h) |
| `FIFO_clamped_contact_freeze` | FIFO (900) | Clamped ($\pm 10\sigma$) | contact | None | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 3.01/24h) | 35.7% (5/14, 15.05/24h) |
| `FIFO_clamped_both_k5_notimeout` | FIFO (900) | Clamped ($\pm 10\sigma$) | both | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.01/24h) | 14.3% (2/14, 13.76/24h) |
| `FIFO_clamped_both_k5_timeout30s` *(Exploratory best @ 24)* | FIFO (900) | Clamped ($\pm 10\sigma$) | both | 30s | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 5.59/24h) | **50.0% (7/14, 15.05/24h)** |
| `P2_clamped_no_freeze` | $P^2$ | Clamped ($\pm 10\sigma$) | none | None | 0.0% (0/14, 2.58/24h) | 21.4% (3/14, 4.30/24h) | 35.7% (5/14, 6.88/24h) |
| `P2_clamped_outlier_k3` | $P^2$ | Clamped ($\pm 10\sigma$) | outlier | None | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 5.16/24h) | 35.7% (5/14, 11.18/24h) |
| `P2_clamped_outlier_k5` | $P^2$ | Clamped ($\pm 10\sigma$) | outlier | None | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 3.44/24h) | 35.7% (5/14, 9.46/24h) |
| `P2_clamped_outlier_k8` | $P^2$ | Clamped ($\pm 10\sigma$) | outlier | None | 0.0% (0/14, 2.15/24h) | 0.0% (0/14, 3.44/24h) | 21.4% (3/14, 10.75/24h) |
| `P2_clamped_contact_freeze` | $P^2$ | Clamped ($\pm 10\sigma$) | contact | None | 0.0% (0/14, 2.15/24h) | 21.4% (3/14, 4.73/24h) | 35.7% (5/14, 5.16/24h) |
| `P2_clamped_both_k5_notimeout` | $P^2$ | Clamped ($\pm 10\sigma$) | both | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.87/24h) | 35.7% (5/14, 10.32/24h) |
| `P2_clamped_both_k5_timeout30s` *(Exploratory best @ 10)* | $P^2$ | Clamped ($\pm 10\sigma$) | both | 30s | 0.0% (0/14, 3.44/24h) | **28.6% (4/14, 6.45/24h)** | 35.7% (5/14, 9.46/24h) |
| `P2_clamp100_both_k5_timeout30s` *(Safety-Clamped $\pm 100\sigma$)* | $P^2$ | Clamped ($\pm 100\sigma$) | both | 30s | 7.1% (1/14, 3.44/24h) | 28.6% (4/14, 7.31/24h) | 42.9% (6/14, 10.32/24h) |
| **`P2_unclamped_both_k5_timeout30s` *(Pre-Registered Proposed)*** | **$P^2$** | **Unclamped** | **both** | **30s** | **7.1% (1/14, 3.44/24h)** | **28.6% (4/14, 7.31/24h)** | **42.9% (6/14, 10.32/24h)** |

*(Any best-arm-per-budget above — `FIFO_unclamped_no_freeze` at 5.0 FA/24h, `P2_clamped_both_k5_timeout30s` at 10.0 FA/24h, and `FIFO_clamped_both_k5_timeout30s` at 24.0 FA/24h [50.0% (7/14, 15.05/24h): vs. unclamped FIFO `both=1, b=6, c=0`, diff +36.51% [0.0%, 60.0%], McNemar $p=0.0312$; vs. clamped FIFO `both=4, b=3, c=1`, diff +15.08% [0.0%, 46.15%], McNemar $p=0.6250$, non-significant] — is strictly exploratory and not part of the pre-registered primary hypothesis.)*

##### Dual Paired Significance Testing vs. Primary Comparators (`FIFO_unclamped_no_freeze` & `FIFO_clamped_no_freeze`, Commit `b1fc6f7`):
Across all three fixed clinical budgets under strict training-only calibration (`configs/pre_registered_factorial_config_v3.json`), `is_significantly_superior_to_both_primary_comparators` is **`false`** across every budget:
- **Budget 5.0 FA/24h:** Proposed (`P2_unclamped_both_k5_timeout30s`) = **7.1%** (1/14, 95% CI [0.0%, 23.1%]) at **3.44 FA/24h**.
  - vs. **Unclamped FIFO** (`7.1% [1/14, (0.0%, 23.1%)]` at `2.58/24h`): `both=1, b=0, c=0`, paired diff **+0.00%** [0.00%, 0.00%], exact McNemar $p = 1.0000$, exact sign $p = 1.0000$.
  - vs. **Clamped FIFO ($\pm 10\sigma$)** (`0.0% [0/14, (0.0%, 0.0%)]` at `0.43/24h`): `both=0, b=1, c=0`, paired diff **+7.54%** [0.00%, 23.08%], exact McNemar $p = 1.0000$, exact sign $p = 1.0000$.
  - **Verdict:** **Comparable sensitivity (not statistically significant vs. either primary comparator).**
- **Budget 10.0 FA/24h:** Proposed = **28.6%** (4/14, 95% CI [0.0%, 36.0%]) at **7.31 FA/24h**.
  - vs. **Unclamped FIFO** (`7.1% [1/14, (0.0%, 23.1%)]` at `5.59/24h`): `both=1, b=3, c=0`, paired diff **+17.38%** [0.00%, 36.00%], exact McNemar $p = 0.2500$, exact sign $p = 0.2500$.
  - vs. **Clamped FIFO ($\pm 10\sigma$)** (`0.0% [0/14, (0.0%, 0.0%)]` at `3.01/24h`): `both=0, b=4, c=0`, paired diff **+24.92%** [0.00%, 36.00%], exact McNemar $p = 0.1250$, exact sign $p = 0.1250$.
  - **Verdict:** **Comparable sensitivity (not statistically significant vs. either primary comparator).**
- **Budget 24.0 FA/24h:** Proposed = **42.9%** (6/14, 95% CI [0.0%, 60.0%]) at **10.32 FA/24h**.
  - vs. **Unclamped FIFO** (`7.1% [1/14, (0.0%, 23.1%)]` at `7.31/24h`): `both=1, b=5, c=0`, paired diff **+28.97%** [0.00%, 60.00%], exact McNemar $p = 0.0625$, exact sign $p = 0.0625$.
  - vs. **Clamped FIFO ($\pm 10\sigma$)** (`35.7% [5/14, (0.0%, 60.0%)]` at `14.62/24h`): `both=5, b=1, c=0`, paired diff **+7.54%** [0.00%, 23.08%], exact McNemar $p = 1.0000$, exact sign $p = 1.0000$.
  - **Verdict:** **Comparable sensitivity (not statistically superior to either primary comparator; 95% CIs include zero).**
- **Finite-Sample Statistical Power Limits ($n=14$ Seizures, $K=4$ Patient Clusters):** With $K=4$ patients, the exact two-sided patient-cluster permutation floor is $2/2^4 = 0.1250 > 0.05$. At the seizure level ($n=14$), achieving two-sided exact McNemar $\alpha = 0.05$ requires $\ge 6/6$ discordant wins (`+42.9%`, $p=0.0312$) for $c=0$ losses, $\ge 8/9$ (`+50.0%`, $p=0.0391$) for $c=1$, and $\ge 10/12$ (`+57.1%`, $p=0.0386$) for $c=2$, while $c \ge 3$ makes $p < 0.05$ mathematically impossible.
- **Wide Safety Clamp Parity ($\pm 100\sigma$ vs. Unclamped):** `P2_clamp100_both_k5_timeout30s` achieved identical sensitivity and FAR (`7.1%` at 3.44/24h, `28.6%` at 7.31/24h, `42.9%` at 10.32/24h) as `P2_unclamped_both_k5_timeout30s`, showing that once startup singularities are eliminated, only 9 of 200,946 epochs exceed $100\sigma$.

##### Per-Patient Breakdown at Budget 24.0 FA/24h (`Commit b1fc6f7`):
- **`sub-001` (13.70 h, 1 seizure):** Unclamped FIFO = 0/1 (0.0%), 7.01 FA/24h ($\theta=325.37$); Clamped FIFO ($\pm 10\sigma$) = 0/1 (0.0%), 17.51 FA/24h ($\theta=88.38$); Proposed $P^2$ = 0/1 (0.0%), 15.76 FA/24h ($\theta=122.72$).
- **`sub-002` (17.81 h, 8 seizures):** Unclamped FIFO = 0/8 (0.0%), 0.00 FA/24h ($\theta=2587.80$); Clamped FIFO ($\pm 10\sigma$) = 5/8 (62.5%), 12.13 FA/24h ($\theta=88.38$); Proposed $P^2$ = 5/8 (62.5%), 2.70 FA/24h ($\theta=145.50$).
- **`sub-004` (18.50 h, 4 seizures):** Unclamped FIFO = 1/4 (25.0%), 12.97 FA/24h ($\theta=659.03$); Clamped FIFO ($\pm 10\sigma$) = 0/4 (0.0%), 15.57 FA/24h ($\theta=93.77$); Proposed $P^2$ = 1/4 (25.0%), 16.86 FA/24h ($\theta=133.42$).
- **`sub-011` (5.81 h, 1 seizure):** Unclamped FIFO = 0/1 (0.0%), 12.39 FA/24h ($\theta=186.32$); Clamped FIFO ($\pm 10\sigma$) = 0/1 (0.0%), 12.39 FA/24h ($\theta=88.38$); Proposed $P^2$ = 0/1 (0.0%), 0.00 FA/24h ($\theta=142.32$).
- *(Comparison to archived commits `b350d74` and `35a0ffa`: Enforcing `warmup_exclusion_sec = 60.0` alongside $\text{MAD}_{\text{floor}} = 1.0$ eliminates the spurious `t=4..9 s` startup hit on `sub-011` seizure 14 [`t=33 s`], shifting Proposed hits at 24.0 FA/24h from `7/14` in `b350d74` to `6/14` in `35a0ffa`/`b1fc6f7` while eliminating `1e5–4e8` threshold artifacts.)*

##### Z-Score Distributions, Mechanistic FIFO vs. $P^2$ Trace Audit & Root Cause of `186–2,588` Unclamped FIFO Thresholds (`Commit b1fc6f7`):
Across all **200,946** total (**200,526** post-warmup) 1-second Tier 0 epochs across 55.82 hours, aligned normalization with $\text{MAD}_{\text{floor}} = 1.0$ and the 60 s safe startup guard produces bounded, well-conditioned score distributions with **zero** windows exceeding $10^4$ in any of the 15 arms:

| Configuration ID | p50 | p95 | p99 | p99.9 | Max | `> 10` Windows | `> 100` Windows | `> 10^4` Windows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIFO_unclamped_no_freeze` | 0.29 | 7.04 | 30.13 | 115.76 | 394.02 | 6,612 | 306 | **0** |
| `FIFO_clamped_no_freeze` | 0.29 | 7.04 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `FIFO_clamped_outlier_k5` | -0.12 | 10.00 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `FIFO_clamped_contact_freeze` | 0.32 | 7.84 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `FIFO_clamped_both_k5_notimeout` | -0.10 | 10.00 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `FIFO_clamped_both_k5_timeout30s` | 0.57 | 10.00 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_no_freeze` | -0.22 | 3.65 | 8.42 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_outlier_k3` | -0.18 | 10.00 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_outlier_k5` | -0.33 | 9.91 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_outlier_k8` | -0.19 | 6.63 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_contact_freeze` | -0.22 | 3.77 | 8.85 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_both_k5_notimeout` | -0.33 | 10.00 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamped_both_k5_timeout30s` | -0.08 | 9.43 | 10.00 | 10.00 | 10.00 | 0 | 0 | **0** |
| `P2_clamp100_both_k5_timeout30s` | -0.08 | 9.43 | 18.53 | 41.87 | 100.00 | 9,137 | 0 | **0** |
| `P2_unclamped_both_k5_timeout30s` | -0.08 | 9.43 | 18.53 | 41.87 | 228.21 | 9,137 | 9 | **0** |

- **Mechanistic FIFO vs. $P^2$ Trace Audit (`trace_comparison_fifo_vs_p2`):** Comparing `FIFO_unclamped_no_freeze` directly against `P2_no_freeze` confirms both track the same causal median baseline (`sub-002 run-01`: `11,317` post-warmup windows, ch0/ch1 median Pearson $r = 0.8085 / 0.7805$; `sub-011 run-02`: `20,864` post-warmup windows, ch0/ch1 median Pearson $r = 0.8495 / 0.8499$). However, because raw ambulatory BTE EEG exhibits multi-order-of-magnitude movement and arousal bursts relative to quiescent resting MAD, an unclamped $z = (x - \text{Med}) / \text{MAD}$ emits extreme linear spikes even with an outlier-robust 900-sample FIFO median (`sub-002 run-01`: FIFO max `122.722` vs. $P^2$ no-freeze `17.055` and $P^2$ proposed `32.64`; `sub-011 run-02`: non-seizure FIFO spike `294.84` at $t = 20909\text{ s}$ vs. $P^2$ proposed `7.35`; pooled `200,526` post-warmup windows: `FIFO_unclamped_no_freeze p99.9 = 115.916, max = 394.016, >100 = 306` led by `sub-004` $t = 57822\text{ s}$ `z = 394.02` vs. $P^2$ proposed `46.59`, compared to `P2_no_freeze p99.9 = 22.697, max = 96.271, 0 >100` and `P2_unclamped_both_k5_timeout30s p99.9 = 41.938, max = 228.21, 9 >100`). Consequently, training folds raise `FIFO_unclamped_no_freeze` evidence thresholds to **`186.32–2,587.80`**, whereas $\pm 10\sigma$ clamping in `FIFO_clamped_no_freeze` eliminates this tail inflation symmetrically (`35.7% [5/14]` at `24.0 FA/24h`).
- **Root Cause of Archived `1e5–4e8` Thresholds (`b350d74`):** In the archived `b350d74` run, Python lacked a startup guard and used `mad = max(1e-4, 0.0) = 1e-4` before MAD initialization. At $t=0$ of `sub-011 run-02` ($\text{raw LL} = 53,175.8$), $(53175.8 - 0)/10^{-4}$ produced $z = 5.32 \times 10^8$ in $P^2$, while uninitialized FIFO (`med=1.0, mad=1.4826` for $t < 10$) yielded $z = 6.23 \times 10^4$ ($2.57 \times 10^5$ cumulative evidence). Because `sub-011` seizure 14 begins at $t = 33\text{ s}$, these `t=0..9 s` startup spikes fell inside its 30 s preictal tolerance window (`[3 s, 85 s]`), causing training folds containing `sub-011` to select thresholds up to `4.25e8` ($P^2$) and `2.57e5` (FIFO) under tight 5/10 FA/24h budgets. Enforcing `MAD_FLOOR = 1.0`, zeroing outputs during warm-up, and enforcing `warmup_exclusion_sec = 60.0` eliminated the singularity completely.

##### 7-Arm Semi-Synthetic Artifact & Blanking Benchmark + Real Clinical Overlap Audit (770 Events, 5 Seeds, `Commit b1fc6f7`):
Using the proposed arm's mean calibrated 24.0 FA/24h threshold ($\theta = 135.99$), 770 non-overlapping multi-window disturbances outlasting the 6-window persistence threshold were injected into real clinical recordings across 5 random seeds: **350 electrode pops** (7 windows each, $8\text{--}12\times$), **210 rail drops** (7 windows each, $100.0\%$ [$210/210$ events] verified $\text{min\_adc} \le 124$), and **210 lead-off epochs** (15 windows each, `lo_off=True`, $15\times$). The benchmark compares the **4 freeze-only normalizer arms** against **3 downstream contact/rail alarm blanking arms** driven by `ElectrodeContactStateMachine(warmup=60, settle=2)`:

| Normalizer / Blanking Arm | Downstream Blanking | Freeze Engaged (% Events: Pop / Rail / Lead-Off) | Mean Pop FAs [95% CI] | Mean Rail FAs [95% CI] | Mean Lead-Off FAs [95% CI] | Mean Total Artifact FAs [95% CI] | Background FAs [95% CI] | Pop 30s $\Delta\text{Med}$ / $\Delta\text{MAD}$ / Recov Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unfrozen` | No | 0.0% / 0.0% / 0.0% | 13.4 [10.1, 17.8] | 6.2 [2.4, 9.7] | 19.6 [14.5, 22.9] | **39.2 [36.1, 42.7]** | 6.2 [5.1, 7.0] | 10.91% / 21.61% / 779.23 s |
| `freeze_outlier_k5` | No | 88.6% / 86.7% / 88.6% | 17.8 [17.0, 18.9] | 8.0 [6.1, 9.9] | 10.6 [8.2, 12.9] | **36.4 [34.1, 38.9]** *(ns)* | 19.8 [18.1, 21.0] | 0.49% / 0.77% / 0.18 s |
| `freeze_contact` | No | 3.7% / 100.0% / 100.0% | 15.2 [11.3, 17.9] | 6.2 [2.4, 8.8] | 18.4 [13.4, 22.0] | **39.8 [36.4, 42.7]** *(ns)* | 6.6 [6.0, 7.0] | 6.13% / 13.18% / 542.30 s |
| `freeze_both` *(30s timeout)* | No | 89.1% / 100.0% / 100.0% | 17.6 [15.1, 19.9] | 6.8 [5.1, 8.9] | 11.6 [10.0, 13.9] | **36.0 [34.0, 38.8]** *(ns)* | 15.6 [12.3, 18.8] | 2.11% / 16.18% / 221.83 s |
| `unfrozen_with_contact_blanking` | **Yes** | 0.0% / 0.0% / 0.0% | 24.2 [20.0, 32.4] | **0.0 [0.0, 0.0]** | **0.0 [0.0, 0.0]** | **24.2 [20.0, 32.4]** *(sep)* | 7.4 [7.0, 8.8] | 10.91% / 21.61% / 779.23 s |
| `freeze_contact_with_blanking` | **Yes** | 3.7% / 100.0% / 100.0% | 26.6 [22.1, 32.6] | **0.0 [0.0, 0.0]** | **0.0 [0.0, 0.0]** | **26.6 [22.1, 32.6]** *(sep)* | 8.0 [7.0, 9.8] | 6.13% / 13.18% / 542.30 s |
| `freeze_both_with_blanking` | **Yes** | 89.1% / 100.0% / 100.0% | 28.8 [26.1, 32.8] | **0.0 [0.0, 0.0]** | **0.0 [0.0, 0.0]** | **28.8 [26.1, 32.8]** *(sep)* | 19.0 [14.3, 24.7] | 2.11% / 16.18% / 221.83 s |

- **Empirical Takeaway (Freeze vs. Blanking & Real Clinical Cost Audit):**
  - **Mechanism (i) Baseline Freeze Alone (`freeze_outlier_k5`, `freeze_contact`, `freeze_both`):** Freeze reliably engages during injected disturbances (up to `89.1%` pops and `100.0%` rail-drops/lead-offs) and sharply reduces post-disturbance clean-counterfactual baseline corruption and recovery latency to within 5% (`779.23 s` in `unfrozen` down to `0.18 s` in `freeze_outlier_k5` and `221.83 s` in `freeze_both` on pops), but yields **no detectable reduction** in active-burst total false alarms (`36.0` / `36.4` / `39.8` vs `39.2`, overlapping 95% CIs) without downstream alarm gating.
  - **Mechanism (ii) Downstream Contact/Rail Alarm Blanking (`ElectrodeContactStateMachine`):** Enabling downstream alarm blanking completely eliminates rail-drop (`0.0`) and lead-off (`0.0`) FAs across all three blanking arms, yielding statistically separated total artifact FA reductions versus `unfrozen` (`24.2 [20.0, 32.4]`, `26.6 [22.1, 32.6]`, and `28.8 [26.1, 32.8]` vs. `39.2 [36.1, 42.7]`), while active on only **0.569%** of post-warmup windows (`0.07%` of simulated post-warmup seizure windows).
  - **Real Clinical Seizure-Window Overlap Audit (`clinical_blanking_overlap_audit`):** Across **200,946** total (**200,526** post-warmup) real SeizeIT2 clinical epochs processed through `AD8232FrontEndModel`, contact/rail-only blanking (12-bit rail saturation $\le 124$ or $\ge 3971$ + BIDS `impd`) is active on **3,350** total / **2,930** post-warmup windows (**1.4612%**: `2,586` raw rail-saturated, `391` BIDS `impd`, concentrated in `sub-011 run-02` at `2,798/20,864 = 13.411%`). Across **1,454** total (**1,427** post-warmup) clinical seizure windows, contact/rail-only blanking overlaps **60/1,454 (4.127%)** all / **33/1,427 (2.313%)** post-warmup (`sz5`: `7/181`, 5 rail; `sz14`: `53/53` all, `26/26` post-warmup, 53 rail; `0` BIDS `impd`), versus physical ACC `veto_mask` overlapping **158/1,454 (10.867%)** (`sz2`: `21/21`, `sz3`: `132/182`, `sz14`: `5/53`), for a combined post-warmup overlap of **186/1,427 (13.034%)**.

##### Struct-Derived Firmware SRAM, ARM Linker Verification & Analytical Cycle Estimates:
Evaluating static SRAM footprint (struct-derived from C declarations in [`firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`](firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h) and verified via `arm-none-eabi-gcc 9-2019-q4-major` [`9.2.1`] Cortex-M4F hard-float build artifacts archived in [`docs/verification/`](docs/verification/normalizer_size_output.txt)) and analytical cycle models:
- **Struct-Derived SRAM Footprint (`sizeof` / `.map` / `nm`):**
  - Single `P2Estimator` (`g_p2_estimator`): **92 bytes** (`0x5c`).
  - Four $P^2$ quantile estimators (Median and MAD across 2 channels): **368 bytes** (**19.57×** reduction vs. 7,200 B).
  - Full `StreamingNormalizer` state (`g_normalizer_state`, including warm-up, clamping, outlier gate, and timeout counters): **396 bytes** (`0x18c` in `.map` / `nm`; **< 512 bytes**, delivering an **18.18×** volatile memory reduction vs. 7,200 bytes for a dual-channel 900-sample FIFO circular buffer), alongside `g_evidence_accumulator` (**36 bytes**, `0x24`) and `g_leaky_bucket_governor_q16` (**32 bytes**, `0x20`).
  - Cortex-M4F ELF `arm-none-eabi-size size_test.elf` output (`-O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard --specs=nosys.specs`): **`text = 5212, data = 1088, bss = 624, dec = 6924` (`0x1b0c`)**, with symbol table, build command, and map excerpts stored verbatim in [`docs/verification/`](docs/verification/normalizer_size_map_excerpt.txt).
- **Analytical Cycle Estimates (Instruction-Set Model, Not Bench-Measured):** Dual-channel $P^2$ update is analytically estimated at **168 cycles/step** on Cortex-M4F vs. **1,820 cycles/step** for FIFO circular-buffer median sorting (physical bench cycle measurements require a connected target MCU board).

---

#### 5.4.4.1 Decision-Gated Feature Validation & Negative Results (`optimization/improve_detector_tier1_tier2.py`)

Following strict pre-committed decision rules (keep a candidate feature *only* if $\Delta \text{Sens} > 0$ with 95% bootstrap confidence interval strictly excluding zero; otherwise drop), candidate edge-feasible features were benchmarked under identical 4-fold LOPO at the target $\le 24\text{ FA/24h}$ budget with **`warmup_exclusion_sec = 60.0`** (`optimization/task3_detector_improvements.json`; archived `01e546d` snapshot in `optimization/archive/task3_detector_improvements_01e546d.json`):

| Feature Candidate | Target FAR | Achieved FAR | Hits / 14 | Sensitivity (%) | $\Delta \text{Sens}$ vs Baseline | 95% Bootstrap CI | Pre-Committed Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Line-Length alone)** | 24.0 | 10.32 | **4 / 14** | **28.6%** | Baseline | — | **KEPT (Primary Detector)** |
| High/Low Band-Energy Ratio | 24.0 | 9.03 | 5 / 14 | 35.7% | +4.05% | [-23.08%, +24.00%] | **DROPPED** |
| Inter-Channel Line-Length Ratio | 24.0 | 12.47 | 5 / 14 | 35.7% | +5.79% | [0.00%, +12.00%] | **DROPPED** |
| Line-Length Rhythmicity | 24.0 | 10.32 | 4 / 14 | 28.6% | +0.00% | [0.00%, 0.00%] | **DROPPED** |

**Empirical Decision Outcome:** Under `warmup_exclusion_sec = 60.0`, no candidate multi-feature extension met the pre-committed CI rule (`High/Low` +4.05% CI [-23.08%, +24.00%]; `Inter-Channel` +5.79% CI [0.00%, +12.00%]; `Rhythmicity` +0.00% CI [0.00%, 0.00%] — every 95% CI covers zero). All three candidate extensions were therefore dropped, and dual-channel Line-Length remains the sole primary detector.

##### Rule-Based Second-Stage Verifier Evaluation (Re-Scoped on Accelerometry Cohort):
A second-stage rule-based verifier (evaluating high-frequency EMG-to-EEG band-ratio and rhythmicity) was re-scoped strictly on recordings with synchronized physical accelerometry (`sub-002 run-01` and `sub-011 run-02`). Recordings lacking synchronized accelerometry (**27** candidate triggers under `warmup=60s` / aligned baseline) were quarantined and excluded without imputation:
- **Evaluated Trigger Cohort:** **1** eligible candidate trigger (**0** true seizure triggers, **1** false alarm trigger) from accelerometer-equipped sessions (`sub-011` and `sub-002 run-01`).
- **Polarity A (EMG Veto Hypothesis: `Score = Rhythmicity / (EMG_ratio + 0.1)`):** Verifier ROC AUC = **0.500** (patient-clustered 95% bootstrap CI `[0.500, 0.500]`; `fixed_retention_points = {}` with zero positive seizure triggers in cohort).
- **Polarity B (Ictal Confirmation Hypothesis: `Score = (EMG_ratio + 0.1) * Rhythmicity`):** Verifier ROC AUC = **0.500** (patient-clustered 95% bootstrap CI `[0.500, 0.500]`; `fixed_retention_points = {}`).
- **Conclusion:** With only `n=1` eligible candidate trigger (`0` true seizures, `1` FA; `27` quarantined) in the accelerometer-equipped cohort under `warmup_exclusion_sec = 60.0`, both polarities yield ROC AUC **0.500** (`[0.500, 0.500]`); no second-stage EMG/rhythmicity rule demonstrates cross-patient generalization.

##### Self-Calibrating Per-State Threshold Tracking vs. Fixed Quantile Calibration:
Comparing self-calibrating threshold adaptation against fixed quantile calibration under 4-fold LOPO (`optimization/task3_detector_improvements.json`, 55.8 hours):
- **Fixed Quantile Threshold:** Mean FAR = **8.18 $\pm$ 6.92 / 24h** across patients (`sub-001` `15.76`, `sub-002` `2.70`, `sub-004` `14.27`, `sub-011` `0.00`). Maximum patient budget exceedance = **0.00 FA/24h** (0 of 4 patients exceeded the 24 FA/24h budget).
- **Self-Calibrating Threshold:** Mean FAR = **20.60 $\pm$ 9.59 / 24h** (`sub-001` `28.02`, `sub-002` `25.61`, `sub-004` `24.65`, `sub-011` `4.13`; 3 of 4 patients exceeded 24 FA/24h). Maximum patient budget exceedance = **+4.02 FA/24h** (`sub-001` at 28.02 FA/24h).
- **Conclusion (Within 4-Patient Cohort):** Online self-calibrating thresholds exhibited higher cross-patient variance (20.60 $\pm$ 9.59 vs. 8.18 $\pm$ 6.92 FA/24h) and exceeded the 24 FA/24h budget on 3 of 4 patients (max exceedance `+4.02 FA/24h` on `sub-001`), whereas fixed quantile thresholding combined with the downstream leaky-bucket governor maintained zero budget exceedances across all 4 ambulatory patients. These observations reflect this specific 4-patient ambulatory cohort (55.8 h) and require larger prospective validation.

#### 5.4.5 Hardware-Enforced Leaky-Bucket Alarm Governor vs. Online CFAR Failure (`optimization/test_leaky_bucket_governor.py`)

##### Online CFAR Failure & Circadian Sleep-Wake Threshold Decay:
To evaluate whether online adaptive thresholding could dynamically maintain a targeted false alarm budget without patient-specific tuning, three online CFAR algorithms were benchmarked under 4-fold LOPO (`optimization/cfar_online_threshold_results.json`):

| Online CFAR Controller | Target Budget (/24h) | Pooled Achieved FAR (/24h) | Patient FAR Range (/24h) | Hits / 14 | Sensitivity (%) | Budget Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stochastic Robbins-Monro | 10.0 FA/24h | **315.44 FA/24h** | [8.44, 666.44] | **9/14** | **64.3%** | **EXCEEDED (+3054%)** |
| Stochastic Robbins-Monro | 24.0 FA/24h | **465.59 FA/24h** | [8.44, 894.43] | **10/14** | **71.4%** | **EXCEEDED (+1839%)** |
| Stochastic Robbins-Monro | 48.0 FA/24h | **560.79 FA/24h** | [8.44, 975.10] | **12/14** | **85.7%** | **EXCEEDED (+1068%)** |
| P^2 Dynamic Quantile CFAR | 10.0 FA/24h | **227.60 FA/24h** | [16.93, 713.79] | **5/14** | **35.7%** | **EXCEEDED (+2176%)** |
| P^2 Dynamic Quantile CFAR | 24.0 FA/24h | **247.08 FA/24h** | [20.84, 733.08] | **6/14** | **42.9%** | **EXCEEDED (+929%)** |
| P^2 Dynamic Quantile CFAR | 48.0 FA/24h | **274.34 FA/24h** | [36.46, 762.89] | **7/14** | **50.0%** | **EXCEEDED (+471%)** |
| **Circadian-Bounded CFAR (Floor-Clamped)** | 10.0 FA/24h | **273.47 FA/24h** | [0.00, 785.69] | **7/14** | **50.0%** | **EXCEEDED (+2634%)** |
| **Circadian-Bounded CFAR (Floor-Clamped)** | 24.0 FA/24h | **325.83 FA/24h** | [0.00, 861.11] | **9/14** | **64.3%** | **EXCEEDED (+1257%)** |
| **Circadian-Bounded CFAR (Floor-Clamped)** | 48.0 FA/24h | **385.98 FA/24h** | [0.00, 943.53] | **10/14** | **71.4%** | **EXCEEDED (+704%)** |

- **Why Naive Online Adaptation Fails in Ambulatory Monitoring:** In continuous ambulatory monitoring, patients spend 6–9 hours in quiet sleep characterized by suppressed EEG amplitude and negligible movement. During these extended quiescent intervals, an unconstrained online CFAR controller continuously decays the threshold downward to satisfy the target alarm budget in the absence of alarms.
- By early morning awakening, the operating threshold has decayed into the baseline noise floor. Routine morning physiological events (head turns, mastication, postural shifts) immediately trigger prolonged suprathreshold cascades, causing massive false-alarm budget violations (**+471% to +3054%** exceedance across the benchmarked CFAR controllers).

##### Hardware-Enforced Leaky-Bucket Alarm Governor:
To guarantee that false alarms cannot exceed allowable clinical budgets under any behavioral state, an alarm governor was implemented post-persistence. Instead of unsteadily adapting the feature threshold, the governor mathematically caps emitted alarms via a leaky token bucket:
- **Refill Rate:** $R = \frac{B}{86400}\text{ tokens/s}$ (where $B$ is the 24h false alarm budget).
- **Burst Capacity:** $C$ (maximum burst alarms tolerated before throttling).
- **Mathematical Bound by Construction:** Over any observation window $T$, the number of emitted alarms is strictly bounded:
  $$N_{\text{emitted}}(T) \le C + R \cdot T = C + \frac{B}{86400} \cdot T$$
  Dividing by $T$ as $T \to \infty$, the asymptotic alarm rate is guaranteed $\le B$.

Evaluating the Leaky-Bucket Governor under 4-fold LOPO across all 14 clinical seizures (55.57 hours) with **`warmup_exclusion_sec = 60.0`** (`optimization/leaky_bucket_governor_results.json`; prior `b481dcd` snapshot archived at `optimization/archive/leaky_bucket_governor_results_b481dcd.json`):

| Target FAR Budget (/24h) | Burst Capacity $C$ | Emitted Alarms | False Alarms | Achieved FAR (/24h) | Hits / 14 | Sensitivity (%) | Budget Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10.0 FA/24h** | $C = 1.0$ | 14 | 12 | **5.18 FA/24h** | **2/14** | **14.3%** | **HELD** |
| **10.0 FA/24h** | $C = 2.0$ | 19 | 17 | **7.34 FA/24h** | **2/14** | **14.3%** | **HELD** |
| **10.0 FA/24h** | $C = 3.0$ | 24 | 20 | **8.64 FA/24h** | **4/14** | **28.6%** | **HELD** |
| **24.0 FA/24h** | $C = 1.0$ | 29 | 27 | **11.66 FA/24h** | **2/14** | **14.3%** | **HELD** |
| **24.0 FA/24h** | $C = 2.0$ | 40 | 37 | **15.98 FA/24h** | **3/14** | **21.4%** | **HELD** |
| **24.0 FA/24h** | $C = 3.0$ | 47 | 42 | **18.14 FA/24h** | **4/14** | **28.6%** | **HELD** |
| **48.0 FA/24h** | $C = 1.0$ | 59 | 57 | **24.62 FA/24h** | **2/14** | **14.3%** | **HELD** |
| **48.0 FA/24h** | $C = 2.0$ | 85 | 80 | **34.55 FA/24h** | **4/14** | **28.6%** | **HELD** |
| **48.0 FA/24h** | $C = 3.0$ | 96 | 91 | **39.30 FA/24h** | **4/14** | **28.6%** | **HELD** |

- **Empirical Verification:** Across all target budgets (10, 24, 48 FA/24h) and capacities ($C=1, 2, 3$), **100% of target budgets were strictly held by construction**. At $C=3.0$, the governor held **8.64 FA/24h** (Target 10), **18.14 FA/24h** (Target 24), and **39.30 FA/24h** (Target 48), while retaining 4 of 14 seizures (28.6%).
- **Firmware Implementation:** Implemented in [`firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`](firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h) as `LeakyBucketGovernorQ16`, running in hardware timer registers with zero heap allocation and zero floating-point division.

#### 5.4.6 Multi-Modal Cardiac Autonomic Analysis & Biophysical Ear Feasibility (`optimization/test_cardiac_analysis_rigorous.py`)
*(Status: `EXPLORATORY_OFF_HEAD_CARDIAC_STUDY`)*

In clinical epilepsy monitoring, focal seizures originating in temporal or fronto-limbic networks frequently evoke profound autonomic cardiac deregulation—specifically **ictal tachycardia**—independent of whether high-frequency electrographic discharges propagate to behind-the-ear scalp electrodes.

To evaluate whether cardiac biopotentials captured through an AD8232 front end rescue detection of focal non-motor seizures, continuous raw ECG from SeizeIT2 (`sub-002 run-01_ecg.edf`, 11,380.0s = 3.16 h, $f_s=256\text{ Hz}$) was emulated through `AD8232FrontEndModel` and analyzed with an embedded Pan-Tompkins QRS peak detector using a **5-beat moving median smoothed heart rate** (eliminating ectopic beat artifacts):

| Seizure Event | Clinical Semiology | Duration | Preictal Resting HR | Ictal Peak HR | Ictal $\Delta\text{HR}$ Surge | Tachycardia Triggered | EEG Alone Status | Multi-Modal Fusion Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sz 1 (sz_foc_a_nm)` | `sz_foc_a_nm` | 20.0s | 75.7 BPM | **95.4 BPM** | **+19.7 BPM** | **YES** ($\Delta\text{HR} \ge 12$ BPM) | MISS | **HIT** |
| `Sz 2 (sz_foc_ia_m_hyperkinetic)` | `sz_foc_ia_m_hyperkinetic` | 181.0s | 68.9 BPM | **155.2 BPM** | **+86.3 BPM** | **YES** ($\Delta\text{HR} \ge 12$ BPM) | HIT | **HIT** |

- **Key Autonomic Findings:**
  1. **Autonomic Cardiac Tachycardia Surges:**
     - `sub-002 Sz 1` (a 20.0s focal aware non-motor seizure, missed by standalone EEG) produced a cardiac surge from 75.7 BPM resting to **95.4 BPM ictal peak (+19.7 BPM surge)**.
     - `sub-002 Sz 2` (181.0s hyperkinetic seizure) elicited a massive surge from 68.9 BPM resting to **155.2 BPM ictal peak (+86.3 BPM surge)**.
  2. **Whole-Recording Continuous False Alarm Evaluation:**
     - Evaluating standalone $\Delta\text{HR} \ge +12\text{ BPM}$ across the continuous 3.16-hour recording triggered **14 false alarms during non-seizure periods (106.3 FA/24h)** due to daytime physical movement and postural changes.
     - **Takeaway:** Tachycardia cannot serve as an independent standalone trigger; it must be conditioned on electrographic candidate screening.
  3. **Biophysical Form-Factor Reality on Behind-the-Ear (BTE) Scalp Channels:**
     - Synchronous R-peak locked biopotential amplitude on BTE scalp channels (`BTEleft SD` is **$1.51\ \mu\text{V}_{\text{p-p}}$**; `CROSStop SD` is **$3.14\ \mu\text{V}_{\text{p-p}}$**) is completely buried beneath the AD8232's **$14.65\ \mu\text{V}_{\text{p-p}}$** input-referred noise floor.
     - **Clinical Reality:** Cardiac biopotential surveillance cannot be performed behind the ear; an **external off-head biopotential lead (e.g. chest patch or sternal reference) is strictly required**.

---

### 5.5 Hardware Front-End Architecture: Analog Devices AD8232 & Nordic SAADC

The production wearable hardware integrates the **Analog Devices AD8232** single-lead biopotential analog front end coupled directly to the **Nordic nRF52840** Successive Approximation ADC (SAADC):

1. **Analog Chain Characteristics & Software Model Emulation Tests (`optimization/sweep_ad8232_parameters.py`):**
   *(Note: Evaluated via software model emulation of the AD8232 analog transfer function; not physical oscilloscope bench measurements.)*
   - **Passband:** 0.5 Hz – 40.0 Hz achieved via a 2-pole instrumentation high-pass filter (rejecting $\pm 300\text{ mV}$ electrode DC half-cell offset) and a 2-pole Sallen-Key low-pass filter (attenuating high-frequency biopotential noise, line harmonics, and EMG).
   - **Instrumentation Gain:** Fixed nominal gain $G = 1100\text{ V/V}$ ($A_1 \times A_2 = 100 \times 11$).
   - **Software Emulation Test A (Shorted Inputs, 0 $\mu\text{V}$):** Simulated passband noise is **$1.83\ \mu\text{V}_{\text{RMS}}$ ($14.65\ \mu\text{V}_{\text{p-p}}$)**, closely matching the AD8232 datasheet $14\ \mu\text{V}_{\text{p-p}}$ typical specification (0.5–40 Hz). Simulated mid-supply DC bias is **2047.5 counts** (ideal mid = 2048.0 counts) with 0 rail saturations.
   - **Software Emulation Test B (10 Hz 50 $\mu\text{V}_{\text{p-p}}$ Sine Calibration):** Simulated gain accuracy is **100.1%** (50.1 $\mu\text{V}_{\text{p-p}}$ recovered). Simulated frequency response confirms **$-16.0\text{ dB}$ rejection at 0.2 Hz** (DC blocking), **$-0.01\text{ dB}$ at 10.0 Hz** (passband flat), **$-6.0\text{ dB}$ at 50.0 Hz** (mains interference India/EU), and **$-9.7\text{ dB}$ at 60.0 Hz** (mains interference US).
   - **Software Emulation Test C (Electrode DC Half-Cell Offset Tolerance, $\pm 300\text{ mV}$ In):** A $+300.0\text{ mV}$ DC half-cell step (simulating Ag/AgCl electrochemical polarization) was injected. The 2-pole analog HPF settled back to ideal midscale (**2048.0 counts**) within 5 seconds with **zero post-settle rail saturations**, proving that large DC electrode polarization does not saturate the high-gain stage.
   - **Software Emulation Test D (50 Hz Mains Hum Injection & Digital Biquad Notch Rejection):** A 25 $\mu\text{V}$ 50 Hz powerline hum was injected. The 2-pole analog LPF attenuated the hum by −6.0 dB (24.95 $\mu\text{V}_{\text{p-p}}$). The firmware's 2nd-order Direct Form I digital biquad notch filter ($Q=10$) provided an additional **−57.2 dB attenuation**, achieving a **combined total system mains hum rejection of −63.2 dB** (0.03 $\mu\text{V}_{\text{p-p}}$ residual).
   - **ADC Digitization:** 12-bit SAADC (4,096 levels) with 1.65V mid-supply reference ($V_{\text{DD}} = 3.3\text{V}$). Step size $= 805.7\ \mu\text{V}$, yielding an **input-referred resolution of $0.732\ \mu\text{V}$ per count**.

2. **Genuine AD8232 Emulation vs. Clean Baseline LOPO Comparison:**
   When full clinical SeizeIT2 EDF biopotentials are processed through `AD8232FrontEndModel` (causal 0.5–40 Hz filtering, $G=1100$, $2.8\ \mu\text{V}_{\text{RMS}}$ noise floor, 12-bit SAADC quantization, rail clipping), detection sensitivity is fully retained while incurring a +31.7% false-alarm penalty:

| Clinical Budget Target | Clean Baseline Line-Length (FAR / Hits / Sens) | Genuine AD8232 Emulated Line-Length (FAR / Hits / Sens) | Hardware Degradation Impact |
| :---: | :---: | :---: | :--- |
| **10.0 FA / 24h** | 38.44 FA/24h &bull; **4/14 (28.6%)** | 50.63 FA/24h &bull; **4/14 (28.6%)** | **0% sensitivity loss** (FAR shift: +12.19/24h, +31.7% penalty) |
| **24.0 FA / 24h** | 38.44 FA/24h &bull; **4/14 (28.6%)** | 50.63 FA/24h &bull; **4/14 (28.6%)** | **0% sensitivity loss** (FAR shift: +12.19/24h, +31.7% penalty) |
| **48.0 FA / 24h** | 38.44 FA/24h &bull; **4/14 (28.6%)** | 50.63 FA/24h &bull; **4/14 (28.6%)** | **0% sensitivity loss** (FAR shift: +12.19/24h, +31.7% penalty) |
| **72.0 FA / 24h** | 38.44 FA/24h &bull; **4/14 (28.6%)** | 50.63 FA/24h &bull; **4/14 (28.6%)** | **0% sensitivity loss** (FAR shift: +12.19/24h, +31.7% penalty) |

3. **Hardware Parameter Sensitivity Sweep Grid (Noise, Gain Error, ADC Resolution):**
   Evaluating detection sensitivity and achieved false-alarm rates across physical tolerance bounds under 4-fold LOPO:

| Parameter Varied | Setting / Condition | Achieved FAR @ 48 Target | Hits / 14 | Sensitivity (%) | Systematic Impact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Input Noise ($\mu\text{V}_{\text{RMS}}$) | `2.2_uv (ideal_ad8233)` | 46.80 FA/24h | 4/14 | 28.6% | False-alarm shift: +8.36/24h |
| Input Noise ($\mu\text{V}_{\text{RMS}}$) | `2.8_uv (typical_ad8232)` | 50.63 FA/24h | 4/14 | 28.6% | False-alarm shift: +12.19/24h |
| Input Noise ($\mu\text{V}_{\text{RMS}}$) | `3.7_uv (degraded_contact)` | 58.15 FA/24h | 4/14 | 28.6% | False-alarm shift: +19.71/24h |
| Analog Gain Error | `-5.0% (1045 V/V)` | 50.63 FA/24h | 4/14 | 28.6% | Zero sensitivity shift (line-length ratio cancels scale) |
| Analog Gain Error | `0.0% (1100 V/V)` | 50.63 FA/24h | 4/14 | 28.6% | Nominal reference |
| Analog Gain Error | `+5.0% (1155 V/V)` | 50.63 FA/24h | 4/14 | 28.6% | Zero sensitivity shift (line-length ratio cancels scale) |
| ADC Resolution | `10_bit` ($Q_n = 0.23\ \mu\text{V}$) | 51.84 FA/24h | 4/14 | 28.6% | Ample SNR; thermal noise dominates quantization |
| ADC Resolution | `12_bit` ($Q_n = 0.058\ \mu\text{V}$) | 50.63 FA/24h | 4/14 | 28.6% | Ample SNR; thermal noise dominates quantization |
| ADC Resolution | `14_bit` ($Q_n = 0.015\ \mu\text{V}$) | 50.41 FA/24h | 4/14 | 28.6% | Ample SNR; thermal noise dominates quantization |

   - **Key Hardware Findings:**
     - *Gain Error Invariance:* Analog gain deviations ($\\pm 5\%$) produce identical detection performance because the line-length feature ratio ($\frac{G \cdot \Delta x}{G \cdot \text{MAD}}$) mathematically cancels constant front-end gain scaling.
     - *Noise Penalty:* Increasing input-referred noise from 2.2 $\mu\text{V}_{\text{RMS}}$ to 3.7 $\mu\text{V}_{\text{RMS}}$ increases the achieved false-alarm rate by +11.35 FA/24h while maintaining 4/14 hits.
     - *ADC Quantization:* Quantization noise ($0.058\ \mu\text{V}$ at 12-bit, $0.23\ \mu\text{V}$ at 10-bit) is negligible compared to the $1.83\ \mu\text{V}_{\text{RMS}}$ analog thermal noise floor.

4. **Firmware Hardening: Dynamic Midscale Tracking & Digital Biquad Notch Filter:**
   - **Dynamic Boot & Diurnal Midscale Calibration:** In `firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`, the hardcoded assumption of 2,048 ADC counts was replaced with boot-time DC offset calibration (`ring_buffer_calibrate_midscale`) over 1,024 initial samples, followed by continuous slow diurnal DC drift tracking (`ring_buffer_update_midscale_slow`, $\alpha = 0.001$) during active monitoring.
   - **Direct Form I Digital Biquad Notch Filter:** Implemented as a 2nd-order IIR biquad notch filter (`BiquadNotchFilter`, $Q=10$) in the firmware signal chain. It achieves **>20 dB digital attenuation at 50/60 Hz** with **<0.5 dB passband ripple at 10 Hz**, preventing line hum from corrupting line-length features.

5. **Zero-CPU Acquisition via EasyDMA & PPI:**
   - SAADC conversions are triggered directly by hardware `TIMER` events through Nordic's Programmable Peripheral Interconnect (`PPI`) at 256 Hz (or 128 Hz decimated).
   - Samples stream directly into RAM via EasyDMA ping-pong buffers, allowing the ARM Cortex-M4F to remain in **System ON Sleep (1.5 $\mu\text{A}$) with zero CPU cycle consumption during biopotential sample collection**.

6. **Electrode Lead-Off (`LO+`/`LO-`) & Hardware Fast-Restore (`FR`) State Machine:**
   - Active monitoring of `LO+` and `LO-` GPIO pins detects physical contact detachment.
   - Sensed rail saturation ($V_{\text{ADC}} < 0.1\text{V}$ or $V_{\text{ADC}} > 3.2\text{V}$, counts $< 124$ or $> 3971$) immediately asserts the **Fast-Restore (`FR`) pin for 15 ms**, turning on an internal high-transconductance switch to rapidly discharge external coupling capacitors and recover the baseline within milliseconds.
   - **Evaluation & Board Implementation Realities:** The contact state machine was validated via synthetic rail drop injection in software because OpenNeuro ds005873 contains analog biopotentials without synchronous digital `LO+`/`LO-` logic traces. Furthermore, **standard commercial 6-pin AD8232 breakout boards do not route the `FR` pin**; exploiting hardware fast restore requires a custom 20-pin LFCSP PCB implementation.

7. **Updated System Power Accounting:**
   - Dual AD8232 modules (Left & Right BTE): $2 \times 170\ \mu\text{A} = 340\ \mu\text{A}$ ($1,122.0\ \mu\text{W}$ at 3.3V).
   - SAADC EasyDMA background sampling: $18.0\ \mu\text{W}$.
   - Total continuous AFE draw: **$1,140.0\ \mu\text{W}$** (compared to $670.0\ \mu\text{W}$ for ADS1292R).
   - Total device power (MCU + AFE + BLE): **$1,157.8\ \mu\text{W}$**, delivering **17.8 days** of continuous monitoring on a 150 mAh LiPo regulated via 3.3V LDO.
   - Off-body shutdown mode via `SDN` pin: drops AFE draw to $< 6.6\ \mu\text{W}$, extending battery life to **875.6 days**.

---

### 5.6 Literature Baseline Comparison: Logesparan et al. (2012)

#### 1. Established Signal-Processing Foundations
AURA integrates established biopotential signal-processing primitives rather than claiming algorithmic novelty over foundational literature:

| System Component | Literature Precedence | Scientific Assessment |
|---|---|---|
| **Logesparan et al. (IEEE TBME 2012 / ISCAS 2011)** | *Logesparan, Rodriguez-Villegas et al.*: 1.8 mW wireless seizure detector computing epoch line-length, decaying-median background normalization, thresholding, channel voting, and MCU-gated radio transmission on MSP430. | Directly establishes the dual-channel line-length, streaming median normalization, thresholding, channel voting, and radio-gating paradigm evaluated as our baseline comparator. |
| **Esteller et al. (IEEE TBME 2001)** | Esteller et al., *"Line, energy and fractal dimension: a comparison..."*; Gardner et al. (2006). | Classical time-domain line-length EEG feature. |
| **CUSUM Seizure Detection** | Published cumulative-sum seizure detectors (e.g., 33 intracranial recordings, clinical EEG). | Standard sequential evidence integration with decoupled refractory debouncing. |
| **$P^2$ Streaming Quantile Estimator** | Jain & Chlamtac (*Communications of the ACM*, 1985). | Classical fixed-memory non-parametric quantile tracking algorithm (`396 B` full C `StreamingNormalizer` state struct; `368 B` across four estimator instances). |
| **Leaky-Bucket Rate Limiter** | Network traffic shaping (Turner, 1986; ATM telecommunication standards). | Deterministic integer rate limiter (`LeakyBucketGovernorQ16`) guaranteeing alert emission bounds by construction (though refractory/bucket throttling contributes to ~4 of 10 missed seizures). |

#### 2. Head-to-Head Benchmark Against Logesparan et al.
To evaluate AURA's line-length pipeline directly against Logesparan et al., a faithful implementation of Logesparan's detector (epoch line-length, 15-minute decaying-median normalizer, channel voting, and persistence gating) was benchmarked under the **identical, leak-free Leave-One-Patient-Out (LOPO) cross-validation protocol** with `warmup_exclusion_sec = 60.0` across all 14 clinical seizures in SeizeIT2 (`optimization/test_logesparan_baseline.py`, `optimization/compare_logesparan_aura.py`, `optimization/prior_art_comparison_report.json` at `commit b1fc6f7`; archived `b6283de` snapshot in `optimization/archive/prior_art_comparison_report_b6283de.json`):

| Architecture / Model | LOPO Event Sensitivity | Seizures Caught / 14 | 95% Patient Bootstrap CI | Achieved FAR (/24h) |
| :--- | :---: | :---: | :---: | :---: |
| **Logesparan et al. (OR-Voting, 1-of-2)** | **28.6%** | **4 / 14** | **[0.0%, 36.0%]** | **11.18 / 24h** |
| **Logesparan et al. (AND-Voting, 2-of-2)** | **28.6%** | **4 / 14** | [0.0%, 36.0%] | 33.10 / 24h |
| **AURA E0 Persistence *(prior comparison snapshot)*** | **42.9%** | **6 / 14** | [0.0%, 72.0%] | 47.72 / 24h |
| **AURA E0 CUSUM *(prior comparison snapshot)*** | **42.9%** | **6 / 14** | **[20.0%, 63.6%]** | **19.35 / 24h** |
| **AURA E0 Persistence *(`e0_e1_benchmark_report.json`, post-warmup re-run)*** | **57.1%** | **8 / 14** | [20.0%, 77.8%] | 64.06 / 24h |
| **AURA E0 CUSUM *(`e0_e1_benchmark_report.json`, post-warmup re-run)*** | **57.1%** | **8 / 14** | **[20.0%, 77.8%]** | **20.21 / 24h** |

- **Paired Statistical Analysis (`optimization/prior_art_comparison_report.json`):** In the paired comparison snapshot (computed against the pre-rerun `E0 CUSUM` `6/14` @ `19.35/24h` output prior to re-running `run_e0_e1_benchmark.py` with `warmup_exclusion_sec = 60.0`), AURA E0 CUSUM recorded a paired sensitivity difference of **+17.2%** (`+17.24%`) over Logesparan OR-voting, with a 95% patient-clustered bootstrap confidence interval spanning **[+0.0%, +50.0%]**, paired one-tailed bootstrap $p = 0.059$, and **exact two-sided McNemar and Sign test $p = 0.6250$** (`b = 3` AURA-only vs. `c = 1` Logesparan-only).
- **Post-Warmup `E0` Re-Run & Overlapping Confidence Intervals:** Enforcing `warmup_exclusion_sec = 60.0` in `optimization/run_e0_e1_benchmark.py` (`optimization/e0_e1_benchmark_report.json`, Section 5.8) shifted `E0 CUSUM` to **8 / 14 (57.1%, 95% CI [20.0%, 77.8%]) @ 20.21 FA/24h** while Logesparan OR remained unchanged at **4 / 14 (28.6%, 95% CI [0.0%, 36.0%]) @ 11.18 FA/24h**. Under both snapshots, patient-clustered bootstrap intervals overlap (`[0.0%, 36.0%]` vs. `[20.0%, 63.6%]` / `[20.0%, 77.8%]`), so under conservative statistical standards on $n=14$ seizures across $K=4$ patients, AURA does **not** demonstrate statistically significant separation over Logesparan et al.

#### 3. Experimental & Physical Hardware Scope
- **Simulation vs. Physical Bench Measurements:** Reported cycle counts, SRAM linker estimates, AD8232 analog filter responses, and power budgets are derived from analytical instruction-set models, compiled ELF/`.map` outputs (`docs/verification/`), and software emulation—not physical oscilloscope or Nordic Power Profiler Kit II hardware bench measurements. Contact-loss handling was evaluated via software-injected synthetic rail drops.
- **Behind-the-Ear Cardiac Biopotential Limit:** Because behind-the-ear scalp channels yield `< 3 µV` QRS amplitudes below the AD8232 `14.65 µV p-p` noise floor, cardiac R-peak surveillance strictly requires an external off-head chest or sternal biopotential lead.
- **Legacy Neural Model Status:** Under `warmup_exclusion_sec = 60.0`, FastGRNN detects `0/14` seizures at $\le 24$ FA/24h in both `optimization/chance_and_baselines_results.json` and `optimization/patient_calibrated_results.json` (`1/14` only at `47.94 FA/24h`), whereas calibrated Line-Length / Streaming $P^2$ detects `4/14` at `23.32–32.39 FA/24h`.

---

### 5.7 Model Architecture Overhaul: Temporal Recurrence, Evidence Accumulation & Biophysical Evolution Features

#### 1. Root Cause Diagnosis of Legacy Model Deficiencies

A rigorous scientific audit of the legacy model pipeline revealed seven fundamental failure modes:
1. **Recurrence Over the Wrong Axis:** The legacy FastGRNN stepped across the 5 wavelet decomposition bands within a single 4.0s window. This is sub-band pooling, *not* temporal modeling. Clinical seizures evolve over tens of seconds; only the hand-built downstream persistence logic observed time.
2. **Noisy Clinical Annotations:** Onset and offset times shifted by 3 to 130 seconds between approximate summary tables and raw continuous EDF headers. Training a window classifier on hard binary boundaries with this annotation jitter severely degrades convergence.
3. **Severe Prior Mismatch (Train vs. Test):** Subsampling training negatives inflated training prevalence to ~7.3% (1,966 / 26,966), compared to the natural ambulatory testing prevalence of ~0.4% (914 / 231,220).
4. **Recording-Level Leakage in Architectural Benchmarks:** Benchmark 5.1 split data across whole recordings via `GroupShuffleSplit`. Because patient `sub-002` contains multiple monitoring runs (`run-01`, `run-02`, `run-09`), recording-level splits leaked patient identity between train and test, producing non-comparable numbers to Leave-One-Patient-Out (LOPO).
5. **Brittle Post-Processing Resets & Lockouts:** Hard consecutive-window persistence (requiring continuous $\ge 6.0\text{s}$) reset to zero on brief 1-second drops in fragmented seizures (Sz 2, Sz 9). Concurrently, a 60-second refractory window following a false alarm blinded the detector when true seizures began 10–55s later (Sz 3, Sz 7, Sz 11, Sz 12).
6. **Hardware Filter Bandwidth Mismatch:** The AD8232 front-end's 40 Hz analog low-pass filter eliminates biopotential signal in Level 1 DWT (64–128 Hz) and attenuates Level 2 DWT (32–64 Hz), leaving those sub-bands dominated by thermal noise. The model was trained on clean broadband EEG rather than AD8232-emulated inputs.
7. **Severe Data Scarcity:** Training neural networks on only 4 patients and 14 clinical seizures yields extremely wide bootstrap confidence intervals ([0%, 50%]).

#### 2. Ten Prioritized Model Improvements Implemented

| # | Improvement | Technical Implementation | Code Module |
|---|---|---|---|
| **1** | **Patient-Strict Dataset Expansion** | Enhanced downloader with automated OpenNeuro S3 subject discovery and strict patient-level partitioning (`patient_strict_split`), ensuring zero cross-run patient leakage. | `data_pipeline/download_seizeit2.py`, `classifier/training_utils.py` |
| **2** | **Temporal Recurrence Across Windows** | Replaced intra-window wavelet recurrence with a stateful recurrent neural architecture (`TemporalCNNGRU`) operating across sequences of consecutive 4.0s windows ($T=16\text{ to }32$ windows, carrying hidden state over 30–60s). | `classifier/temporal_model.py` |
| **3** | **Seizure Evolution Biophysical Features** | Added 16 biophysical features capturing electrographic evolution: rhythmicity (autocorrelation peak strength in 2–15 Hz), relative band powers (delta through low-gamma), dominant-frequency drift ($\Delta f_{\text{dom}}$), spectral entropy (Shannon and Wiener), Hjorth parameters, and kurtosis. | `data_pipeline/seizure_evolution_features.py` |
| **4** | **3-Class Artifact Modeling** | Modeled Ambulatory Background (0), High-Frequency Muscle/Motion Artifact (1), and Clinical Seizure (2). Supported direct accelerometry inputs and hard negative mining. | `classifier/temporal_model.py` |
| **5** | **Focal Loss & Transition Margin Masking** | Implemented multi-class Focal Loss ($\gamma=2.0$, $\alpha$) to handle 0.4% stream prevalence without artificial undersampling; applied $\pm 15\text{--}30\text{s}$ boundary masking to avoid penalizing transitional onsets. | `classifier/temporal_model.py` |
| **6** | **Evidence Accumulation & Decoupled Refractory** | Replaced brittle consecutive-window persistence with a CUSUM / Leaky Integrator ($S_t = \max(0, \lambda S_{t-1} + \Delta s_t)$). Tolerates 1-second drops in fragmented bursts (Sz 2, 9). Decoupled notification refractory throttles BLE alerts while allowing internal escalation for true seizures occurring 10–55s post-false-alarm (Sz 3, 7, 11, 12). | `optimization/evidence_accumulator.py`, `optimization/eval_utils.py` |
| **7** | **Two-State Sleep/Wake Clamped CFAR** | Solved nocturnal CFAR decay by detecting quiet sleep via amplitude and accelerometry, clamping threshold adaptation to a wake-state quantile floor (`theta_wake_floor`) to stop morning false-alarm avalanches. | `optimization/cfar_online_threshold.py` |
| **8** | **Patient Baseline Anomaly Score Fusion** | Fitted a robust, constant-memory median/MAD deviation scorer on wearer's initial 15-minute calibration; fused baseline anomaly scores with supervised temporal posteriors to recover low-contrast focal non-motor seizures (`sub-004`). | `classifier/training_utils.py` |
| **9** | **AD8232 Hardware-Matched Retraining & Compute Budget** | Retrained `TemporalCNNGRU` directly on AD8232 emulated data (`multi_patient_data_ad8232.npy`). Allocated realistic edge compute: ~490k cycles/s (0.76% duty cycle @ 64 MHz, ~120 µW active power), well within the 1,140 µW AD8232 power envelope. | `optimization/train_temporal_ad8232_model.py` |
| **10** | **Formal Demotion of Legacy Concepts** | Formally demoted Early Exit (negligible energy savings: 0.1–0.8% compute = 0.3% system power), Two-Stage Cascade (refuted in LOPO), and FastGRNN over wavelet bands from primary status. | Architecture & Documentation |

#### 3. Updated Evaluation Standards & Benchmark Targets
- **Confidence Intervals:** Evaluated with patient-clustered bootstrap resamples ($B=2,000$) over seizures and patients.
- **Null Testing:** Permutation testing with $B=2,000$ circular time-shifts within recordings, preserving temporal autocorrelation and burstiness.
- **Circadian Reporting:** False alarms reported separately during quiet sleep vs. active daytime wakefulness.
- **Success Criteria:** Minimum target of $\ge 50\%$ event sensitivity at $\le 10\text{ FA/24h}$, patient-independent on a cohort of $\ge 20$ held-out patients.

---

### 5.8 Definitive Leak-Free LOPO Cross-Validation Benchmark & Baseline Comparison (`optimization/run_e0_e1_benchmark.py`)

To establish irrevocable scientific ground truth and resolve prior calibration artifacts, the complete benchmark was executed under **strict, leak-free Leave-One-Patient-Out (LOPO) cross-validation** with **`warmup_exclusion_sec = 60.0`** enforced (`commit b1fc6f7`, `optimization/e0_e1_benchmark_report.json`; prior pre-warmup `b6283de` snapshot archived at `optimization/archive/e0_e1_benchmark_report_b6283de.json`) across all 14 clinical seizures in the SeizeIT2 behind-the-ear wearable dataset (4 patients, 7 continuous recordings, 55.82 total physical recording hours):

#### 1. Strict Protocol Integrity & Elimination of Oracle Operating Points
- **Zero Test Data Peeking:** In previous iterations (v5), operating thresholds were swept over pooled test recordings to locate the target FAR, producing an artificial "oracle" operating point. In this canonical benchmark, **every operating threshold is calibrated strictly on training patients ($p \ne P$)** targeting the clinical budget ($\le 24.0\text{ FA/24h}$) with alarms at $t < 60.0\text{ s}$ excluded from seizure hits and counted as false alarms.
- **Blind Transfer:** The chosen training threshold is transferred blindly to held-out test patient recordings without post-hoc tuning.
- **Log-Likelihood Ratio Domain for Neural Inference:** E1 is evaluated in the true Log-Likelihood Ratio domain ($\text{LLR}_t = \text{logit}_2 - \log(\pi_t / (1 - \pi_t))$), completely eliminating the probability-drift collapse observed in prior runs.

#### 2. Cross-Architectural Benchmark Summary (Including Logesparan et al. Literature Baseline)

| Detector Architecture | Source JSON (`commit b1fc6f7`) | LOPO Event Sensitivity | Seizures Caught / 14 | 95% Patient Bootstrap CI | Achieved FAR (/24h) | Budget Status ($\le 24.0$) | Circular-Shift Null Chance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logesparan et al. (OR-Voting, 1-of-2)** | `logesparan_baseline_results.json` | **28.6%** | **4 / 14** | [0.0%, 36.0%] | **11.18** | **HELD (Met)** | — *(not computed)* |
| **Logesparan et al. (AND-Voting, 2-of-2)** | `logesparan_baseline_results.json` | **28.6%** | **4 / 14** | [0.0%, 36.0%] | **33.10** | **EXCEEDED (+37.9%)** | — *(not computed)* |
| **AURA E0: Persistence (Firmware Baseline)** | `e0_e1_benchmark_report.json` | **57.1%** | **8 / 14** | [20.0%, 77.8%] | **64.06** | **EXCEEDED (+166.9%)** | **7.2% (`7.18%`)** |
| **AURA E0: CUSUM Accumulator (Proposed)** | `e0_e1_benchmark_report.json` | **57.1%** | **8 / 14** | **[20.0%, 77.8%]** | **20.21** | **HELD (Met)** | **3.0% ($p = 0.030$)** |
| **AURA E1: Dilated CNN-GRU (LLR LOPO)** | `e0_e1_benchmark_report.json` | **0.0%** | **0 / 14** | [0.0%, 0.0%] | **20.21** | **HELD (Met)** | **0.9% (`0.93%`)** |

*(Artifact provenance note: As documented in `optimization/warmup_exclusion_audit.json`, `optimization/prior_art_comparison_report.json` was generated slightly prior to the `warmup_exclusion_sec = 60.0` re-run of `run_e0_e1_benchmark.py` and therefore retains the `b6283de`-matched `E0 Persistence = 42.9% [6/14] @ 47.72/24h` and `E0 CUSUM = 42.9% [6/14] @ 19.35/24h` paired statistics against Logesparan.)*

#### 3. Key Empirical Findings & Literature Baseline Comparison

1. **CUSUM Slashes False Alarms by 68.5% at Matched 57.1% Clinical Sensitivity (`optimization/e0_e1_benchmark_report.json`):**
   - Pure consecutive persistence achieves 57.1% sensitivity (8/14) under `warmup_exclusion_sec = 60.0` but suffers **64.06 FA/24h**, severely violating the clinical budget because fixed persistence thresholds fail to transfer stably across ambulatory patient baselines.
   - The **CUSUM Evidence Accumulator achieves identical 57.1% sensitivity (8/14, 95% CI [20.0%, 77.8%])** while driving the false-alarm rate down to **20.21 FA/24h** — a **68.5% reduction in false alarms** (`64.06 -> 20.21`) that satisfies the $\le 24.0\text{ FA/24h}$ pooled clinical ceiling.
   - Permutation testing against 200 circular time-shifts yields **$p = 0.030$ (3.0% null chance)** for `E0 CUSUM` (vs. `7.2%` [`7.18%`] for `E0 Persistence` and `0.9%` [`0.93%`] for `E1 Neural`), rejecting the null hypothesis of a chance Poisson process at the pooled level.
   - *Warm-Up Exclusion Shift vs. `b6283de`:* Enforcing `warmup_exclusion_sec = 60.0` during training-fold calibration shifted selected fold thresholds slightly (`E0 Persistence`: flipped `sub-001 run-07 sz1` and `sub-004 run-01 sz2`, `6/14 -> 8/14`, `47.72 -> 64.06/24h`; `E0 CUSUM`: flipped `sub-002 run-01 sz2` and `run-09 sz1`, `6/14 -> 8/14`, `19.35 -> 20.21/24h`), while eliminating `E1 Neural`'s sole `sub-011 sz14` detection because that trigger fired at **`t = 39.0 s`** inside the 60 s warm-up (`1/14 @ 19.78/24h -> 0/14 @ 20.21/24h`).
2. **Head-to-Head Comparison with Logesparan et al. (2012) (`optimization/prior_art_comparison_report.json`):**
   - Logesparan et al. (OR-voting) catches 4 of 14 seizures (28.6%, 95% CI `[0.0%, 36.0%]`) at 11.18 FA/24h (unchanged by 60 s warm-up exclusion).
   - In the paired `optimization/prior_art_comparison_report.json` snapshot (comparing Logesparan OR against the `6/14 @ 19.35/24h` `E0 CUSUM` snapshot prior to re-running `run_e0_e1_benchmark.py`), AURA E0 CUSUM showed a paired sensitivity gain of **+17.2%** (`+17.24%`), with 95% patient-clustered bootstrap CI **[+0.0%, +50.0%]**, paired one-tailed bootstrap **$p = 0.059$**, and **exact two-sided McNemar and Sign test $p = 0.6250$** (`b = 3` AURA-only, `c = 1` Logesparan-only). Against the post-warmup `e0_e1_benchmark_report.json` re-run (`8/14 [57.1%, CI (20.0%, 77.8%)] @ 20.21/24h`), bootstrap intervals continue to overlap (`[0.0%, 36.0%]` vs. `[20.0%, 77.8%]`).
   - *Statistical Conclusion:* Because confidence intervals overlap and paired hypothesis tests remain non-significant on $n=14$ seizures across $K=4$ patients, AURA does **not** demonstrate a statistically significant separation over Logesparan et al.
3. **Worst-Patient Reporting & Inter-Patient Variance Breakdown (`optimization/e0_e1_benchmark_report.json`):**
   - While the pooled `E0 CUSUM` false-alarm rate of 20.21 FA/24h meets the target ceiling, pooled figures mask substantial inter-patient disparity:
     - `sub-001`: **26.27 FA/24h** (1/1 hit, threshold $\theta = 71.0$) &rarr; **EXCEEDS 24.0 BUDGET**
     - `sub-002`: **12.13 FA/24h** (6/8 hits [75.0%], threshold $\theta = 72.0$) &rarr; Met
     - `sub-004`: **29.84 FA/24h** (1/4 hits, threshold $\theta = 70.0$) &rarr; **EXCEEDS 24.0 BUDGET**
     - `sub-011`: **0.00 FA/24h** (0/1 hits, threshold $\theta = 71.0$) &rarr; Met
   - Under blind threshold transfer, 2 of the 4 patients exceed the clinical 24 FA/24h budget due to ambulatory chewing/movement variations during daytime wakefulness.
   - Furthermore, patient `sub-002` (which presents with frequent nocturnal hyperkinetic seizures) contributes **6 of the 8 total detected seizures (75.0%)**.
4. **Per-Patient LOPO Breakdown (`logesparan_baseline_results.json` & `e0_e1_benchmark_report.json`):**

| Patient ID | Clinical Seizures | Recorded Duration | Logesparan OR Hits (FAR) | E0 Persistence Hits (FAR) | E0 CUSUM Hits (FAR) | E1 Neural Hits (FAR) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sub-001` | 1 | 13.70 h | 0 / 1 (1.75 / 24h) | **1 / 1 (136.60 / 24h)** | **1 / 1 (26.27 / 24h)** | 0 / 1 (0.00 / 24h) |
| `sub-002` | 8 | 17.81 h | 3 / 8 (0.00 / 24h) | **6 / 8 (24.26 / 24h)** | **6 / 8 (12.13 / 24h)** | 0 / 8 (0.00 / 24h) |
| `sub-004` | 4 | 18.50 h | 1 / 4 (29.84 / 24h) | 1 / 4 (68.76 / 24h) | **1 / 4 (29.84 / 24h)** | 0 / 4 (0.00 / 24h) |
| `sub-011` | 1 | 5.81 h | 0 / 1 (8.26 / 24h) | 0 / 1 (0.00 / 24h) | 0 / 1 (0.00 / 24h) | 0 / 1 (194.05 / 24h)* |

*(Note: `sub-011` E1 Neural previously counted 1/1 in `b6283de`; under `warmup_exclusion_sec = 60.0`, its `t = 39.0 s` trigger is excluded from hits and counted as a false alarm, raising `sub-011` E1 FAR from `189.92` to `194.05 / 24h`.)*

#### 4. Clinical Semiology Breakdown (Motor vs. Non-Motor vs. Impaired)

| Clinical Semiology Category | Total Events | Logesparan OR Caught | E0 Persistence Caught | E0 CUSUM Caught | E1 Temporal Neural Caught |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Motor / Hyperkinetic / Tonic** | **8** | 3 / 8 (37.5%) | **7 / 8 (87.5%)** | **7 / 8 (87.5%)** | 0 / 8 (0.0%) |
| **Non-Motor Focal Aware** | **5** | 1 / 5 (20.0%) | **1 / 5 (20.0%)** | **1 / 5 (20.0%)** | 0 / 5 (0.0%) |
| **Impaired / Unclassified Focal** | **1** | 0 / 1 (0.0%) | 0 / 1 (0.0%) | 0 / 1 (0.0%) | 0 / 1 (0.0%) |

- **Motor & Hyperkinetic Events Dominate Detectability:** Under `warmup_exclusion_sec = 60.0`, both E0 Persistence and E0 CUSUM catch **7 of 8 motor events (87.5%)** across `sub-001` (`tonic`) and `sub-002` (`hyperkinetic`, `6/7` motor events), while E0 CUSUM maintains bounded pooled false alarms (`20.21 vs. 64.06 FA/24h`).
- **Focal Aware Non-Motor Seizures Remain Elusive:** Behind-the-ear biopotential dipoles capture minimal non-propagating cortical activity; Logesparan OR, E0 Persistence, and E0 CUSUM each recover 1 of 5 non-motor seizures in `sub-004` (`run-01 sz2`).
- **Early Impaired Event (`sub-011 sz14`):** Occurring at `t = 33.0–85.0 s` with rail saturation across all `53/53` seizure windows under AD8232 emulation and `[3.0, 60.0 s]` overlap with initialization warm-up, **0 of 4** detectors achieve a valid post-warmup detection.

#### 5. Physical Motion & EMG Artifact Controls (`optimization/test_motion_controls.py`)

To resolve whether line-length detections are driven by head movement artifacts or true biopotentials:
1. **Accelerometer-Only Detector Control:**
   - Evaluated on synchronized 3D accelerometry (`EEG SD ACC X, Y, Z` from `sub-002 run-01_mov.edf`).
   - At a matched false-alarm rate of 37.96 FA/24h, an accelerometer-only line-length detector catches **0 of 2 clinical seizures (0.0% sensitivity)**.
   - **Biophysical Mechanism:** During hyperkinetic convulsion, the patient's head remains resting stationary on the pillow while peripheral limbs convulse (mastoid ACC standard deviation was **0.00074 g during seizure vs. 0.00300 g during baseline**). Accelerometry alone is completely blind to these clinical events; biopotential sensing is indispensable.
2. **Spectral Dissociation (0.5–12 Hz EEG vs. 12–40 Hz EMG/Motion):**
   - Spectral band analysis across all 14 clinical seizures shows that:
     - **Low-frequency electrographic rhythmicity (0.5–12 Hz)** is elevated by an average of **1.94×** over preictal baseline.
     - **High-frequency EMG/motor tone (12–40 Hz)** is elevated by an average of **2.20×** over preictal baseline.
   - Both genuine electrographic rhythmicity and scalp muscle activation co-occur during clinical seizures, contributing constructively to biopotential trajectory line-length.

#### 6. Firmware Parity Verification (`firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`)
- To ensure full embedded parity, the Leaky CUSUM Evidence Accumulator was implemented directly in C (`EvidenceAccumulatorC`) with:
  - Fixed leaky integration: $S_t = \max(0, \lambda S_{t-1} + (s_t - \delta))$
  - Decoupled notification refractory timer (60s) with 1.8× escalation threshold.
  - Zero dynamic heap allocation and zero floating-point transcendental calls.
  - Accompanied by `LeakyBucketGovernorQ16` running integer fixed-point arithmetic on ARM registers without runtime float division.
- Algorithmic logic and numerical alignment verified via [`tests/test_ad8232_firmware_parity.py`](tests/test_ad8232_firmware_parity.py) and [`tests/test_c_harness_and_normalizer_parity.py`](tests/test_c_harness_and_normalizer_parity.py) (verifying `gcc -std=c99 -Wall -Wextra`, `-fsanitize=address,undefined`, warm-up + post-warm-up Python vs. C normalizer debug parity `< 1e-3`, and `arm-none-eabi-gcc` Cortex-M4F build/map sizing).
- Native host C compilation and execution verified with 0 warnings and 0 sanitizer errors via GCC test harness in [`tests/test_c_firmware_harness.c`](tests/test_c_firmware_harness.c).

#### 7. Pre-Committed Binding Decision Rule Verdict
- **Pre-Commitment Criterion:** If the neural network cannot beat calibrated dual-channel line-length with non-overlapping confidence intervals under leak-free LOPO, the project decision rule mandates shipping line-length + CUSUM + governor in firmware and dropping the neural network.
- **Verdict:** Under `warmup_exclusion_sec = 60.0` (`optimization/e0_e1_benchmark_report.json`), E0 CUSUM catches **8 of 14 seizures (57.1%, 95% CI: [20.0%, 77.8%])** at **20.21 FA/24h** ($p=0.030$), decisively beating E1 Neural (**0 of 14 seizures, 0.0%**, 95% CI: [0.0%, 0.0%] at 20.21 FA/24h).
- **Final Architectural Decision:** The production wearable firmware ships **Calibrated Dual-Channel Line-Length + Streaming $P^2$ Normalizer + CUSUM Evidence Accumulator + Leaky-Bucket Governor**. The neural network is formally demoted and retired from edge firmware.

#### 8. Tier 0 Normalizer 15-Arm Pre-Registered Factorial Ablation (`optimization/ablation_normalizer_tier0.py`)
The v9/v9.1 runs were superseded by the pre-registered v3 15-arm multi-budget LOPO factorial benchmark (`configs/pre_registered_factorial_config_v3.json`, `commit b1fc6f7`, uniform `warmup_exclusion_sec = 60.0`, prior snapshots archived at [`optimization/archive/tier0_factorial_ablation_results_b350d74.json`](optimization/archive/tier0_factorial_ablation_results_b350d74.json) and `optimization/archive/tier0_factorial_ablation_results_35a0ffa.json`), reported in full in **Section 5.4.4** above:
- **Dual Primary Comparisons (Budgets 5.0 / 10.0 / 24.0 FA/24h):** `P2_unclamped_both_k5_timeout30s` achieved **7.1%** (1/14, 3.44 FA/24h), **28.6%** (4/14, 7.31 FA/24h), and **42.9%** (6/14, 10.32 FA/24h), which is **comparable** (non-significant under dual exact McNemar, Sign, and 1,000-resample patient bootstrap CI tests; limited by $n=14, K=4$ statistical power) to both pre-registered primary comparators: `FIFO_unclamped_no_freeze` (7.1% at 2.58/24h, $p=1.0000$; 7.1% at 5.59/24h, $p=0.2500$; 7.1% at 7.31/24h, $p=0.0625$) and `FIFO_clamped_no_freeze` ($\pm 10\sigma$: 0.0% at 0.43/24h, $p=1.0000$; 0.0% at 3.01/24h, $p=0.1250$; 35.7% [5/14] at 14.62/24h, $p=1.0000$). `P2_clamp100_both_k5_timeout30s` ($\pm 100\sigma$) matched the unclamped proposed arm identically across all three budgets.
- **Supported Technical Effect (ARM Linker-Verified SRAM Footprint):** Confirmed by `arm-none-eabi-gcc 9-2019-q4-major` (`9.2.1`) Cortex-M4F ELF/map/nm artifacts archived in `docs/verification/` (`text=5212, data=1088, bss=624, dec=6924 [0x1b0c]`), full C `StreamingNormalizer` state (`g_normalizer_state`) occupies **396 bytes** (`0x18c`; four `P2Estimator` instances = **368 bytes**), yielding an **18.18× volatile memory reduction** vs. the **7,200-byte** 900-sample dual-channel FIFO buffer (**19.57×** across estimators alone), with Cortex-M4F update cost analytically estimated at **168 cycles/step** vs. **1,820 cycles/step** (instruction-set estimate, not physical silicon bench data).
- **Mechanistic Trace Audit (`200,946` total / `200,526` post-warmup epochs):** Unclamped FIFO and $P^2$ track the same median baseline (Pearson $r = 0.7805\text{--}0.8499$), but unclamped FIFO emits extreme linear spikes (up to `394.02` vs. $P^2$ no-freeze `96.27`), driving unclamped FIFO LOPO thresholds to `186.32–2,587.80`, whereas $\pm 10\sigma$ clamping in `FIFO_clamped_no_freeze` removes tail inflation symmetrically.
- **7-Arm Artifact Injection & Blanking Benchmark (770 Events, 5 Seeds, `210/210` Rail Drops Verified) + Real Clinical Overlap Audit:** Mechanism (i) freeze-only arms reduce clean-counterfactual post-pop drift/recovery latency (`779.23 s -> 0.18–221.83 s`) without reducing total active-burst FAs (`36.0–39.8` vs. `39.2`), whereas Mechanism (ii) downstream contact/rail blanking eliminates rail-drop (`0.0`) and lead-off (`0.0`) FAs across all three blanking arms (`24.2`, `26.6`, `28.8` vs. `39.2`), overlapping **4.127%** all / **2.313%** post-warmup clinical seizure windows (vs. **10.867%** for physical ACC veto).

#### 9. AURA-2 Cascaded Architecture Benchmark & Retirement Analysis (`optimization/run_aura2_cascaded_benchmark.py`)
To test whether returning to a multi-tiered cascaded architecture (sensitive wake-gate + trigger-conditioned neural verifier) could rehabilitate neural inference under `warmup_exclusion_sec = 60.0` (`optimization/aura2_cascaded_benchmark_report.json`, `commit b1fc6f7`; archived `b6283de` snapshot in `optimization/archive/aura2_cascaded_benchmark_report_b6283de.json`), an empirical LOPO trial was pre-registered and executed:

- **Pre-Registered Acceptance Rule:** The Tier 3 neural verifier is retained IF AND ONLY IF under LOPO:
  1. *False Alarm Reduction:* $\ge 40.0\%$ reduction relative to Tier 1 wake-gate triggers alone.
  2. *Non-Inferior Seizure Retention:* $100.0\%$ retention of Tier 1 caught seizures (zero added misses).
  3. *Compute Bounding:* Executed compute duty fraction $\le 5.0\%$ of continuous inference.
- **LOPO Empirical Results (55.8 h Retrospective Offline BTE Data, `warmup_exclusion_sec = 60.0`):**

| Pipeline Stage | Evaluated Detector | Seizures Caught | Seizure Retention | False Alarms (FAR) | FA Reduction | Executed Steps / MAC Savings | Active Duty Cycle | Decision Rule Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 Wake-Gate Alone** | Sensitive E0 CUSUM ($\theta=53.85$) | **9 / 14 (64.3%)** | Baseline (100%) | 257 (110.49 / 24h) | Baseline (0.0%) | — | 100.0% | — |
| **AURA-2 Cascaded FastGRNN**| FastGRNN + Early-Exit ($\tau=0.89$) | **2 / 14 (14.3%)** | **22.2% (FAILED)** | **46 (19.78 / 24h)** | **82.1% (PASSED)** | **4.43 / 8 steps (44.6% savings)** | **0.1344% (744× gating)** | **RETIRED (Failed Retention)** |
| **AURA-2 Cascaded GRU** | 1-Layer GRU ($\tau=0.87$) | 0 / 14 (0.0%) | 0.0% (FAILED) | 20 (8.60 / 24h) | 92.2% (PASSED) | 8.00 / 8 steps (0.0% savings) | 0.1344% (744× gating) | **RETIRED (Failed Retention)** |

- **Root Cause Analysis:**
  1. *The FA Reduction is an Artifact of Mass Rejection:* The verifier's 82.1% false alarm reduction occurred because the network rejected nearly everything (losing 7 of 9 true seizures). A detector that rejects all inputs achieves 100% false-alarm reduction.
  2. *Cross-Patient Generalization Failure:* On 4 patients with 14 seizures, positive training episodes per fold range from 2 to 13. Electrographic semiologies differ fundamentally: `sub-002`'s violent hyperkinetic seizures look like muscle artifact to a model trained on `sub-001` (tonic) and `sub-004` (focal aware).
  3. *Duty Cycle vs. Front-End Reality:* While wake-gating reduced neural execution to 0.1344% duty cycle (744× gating), Tier 1 and the biopotential front end still run continuously (consuming ~99.7% of total system energy). Algorithm compute gating yields negligible battery extension on actual hardware.
  4. *Final Architectural Decision:* In accordance with the pre-registered protocol, the neural verifier is **formally retired from edge firmware**. Production firmware focuses exclusively on the hardware-coupled Tier 0 + Tier 1 + Tier 4 pipeline.

---

### 5.9 Uniform 60 s Warm-Up Exclusion Audit (`optimization/run_warmup_audit.py`, `optimization/warmup_exclusion_audit.json`)

To eliminate startup-transient credit and align all offline evaluation scripts under a single causal rule, `commit b1fc6f7` enforced **`warmup_exclusion_sec = 60.0`** across every LOPO scoring and threshold-selection loop: **any alarm firing at $t < 60.0\text{ s}$ (or prior to estimator initialization) never counts as a seizure hit and always counts as a false alarm.** An automated side-by-side audit (`optimization/run_warmup_audit.py` &rarr; `optimization/warmup_exclusion_audit.json`) compared pre-warmup archived snapshots in `optimization/archive/` against the regenerated post-warmup JSONs, paying specific attention to **`sub-011` Seizure 14** (`sub-011_ses-01_task-szMonitoring_run-02_eeg_sz1`, onset `33.0 s`, offset `85.0 s`, 30 s preictal tolerance window `[3.0 s, 85.0 s]`, overlap `[3.0 s, 60.0 s]` with `< 60 s` warm-up):

| Benchmark Harness | Detector / Arm | Archived Pre-Warmup Snapshot (Commit) | Post-Warmup `b1fc6f7` (`warmup = 60.0 s`) | Audited Warm-Up Mechanism / Shift |
| :--- | :--- | :---: | :---: | :--- |
| **`e0_e1_benchmark`** | `E1 Neural (Dilated CNN-GRU)` | `1 / 14` (`7.1%`) @ `19.78/24h` (`b6283de`) | **`0 / 14` (`0.0%`) @ `20.21/24h`** | Single `sub-011 sz14` alarm fired at **`t = 39.0 s`** (`< 60.0 s`); excluded from hits & scored as FA. |
| **`e0_e1_benchmark`** | `E0 CUSUM` | `6 / 14` (`42.9%`) @ `19.35/24h` (`b6283de`) | **`8 / 14` (`57.1%`) @ `20.21/24h`** | Warmup FA reclassification shifted fold training thresholds, flipping `sub-002 run-01 sz2` & `run-09 sz1` to hits (`sub-011`: `0 -> 0`). |
| **`e0_e1_benchmark`** | `E0 Persistence` | `6 / 14` (`42.9%`) @ `47.72/24h` (`b6283de`) | **`8 / 14` (`57.1%`) @ `64.06/24h`** | Fold threshold shift flipped `sub-001 sz1` & `sub-004 sz2` to hits (`sub-011`: `0 -> 0`). |
| **`logesparan_baseline`** | `OR-Voting` / `AND-Voting` | `4 / 14` @ `11.18` / `33.10/24h` (`b6283de`) | **`4 / 14` @ `11.18` / `33.10/24h`** | Unchanged; zero flipped seizures. |
| **`tier0_factorial`** | `P2_unclamped_both_k5_timeout30s` (@ `24.0`) | `7 / 14` @ `13.76/24h` (`b350d74`) | **`6 / 14` @ `10.32/24h`** | `MAD_FLOOR = 1.0` + 60 s startup guard + `warmup=60s` removed spurious `t<10s` `sub-011 sz14` credit (`35a0ffa` & `b1fc6f7`). |
| **`tier0_factorial`** | `FIFO_unclamped_no_freeze` (@ `24.0`) | `5 / 14` @ `14.62/24h` (`b350d74`) | **`1 / 14` @ `7.31/24h`** | Spurious `sub-011 sz14` warmup hit removed; unclamped linear spike distribution sets training thresholds to `186.32–2,587.80` (`35a0ffa` & `b1fc6f7`). |
| **`task3_detector_improvements`** | `Baseline` / Feature Candidates (@ `24.0`) | Baseline `7 / 14` @ `13.76/24h` (`01e546d`) | **Baseline `4 / 14` (`28.6%`) @ `10.32/24h`** | Removed unguarded `t < 10 s` $P^2$ startup spike + `sub-011` credit (`1 -> 0` across all 4 arms); all candidate features still dropped. |
| **`chance_and_baselines`** | `AURA FastGRNN` (all budgets `1/5/10/24`) | `1 / 14` (median delay `-24.0 s`, `b481dcd`) | **`0 / 14` (`4.75–7.34/24h`)** | Prior `-24.0 s` delay was a causal startup alarm at **`t = 9.0 s`** (`9.0 - 33.0 = -24.0 s`); excluded at `warmup = 60.0 s`. |
| **`patient_calibrated_froc`** | `Streaming P^2 Line-Length` (@ `10.0`) | `4 / 14` @ `9.50/24h` (`b481dcd`) | **`0 / 14` @ `9.93/24h`** | At target 10 FA/24h, training-fold threshold tightening eliminated the 4 borderline hits; `@ 24/48/72` remained `4 / 4 / 5`. |
| **`aura2_cascaded_benchmark`** | `AURA-2 Cascaded FastGRNN` | `1 / 14` @ `9.89/24h` (`b6283de`) | **`2 / 14` (`14.3%`) @ `19.78/24h`** | Still failed `100%` retention rule (`22.2%` vs. Tier 1 `9/14` @ `110.49/24h`); `RETIRED`. |

---

## 6. Directory Structure & Quickstart

```
AURA/
├── configs/
│   ├── pre_registered_factorial_config.json    # Initial v9 pre-registration manifest
│   ├── pre_registered_factorial_config_v2.json # v9.1 pre-registration adding +/-100 safety clamp
│   └── pre_registered_factorial_config_v3.json # v3 pre-reg: dual-FIFO comparators, warmup=60s, blanking & overlap
├── classifier/
│   ├── temporal_model.py        # Temporal 1D-CNN + stateful GRU, FocalLoss, margin masking
│   ├── compressed_fastgrnn.py   # Low-rank quantized streaming FastGRNN
│   ├── fastgrnn_model.py        # Native PyTorch FastGRNN module with multi-head early exit
│   ├── rnn_model.py             # Baseline GRU / LSTM models
│   └── training_utils.py        # Patient-strict split, Anomaly scorer, class weights
├── data/
│   └── seizeit2/                # Genuine OpenNeuro ds005873 BTE recordings (sub-001..011)
├── data_pipeline/
│   ├── seizure_evolution_features.py # Rhythmicity, band powers, drift, entropy, Hjorth
│   ├── features.py              # Single-step DWT & BoundedOnlineNormalizer
│   ├── prepare_features.py      # Full continuous feature extractor (zero normal subsampling)
│   ├── multi_patient.py         # Multi-patient dataset builder with whole-recording groups
│   ├── simple_edf.py            # Zero-dependency, pure-NumPy EDF reader
│   ├── download_seizeit2.py     # Pure-Python OpenNeuro BIDS downloader & patient discovery
│   ├── ad8232_emulation.py      # Fixed-point AD8232 biopotential front-end emulation
│   └── bilateral_evolution_features.py # 72D bilateral temporal feature pipeline
├── docs/
│   └── verification/            # Checked-in Cortex-M4F arm-none-eabi-gcc ELF/map/nm/size outputs
│       ├── arm_toolchain_version.txt
│       ├── build_command.txt
│       ├── normalizer_nm_output.txt
│       ├── normalizer_size_map_excerpt.txt
│       └── normalizer_size_output.txt
├── firmware/
│   ├── aura_ad8232_firmware/    # Production C/Arduino firmware & StreamingNormalizer / CUSUM header
│   ├── aura_edge_inference/     # FastGRNN reference sketch & BLE service headers
│   └── BUILD_NOTES.md           # Target Cortex-M4F template build & SHA-256 manifest
├── optimization/
│   ├── archive/                 # 15 pre-warmup / earlier-commit archived JSON snapshots (b350d74..b6283de)
│   ├── evidence_accumulator.py  # CUSUM / Leaky Integrator & decoupled notification refractory
│   ├── train_temporal_ad8232_model.py # Hardware-matched temporal retraining on AD8232
│   ├── system_power_model.py    # Rigorous 2-channel physiological power model (SBAS502C)
│   ├── patient_calibrated_benchmark.py # Multi-modal patient-calibrated LOPO benchmark
│   ├── chance_and_baselines.py  # Poisson chance model & single-feature threshold baselines
│   ├── benchmark_alternatives.py# Fair cross-architectural benchmarking (strict patient grouping)
│   ├── cfar_online_threshold.py # Two-state sleep/wake clamped CFAR detector
│   ├── eval_utils.py            # Causal persistence (6.0s default) & evidence accumulator
│   ├── test_logesparan_baseline.py # Literature-baseline LOPO benchmark (Logesparan OR/AND voting)
│   ├── compare_logesparan_aura.py  # Paired bootstrap & exact McNemar/Sign literature comparison
│   ├── run_e0_e1_benchmark.py   # Dual-channel line-length vs temporal CNN-GRU benchmark
│   ├── ablation_normalizer_tier0.py # Tier 0 15-arm v3 factorial ablation, trace audit & blanking
│   ├── improve_detector_tier1_tier2.py # Decision-gated feature ablation & rule-based verifier test
│   ├── test_leaky_bucket_governor.py # Hardware-enforced LeakyBucketGovernorQ16 LOPO validation
│   ├── run_aura2_cascaded_benchmark.py # AURA-2 cascaded architecture benchmark
│   ├── run_warmup_audit.py      # Side-by-side warmup_exclusion_sec = 60.0 audit script
│   └── warmup_exclusion_audit.json # Pre/post-warmup audit manifest across all harnesses
├── scripts/
│   ├── audit_reproducibility.py # SHA-256 manifest & live C/Python parity audit
│   └── generate_data_manifest.py # Dataset manifest generator
└── tests/
    ├── fixtures/                # Unit test fixture data
    ├── generate_ad8232_golden_vectors.py # Golden test vector generator for AD8232 AFE parity
    ├── golden_vectors_ad8232.json # Reference AD8232 golden vectors
    ├── test_ad8232_firmware_parity.py # Python reference vs golden vector tests
    ├── test_ad8232_pipeline.py  # End-to-end AD8232 + pipeline unit tests
    ├── test_c_firmware_harness.c # Standalone C99 unit harness (-Wall -Wextra, ASan/UBSan)
    ├── test_c_harness_and_normalizer_parity.py # C harness + Python/C debug parity + ARM ELF sizing
    ├── test_compressed_fastgrnn.py # SVD compression & fixed-point LUT tests
    ├── test_dilated_model_and_72d_features.py # 72D bilateral model & feature tests
    ├── test_download_and_ablation.py # OpenNeuro pagination & Tier 0 ablation harness tests
    ├── test_eval_utils.py       # Event evaluation & warmup_exclusion_sec tests
    ├── test_firmware_parity.py  # Firmware pipeline parity checks
    ├── test_lopo_validation.py  # Leave-One-Patient-Out validation tests
    ├── test_model_improvements.py # Candidate feature / verifier tests
    ├── test_seizeit2_loader.py  # SeizeIT2 BIDS loader tests
    ├── test_simple_edf.py       # Sample-by-sample EDF reader parity test against MNE
    └── test_temporal_model_and_evidence.py # Temporal CNN-GRU, CFAR & evidence accumulator tests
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

# 2. Run system physiological power model (SBAS502C voltage-standardized)
python optimization/system_power_model.py

# 3. Run cross-model architectural benchmark
python optimization/benchmark_alternatives.py

# 4. Run compressed model benchmark (Low-Rank SVD + Q15 LUT)
python optimization/benchmark_compressed_model.py

# 5. Run Poisson chance model & baseline comparison
python optimization/chance_and_baselines.py

# 6. Run patient-calibrated multi-modal benchmark (LOPO across 14 seizures)
python optimization/patient_calibrated_benchmark.py

# 7. Run Tier 0 normalizer 15-arm multi-budget factorial ablation
python optimization/ablation_normalizer_tier0.py

# 8. Run full unit test suite
python -m unittest discover tests -v
```

---

## 7. Model Compression & Edge Resource Accounting

### Model Weight & Compute Compression
For extreme memory-constrained microcontrollers (Nordic nRF52840: 64 KB SRAM, 256 KB Flash budget), AURA provides low-rank SVD recurrent decomposition and fixed-point activation lookups (`classifier/compressed_fastgrnn.py`):

| Edge Architecture | Parameters | Flash Size (FP32) | Flash Size (INT8) | Working SRAM | AUROC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-Rank FastGRNN (FP32)** | 3,084 | 12.05 KB | 3.01 KB | 0.20 KB | 0.6746 | 0.0066 |
| **Low-Rank FastGRNN (SVD r=8)** | 1,548 | 6.05 KB | 1.51 KB | 0.23 KB | 0.5923 | 0.0057 |
| **Fixed-Point Q15 LUT Emulation** | N/A | 13.05 KB | 4.01 KB | 0.25 KB | 0.6239 | 0.0046 |

- **Recurrent Weight Reduction:** Recurrent parameters reduced by **66.7%** ($2,304 \to 768$ weights) via Truncated SVD.
- **FLOPs / MACs Reduction:** Cell multiply-accumulate operations reduced from 2,592 to 1,056 per step (**59.3% MAC savings**).
- **Zero Transcendental Calls:** 256-entry Q15 LUT replaces all `expf()`, `tanhf()`, and `sigmoid()` instructions, retaining 0.6239 AUROC.

---

## 8. Third-Party Licenses & Attribution

- **Microsoft EdgeML (FastGRNN):** Native PyTorch FastGRNN cell derived from architectural specifications in Kusupati et al., *"FastGRNN: A Fast, Accurate, Stable and Tiny RNN for Edge Devices"*, NeurIPS 2018 (MIT License).
- **SeizeIT2 BTE Wearable Dataset:** OpenNeuro accession number `ds005873` (Dedicated to Public Domain under Creative Commons CC0 1.0 Universal). Cite: Vandecasteele et al., *"The SeizeIT2 dataset: Behind-the-ear wearable EEG and multi-modal recordings in patients with focal epilepsy"*, Scientific Data, 2023.
- **CHB-MIT Database:** Goldberger AL et al., PhysioNet (2000).
