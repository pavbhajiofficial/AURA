# AURA: Adaptive Ultra-Low-Power Recurrent Architecture for Wearable Behind-the-Ear EEG Event Monitoring

AURA is an edge-native biopotential inference architecture designed for continuous, ultra-low-power epileptic event detection on resource-constrained microcontrollers (e.g., ARM Cortex-M4, Nordic nRF52840).

---

## 1. Key Innovations & Architecture

1. **Truly Progressive Wavelet Decomposition:**
   Instead of computing a monolithic 5-level Discrete Wavelet Transform (DWT) upfront (~34k MAC cycles), AURA executes level-by-level decomposition on-demand ($cD_1 \rightarrow cD_2 \rightarrow \dots$).
2. **Intermediate Early-Exit Recurrent Classification:**
   Each decomposition level feeds statistical features directly into a causal FastGRNN cell (1,548 parameters). If an intermediate output head detects benign background activity with high statistical confidence, subsequent filter passes and recurrent steps are terminated immediately.
3. **Learn-Then-Test (LTT) Conformal Risk Control:**
   Prevents premature false-normal exits at high-frequency bands (64–128 Hz) before rhythmic ictal discharges appear, certifying an empirical upper bound on the event miss rate via exact Clopper-Pearson binomial inversion.
4. **Prediction-Gated Baseline Calibration:**
   Dynamically tracks electrode impedance swings and contact drift ($0.5\times$ to $3.0\times$) during confirmed normal activity, while instantaneously freezing update statistics during detected events to prevent signal assimilation.
5. **Temporal Persistence Alarm Logic:**
   Integrates raw window predictions across time (8s raise persistence, 20s clear, 60s refractory) to suppress single-window flicker and ensure reliable event-level alarms.

---

## 2. Third-Party Licenses & Attribution

- **Microsoft EdgeML (FastGRNN):**
  This project incorporates and adapts code from Microsoft Research's **EdgeML** repository, licensed under the **MIT License**.
  - *Reference:* Aditya Kusupati, Manish Singh, Kush Bhatia, Ashish Kumar, Prateek Jain, Manik Varma. *"FastGRNN: A Fast, Accurate, Stable and Tiny RNN for Edge Devices."* Advances in Neural Information Processing Systems (NeurIPS), 2018.
  - *Source:* https://github.com/microsoft/EdgeML
- **Clinical Datasets:**
  - **CHB-MIT Scalp EEG Database:** Boston Children's Hospital and Massachusetts Institute of Technology, available via PhysioNet. Goldberger AL et al., *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.* Circulation 101(23):e215-e220 (2000).
  - **SeizeIT2 BTE Wearable Dataset:** Ambulatory 4-channel behind-the-ear wearable recordings from the Byteflies Sensor Dot, hosted on OpenNeuro (dataset accession number `ds005873`).

---

## 3. Directory Layout

```
AURA/
├── classifier/
│   ├── fastgrnn_model.py        # Streaming FastGRNN with multi-head early exit
│   ├── rnn_model.py             # Baseline LSTM / GRU classifiers
│   └── training_utils.py        # Loss functions, class rebalancing, device mapping
├── data/
│   ├── chb01/                   # Real clinical recordings (chb01_03, chb01_04, chb01_15)
│   ├── chb02/                   # Real clinical recordings (chb02_16)
│   └── seizeit2/                # OpenNeuro ds005873 BIDS wearable BTE dataset
├── data_pipeline/
│   ├── features.py              # Progressive single-step DWT, feature extraction & normalizer
│   ├── windowing.py             # Raw EDF loading, windowing, and label parsing
│   ├── multi_patient.py         # Multi-patient dataset builder with group isolation
│   └── download_seizeit2.py     # Pure-Python downloader for genuine OpenNeuro BIDS data
├── optimization/
│   ├── conformal_exit.py        # Learn-Then-Test risk certification for exit thresholds
│   ├── eval_utils.py            # Event-based metrics (sensitivity, FA/24h, onset delay)
│   ├── ablation_table.py        # Central results logger
│   └── benchmark_alternatives.py# Fair cross-model comparative benchmarks
└── run_ablation_matrix.py       # 2x2 mechanism ablation and contact degradation study
```

---

## 4. Setup & Installation

```bash
# 1. Clone repository
git clone <repo-url>
cd AURA

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Microsoft EdgeML
git clone https://github.com/microsoft/EdgeML.git
cd EdgeML
pip install -e .
cd ..
```

---

## 5. Running Experiments (Real Clinical Data)

### Step 1: Extract Features Across Patients
```bash
python data_pipeline/multi_patient.py --dataset chbmit
```

### Step 2: Run Mechanism Ablation Matrix
```bash
python run_ablation_matrix.py
```

### Step 3: Run Baseline Comparison
```bash
python optimization/benchmark_alternatives.py
```

### Step 4: Run Unit Tests
```bash
python -m unittest discover tests
```

---

## 6. Hardware Profiling Protocol & Power Accounting

### Execution Cycles (Instrumented on Cortex-M4 Hardware)
Active execution cycles are measured directly via the ARM Cortex-M4 hardware cycle counter (`DWT->CYCCNT`) on the **Seeed Studio XIAO nRF52840** (64 MHz):
- **Stage Cycle Breakdown:**
  - Level 1 Exit (Step 0): 20,114 cycles (58.9% compute cycles saved)
  - Level 2 Exit (Step 1): 31,974 cycles (34.6% compute cycles saved)
  - Level 3 Exit (Step 2): 39,674 cycles (18.9% compute cycles saved)
  - Level 4 Detail (Step 3): 45,274 cycles (7.5% compute cycles saved)
  - Full Execution (Step 4): 48,924 cycles (0.0% savings, full 5-band evaluation)

### System-Level Energy & Power Architecture
In an ultra-low-power wearable, CPU compute energy is only one component of system energy. The table below delineates the full system power budget (ARM Cortex-M4F @ 64 MHz, 3.3V, Analog Front End, and BLE):
- **Cortex-M4 Active Inference:** 4.8 mA @ 3.3V ($15.84\text{ mW}$, $0.2475\ \mu\text{J}$ per 1k cycles).
- **Cortex-M4 Sleep (System ON, RTC retention):** $1.5\ \mu\text{A}$ @ 3.3V ($4.95\ \mu\text{W}$).
- **EEG Analog Front-End (AFE, e.g. TI ADS1292R / Byteflies Sensor Dot):** $335\ \mu\text{W}$ continuous.
- **BLE Radio (Nordic SoftDevice):** $4.8\text{ mA}$ during TX bursts ($15.84\text{ mW}$), $12\ \mu\text{W}$ in connection sleep.

**System-Level Technical Effect of AURA:**
1. **Tier 1 Wake-Gate Duty Cycling:** Quiescent background EEG ($>95\%$ of monitoring time) bypasses the Cortex-M4 entirely, keeping the MCU in $4.95\ \mu\text{W}$ sleep. This reduces average MCU power by $>90\%$, rather than just $18\%$.
2. **Tier 2/3 Early Exit:** When anomalous energy awakens the processor, benign transients exit at Level 1 or 2, returning the core to sleep 35–58% faster.
3. **Tier 4 High Specificity (Suppression of BLE Alarm Radiations):** Every false alarm fires the high-power BLE radio ($15.84\text{ mW}$). By suppressing false alarms from 5.0/hr down to $<0.7/\text{hr}$, AURA eliminates hundreds of high-power radio transmissions per day.
