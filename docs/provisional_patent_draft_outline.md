# Provisional Patent Application Specification & Claims Outline

**Title:** MULTI-TIERED PHYSIOLOGICAL MONITORING APPARATUS AND METHOD WITH CONSTANT-MEMORY BASELINE TRACKING, ARTIFACT-GATED FREEZE OPTIONS, AND BOUNDED TRANSMISSION RATE GOVERNANCE

---

## 1. Field of the Disclosure

The present disclosure relates generally to wearable physiological monitoring systems, and more particularly to wearable biopotential monitoring apparatus and methods providing constant-memory baseline quantile tracking with optional artifact-gated freeze timeouts, multi-tiered wake-up event gating, and rate-governed wireless alert transmission.

---

## 2. Background

Continuous biopotential monitoring devices, such as behind-the-ear (BTE) electroencephalographic (EEG) and electrocardiographic (ECG) monitors, operate under stringent energy and computational constraints. Ambulatory wearable devices frequently encounter motion artifacts, muscle activation (EMG), electrode detachment, and biopotential front-end saturation.

Conventional edge-processing systems, such as the architecture described by Logesparan et al. (*IEEE Transactions on Biomedical Engineering*, 2012), compute epoch-based line-length biopotential features, normalize features relative to a causal running median estimated over a 15-minute historical first-in first-out (FIFO) circular buffer (e.g., 900 samples), compare normalized features to a detection threshold, and perform channel voting to gate an RF radio.

In resource-constrained wearable implementations, maintaining 15-minute historical sample buffers across multiple channels occupies significant volatile memory (SRAM), requiring several kilobytes of buffer space (e.g., 7,200 bytes for dual-channel 900-sample 32-bit float circular buffers). Conversely, embodiments that conditionally suspend baseline updates during excursions risk indefinite lockup if disturbances persist. In addition, unconstrained event triggers can generate bursts of alerts that overwhelm clinical telemetry channels.

Accordingly, there is an ongoing technical need for physiological monitoring architectures that reduce volatile SRAM footprints for streaming baseline normalization and maintain bounded wireless transmission rates to prevent alert floods.

---

## 3. Summary of the Disclosure

Embodiments of the present disclosure provide an apparatus and method for physiological biopotential monitoring with constant-memory baseline normalization, optional artifact-gated freeze management, and bounded alert transmission.

In one aspect, an apparatus comprises:
- an analog front-end coupled to biopotential sensing electrodes configured to acquire biopotential signals;
- an analog-to-digital converter (ADC);
- an optional motion sensor (such as an accelerometer or inertial measurement unit);
- a wireless transceiver; and
- a microcontroller unit (MCU) configured to:
  - maintain running baseline quantile statistics in constant volatile memory (less than 512 bytes of SRAM across active channels; for example, 396 bytes for a full dual-channel streaming normalizer state structure, or 368 bytes for four dual-channel $P^2$ quantile estimator instances) using an iterative streaming quantile estimator;
  - normalize biopotential excursion features relative to the running baseline statistics;
  - conditionally suspend (freeze) updating of the running baseline statistics during detected contact loss, amplifier rail saturation, excessive motion, or when normalized excursions exceed an outlier threshold, wherein such suspension may be constrained by a predetermined maximum freeze timeout;
  - accumulate evidence using a cumulative sum (CUSUM) or leaky integrator on the normalized excursion values to detect candidate physiological events; and
  - govern wireless alert transmissions using a token-bucket or leaky-bucket rate limiter to maintain alert packet emissions below a predefined maximum rate.

In another aspect, a multi-tiered wake-gate architecture may be provided wherein a continuous monitoring first stage evaluates the baseline-normalized CUSUM accumulator, and may selectively activate a second inference stage (which may comprise a neural network, a multi-feature classifier, or an expanded digital signal processing routine) upon detection of a candidate event, thereby gating the execution duty cycle of the second stage.

---

## 4. Detailed Description of Embodiments

### 4.1 System Overview
FIG. 1 illustrates a wearable biopotential monitoring device configured to be worn behind the ear or on another head or body location. The device includes biopotential sensing electrodes, an analog front-end (AFE), an ADC, a microcontroller (MCU) containing processor registers and SRAM, a wireless transceiver (such as Bluetooth Low Energy), and a power source (such as a primary coin cell or rechargeable lithium cell).

### 4.2 Front-End Signal Conditioning & Contact Monitoring
The biopotential electrodes capture microvolt-level electrographic signals (e.g., BTE EEG). The AFE provides differential amplification and bandpass filtering.

The MCU may monitor signal integrity via one or more independently selectable mechanisms:
1. **Lead-off sensing:** Hardware lead-off comparators or impedance monitoring signals indicating electrode detachment (e.g., `LO+` / `LO-` outputs of an AD8232 or ADS1292).
2. **Rail proximity sensing:** Detection of ADC sample codes within a predetermined margin of the positive supply rail or ground/negative rail (e.g., within 3% or ADC codes $\le 124$ or $\ge 3971$ on a 12-bit converter).
3. **Motion veto:** Accelerometer signal variance or vector magnitude exceeding a predetermined motion threshold (e.g., dynamic variance exceeding 1.5 g).

### 4.3 Constant-Memory Normalization, Optional Freeze Gating & Clamping Embodiments
To reduce volatile SRAM usage relative to multi-minute circular sample buffers, baseline tracking is performed by an iterative streaming quantile estimator in constant memory.
- In one embodiment, the estimator is a Piecewise-Parabolic ($P^2$) quantile estimator (Jain & Chlamtac, 1985) tracking running median (quantile 0.5) and median absolute deviation (MAD). Derived directly from the C firmware definitions (`firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h` and compiled ARM Cortex-M4F ELF linker symbols), a single `P2Estimator` occupies **92 bytes** (`0x5c`), four estimators (Median and MAD across two channels) occupy **368 bytes**, and the complete `StreamingNormalizer` state structure (`g_normalizer_state`, including warm-up counters, clamping parameters, outlier gate threshold, and freeze-timeout state) occupies **396 bytes** (`0x18c`), representing an **18.18× reduction** in volatile SRAM compared to the **7,200 bytes** required by a 900-sample dual-channel 32-bit FIFO buffer (or **19.57×** across the four estimators alone).
- Analytically modeled Cortex-M4F execution cost per dual-channel normalization step is **168 cycles** analytically estimated for $P^2$ versus **1,820 cycles** analytically estimated for FIFO circular insertion and sorting (instruction-set estimates, not physical silicon bench measurements).
- In alternative embodiments, the constant-memory estimator may comprise a $t$-digest, a frugal streaming quantile estimator, or a dynamic histogram.

During a safe startup guard interval (e.g., initial 60 windows or until initial five-marker $P^2$ initialization completes), the normalizer may emit zeroed scores to prevent small-sample MAD denominator instability. Thereafter, each raw biopotential feature $x_t$ (such as epoch line-length) is normalized relative to the stabilized MAD floor ($\text{MAD}_{\text{eff}} = \max(1.0, 1.4826 \cdot \text{MAD}_t)$) to compute a score $z_t$:
$$z_t = \frac{x_t - \text{Median}_t}{\text{MAD}_{\text{eff}}}$$

**Optional Freeze & Clamping Embodiments:**
- **Contact/Rail/Motion Freeze:** Updating of the estimator marker heights and positions may be conditionally suspended when hardware lead-off, ADC rail saturation, or excessive inertial motion is detected.
- **Outlier Gating:** Updating may be conditionally suspended when the instantaneous normalized score $|z_t|$ exceeds an outlier threshold $k$ (e.g., $k \in [3, 8]$, such as $k = 5.0$).
- **Maximum Freeze Timeout Safeguard:** To avoid indefinite freeze lockup during prolonged disturbances, update suspension may be bounded by a predetermined maximum freeze timeout $T_{\text{max}}$ (e.g., $T_{\text{max}} = 30\text{ seconds}$), after which updating is forced to resume.
- **Excursion Clamping Options:** Normalized scores $z_t$ may be passed unclamped to downstream evidence accumulation, may be constrained by a wide safety saturation limit (e.g., $[-100\sigma, +100\sigma]$), or may be tightly clamped (e.g., $[-10\sigma, +10\sigma]$).

### 4.4 Cumulative Sum (CUSUM) Evidence Accumulation
Normalized scores may be ingested by a leaky integrator / CUSUM evidence accumulator:
$$S_t = \max\left(0, \lambda S_{t-1} + (z_t - \delta)\right)$$
where $\lambda \in [0.80, 0.98]$ is a memory retention factor (e.g., 0.90) and $\delta \in [0.1, 1.0]$ is a reference drift offset (e.g., 0.30). When $S_t \ge \theta$, a candidate event is declared. A decoupled notification refractory timer suppresses duplicate notifications while allowing escalation if evidence exceeds an escalation threshold $\theta_{\text{escalate}} = 1.8 \cdot \theta$ after a minimum inter-notification interval (e.g., 15 s).

### 4.5 Optional Tiered Wake-Gating of Second Inference Stage
In some embodiments, declaration of a candidate event by the CUSUM accumulator may wake a secondary inference engine that remains in an unpowered or sleep state during baseline monitoring.
- The secondary engine may evaluate multi-channel biophysical features (e.g., spectral entropy, wavelet band energies, rhythmicity).
- The secondary engine may comprise a recurrent neural network, such as FastGRNN or a GRU, or a rule-based biophysical validator.

### 4.6 Transmission Rate Governance
To bound wireless alert emissions, alerts emitted by the wireless transceiver may be governed by an integer fixed-point (e.g., Q16) leaky-bucket rate limiter. Accumulator capacity and leak rate may be maintained in integer registers, executing state updates from hardware timer ticks without runtime floating-point division, bounding alerts per day below a configured budget (e.g., $\le 24$ alerts / 24h).

---

## 5. Retrospective Offline Evaluations

All retrospective evaluations were conducted on genuine ambulatory behind-the-ear biopotential recordings from the public SeizeIT2 dataset (OpenNeuro `ds005873`), encompassing 55.57–55.82 hours across four patients (`sub-001`, `sub-002`, `sub-004`, `sub-011`) and 14 clinically annotated seizures. Under the pre-registered v2 evaluation protocol (`configs/pre_registered_factorial_config_v2.json`, harness git commit `35a0ffac1f9fb8c4322849318b7f86747bfaf46c`; results JSON `optimization/tier0_factorial_ablation_results.json`), thresholds were selected strictly on training patients under 4-fold Leave-One-Patient-Out (LOPO) cross-validation at each fixed target false-alarm ceiling (`5.0`, `10.0`, and `24.0` FA/24h) with matching Leaky-Bucket Governor rate bounding ($R = B/86400\text{ tokens/s}, C = 2.0\text{ tokens}$).

### Example 1: Pre-Registered 15-Arm Factorial Normalizer Analysis (`commit 35a0ffa`)

The aligned constant-memory $P^2$ and FIFO normalizers (incorporating continuous $\text{MAD}_{\text{floor}} = 1.0$, 60 s safe startup guard, and sorted pre-initialization medians) were evaluated across 15 pre-registered configurations, including both the designated baseline (`FIFO_unclamped_no_freeze`), the pre-registered proposed arm (`P2_unclamped_both_k5_timeout30s`), and an added wide-safety-clamp arm (`P2_clamp100_both_k5_timeout30s`, $\pm 100\sigma$):

| Configuration ID | Estimator | Clamping | Freeze Mechanism | Timeout | Budget 5.0 FA/24h Sens (FAR) | Budget 10.0 FA/24h Sens (FAR) | Budget 24.0 FA/24h Sens (FAR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIFO_unclamped_no_freeze` (Designated Baseline) | FIFO (900) | Unclamped | None | None | 7.1% (1/14, 2.58/24h) | 7.1% (1/14, 5.59/24h) | 7.1% (1/14, 7.31/24h) |
| `FIFO_clamped_no_freeze` | FIFO (900) | $\pm 10\sigma$ | None | None | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 3.01/24h) | 35.7% (5/14, 14.62/24h) |
| `FIFO_clamped_outlier_k5` | FIFO (900) | $\pm 10\sigma$ | Outlier ($k=5$) | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.87/24h) | 14.3% (2/14, 13.76/24h) |
| `FIFO_clamped_contact_freeze` | FIFO (900) | $\pm 10\sigma$ | Contact/Rail | None | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 3.01/24h) | 35.7% (5/14, 15.05/24h) |
| `FIFO_clamped_both_k5_notimeout` | FIFO (900) | $\pm 10\sigma$ | Both ($k=5$) | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.01/24h) | 14.3% (2/14, 13.76/24h) |
| `FIFO_clamped_both_k5_timeout30s` *(Exploratory best @ 24)* | FIFO (900) | $\pm 10\sigma$ | Both ($k=5$) | 30 s | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 5.59/24h) | **50.0% (7/14, 15.05/24h)** |
| `P2_clamped_no_freeze` | $P^2$ | $\pm 10\sigma$ | None | None | 0.0% (0/14, 2.58/24h) | 21.4% (3/14, 4.30/24h) | 35.7% (5/14, 6.88/24h) |
| `P2_clamped_outlier_k3` | $P^2$ | $\pm 10\sigma$ | Outlier ($k=3$) | None | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 5.16/24h) | 35.7% (5/14, 11.18/24h) |
| `P2_clamped_outlier_k5` | $P^2$ | $\pm 10\sigma$ | Outlier ($k=5$) | None | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 3.44/24h) | 35.7% (5/14, 9.46/24h) |
| `P2_clamped_outlier_k8` | $P^2$ | $\pm 10\sigma$ | Outlier ($k=8$) | None | 0.0% (0/14, 2.15/24h) | 0.0% (0/14, 3.44/24h) | 21.4% (3/14, 10.75/24h) |
| `P2_clamped_contact_freeze` | $P^2$ | $\pm 10\sigma$ | Contact/Rail | None | 0.0% (0/14, 2.15/24h) | 21.4% (3/14, 4.73/24h) | 35.7% (5/14, 5.16/24h) |
| `P2_clamped_both_k5_notimeout` | $P^2$ | $\pm 10\sigma$ | Both ($k=5$) | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.87/24h) | 35.7% (5/14, 10.32/24h) |
| `P2_clamped_both_k5_timeout30s` *(Exploratory best @ 10)* | $P^2$ | $\pm 10\sigma$ | Both ($k=5$) | 30 s | 0.0% (0/14, 3.44/24h) | **28.6% (4/14, 6.45/24h)** | 35.7% (5/14, 9.46/24h) |
| `P2_clamp100_both_k5_timeout30s` | $P^2$ | $\pm 100\sigma$ | Both ($k=5$) | 30 s | 7.1% (1/14, 3.44/24h) | 28.6% (4/14, 7.31/24h) | 42.9% (6/14, 10.32/24h) |
| **`P2_unclamped_both_k5_timeout30s` (Proposed)** | **$P^2$** | **Unclamped** | **Both ($k=5$)** | **30 s** | **7.1% (1/14, 3.44/24h)** | **28.6% (4/14, 7.31/24h)** | **42.9% (6/14, 10.32/24h)** |

*Technical Observations from Example 1 (`commit 35a0ffa`):*
1. **Primary Comparison & Supported Technical Effect (Volatile State Memory Reduction):**
   Across all three fixed clinical budgets on the 4-patient cohort (14 seizures), the pre-registered proposed $P^2$ arm (`P2_unclamped_both_k5_timeout30s`) achieved **comparable** detection sensitivity relative to the designated 900-sample FIFO baseline (`FIFO_unclamped_no_freeze`), with paired differences that were **not statistically significant**:
   - **5.0 FA/24h Budget:** Proposed = 7.1% (1/14, 95% CI [0.0%, 23.1%]) at 3.44 FA/24h vs. Baseline = 7.1% (1/14, 95% CI [0.0%, 23.1%]) at 2.58 FA/24h; paired sensitivity difference **+0.00%** (95% CI [0.00%, 0.00%], exact McNemar $p = 1.0000$).
   - **10.0 FA/24h Budget:** Proposed = 28.6% (4/14, 95% CI [0.0%, 36.0%]) at 7.31 FA/24h vs. Baseline = 7.1% (1/14, 95% CI [0.0%, 23.1%]) at 5.59 FA/24h; paired sensitivity difference **+17.38%** (95% CI [0.00%, 36.00%], exact McNemar $p = 0.2500$).
   - **24.0 FA/24h Budget:** Proposed = 42.9% (6/14, 95% CI [0.0%, 60.0%]) at 10.32 FA/24h vs. Baseline = 7.1% (1/14, 95% CI [0.0%, 23.1%]) at 7.31 FA/24h; paired sensitivity difference **+28.97%** (95% CI [0.00%, 60.00%], exact McNemar $p = 0.0625$).
   - *(Note: Post-hoc inspection of alternative best-performing arms per budget — `FIFO_unclamped_no_freeze` at 5.0 FA/24h [7.1%, 2.58/24h], `P2_clamped_both_k5_timeout30s` at 10.0 FA/24h [28.6%, 6.45/24h], and `FIFO_clamped_both_k5_timeout30s` at 24.0 FA/24h [50.0%, 15.05/24h, McNemar $p = 0.0312$ vs unclamped FIFO] — is strictly exploratory and not pre-registered.)*
   - The established technical effect of the $P^2$ architecture is **reduced volatile SRAM state memory** (struct-derived: **396 bytes** for the full `StreamingNormalizer` structure and **368 bytes** for four `P2Estimator` instances vs. **7,200 bytes** for a 900-sample dual-channel FIFO buffer, an **18.18×** full-struct memory reduction), alongside an analytically estimated **168 cycles/step** versus **1,820 cycles/step** for FIFO circular sorting on Cortex-M4F (analytical instruction-set model estimates, not physical bench measurements).
2. **Wide Safety Clamp ($\pm 100\sigma$) vs. Unclamped Operation:** With the safe startup guard and continuous $\text{MAD}_{\text{floor}} = 1.0$ active, the wide safety clamp arm (`P2_clamp100_both_k5_timeout30s`) produced identical sensitivity and achieved FAR across all three budgets (`7.1%` @ 3.44/24h, `28.6%` @ 7.31/24h, `42.9%` @ 10.32/24h) as the unclamped arm (`max z = 228.21`, only `9` windows exceeding $100\sigma$ across 400,128 epochs), while tightening the clamp to $\pm 10\sigma$ yielded `35.7%` (5/14) at 9.46 FA/24h under the 24.0 FA/24h budget.
3. **Freeze & Timeout Variability:** In the 15-arm evaluation, effect sizes for freeze gating and timeouts varied across estimator configurations and operating budgets without establishing a consistent sensitivity improvement across all arms. Accordingly, outlier gating, contact/rail freeze, freeze timeout, and clamping options are disclosed herein as selectable design embodiments.

#### Strengthened Semi-Synthetic Artifact Injection Benchmark (`commit 35a0ffa`)
To evaluate baseline freeze behavior under synthetic front-end disturbances using the proposed arm's mean calibrated 24 FA/24h threshold ($\theta = 135.99$), 770 multi-window events outlasting the 6-window persistence floor (350 electrode pops of 7 windows, 210 rail drops of 7 windows with 100.0% satisfying 12-bit rail proximity `min_adc <= 124`, and 210 lead-off epochs of 15 windows across 5 random seeds) were injected into clinical recordings:
- **Unfrozen Normalizer:** Total artifact-induced mean FAs = **39.2** (95% CI [36.1, 42.7]; per-type means: pop 13.4 [10.1, 17.8], rail drop 6.2 [2.4, 9.7], lead-off 19.6 [14.5, 22.9]; freeze engagement 0.0%).
- **Outlier Gate Only ($k=5$):** Freeze engaged on **88.6%** of pops, **86.7%** of rail drops, and **88.6%** of lead-off epochs. Total induced mean FAs = **36.4** (95% CI [34.1, 38.9]; pop 17.8 [17.0, 18.9], rail drop 8.0 [6.1, 9.9], lead-off 10.6 [8.2, 12.9]) — **no detectable reduction** vs. unfrozen (36.4 vs. 39.2, overlapping CIs [34.1, 38.9] vs. [36.1, 42.7]).
- **Contact/Rail Freeze Only:** Freeze engaged on **3.7%** of pops, **100.0%** of rail drops, and **100.0%** of lead-off epochs. Total induced mean FAs = **39.8** (95% CI [36.4, 42.7]; pop 15.2 [11.3, 17.9], rail drop 6.2 [2.4, 8.8], lead-off 18.4 [13.4, 22.0]) — **no detectable reduction** vs. unfrozen (39.8 vs. 39.2, overlapping CIs [36.4, 42.7] vs. [36.1, 42.7]).
- **Dual Freeze (`freeze_both`, 30 s timeout):** Freeze engaged on **89.1%** of pops, **100.0%** of rail drops, and **100.0%** of lead-off epochs. Total induced mean FAs = **36.0** (95% CI [34.0, 38.8]; pop 17.6 [15.1, 19.9], rail drop 6.8 [5.1, 8.9], lead-off 11.6 [10.0, 13.9]) — **no detectable reduction** vs. unfrozen (36.0 vs. 39.2, overlapping CIs [34.0, 38.8] vs. [36.1, 42.7]). Freezing baseline adaptation alone preserves background statistics after transient events, but does not suppress elevated score emission during an active sustained burst without downstream alarm gating.

### Example 2: Retrospective Analysis of Real Artifact Recovery
Recovery dynamics were analyzed on clinically annotated artifact segments (impaired biopotential/movement bursts of 5 to 9 seconds duration in `sub-011`). In both FIFO and $P^2$ estimators, running median baseline estimates returned to within 1.0 $\sigma$ of pre-artifact baseline immediately (0.0 s post-artifact latency) following short transient bursts, confirming that brief isolated artifacts do not permanently displace median quantile estimates.

---

## 6. Alternative Embodiments & Variations

- **Sensing Locations:** While behind-the-ear biopotential sensing is described, the apparatus may be configured for forehead, sub-scalp, chest, or limb placement.
- **Biopotential Modalities:** The apparatus may process electroencephalographic (EEG), electrocardiographic (ECG), electromyographic (EMG), or electrooculographic (EOG) signals.
- **Quantile Estimators:** In place of the $P^2$ algorithm, running baseline tracking may be performed by $t$-digest, frugal streaming quantile estimators, or piecewise linear quantile estimators.
- **Microcontrollers:** Implementations may utilize ARM Cortex-M0+, Cortex-M4F, Cortex-M33, or RISC-V microcontrollers.
- **Front-End Circuitry:** Analog biopotential conditioning may be performed by integrated biopotential front-ends (e.g., AD8232, ADS1292, ADS1299, MAX30001) or discrete operational amplifier / instrumentation amplifier configurations.

---

## 7. Preliminary Claims

### Claim 1 (Apparatus):
A wearable biopotential monitoring apparatus comprising:
- an analog front-end circuit coupled to one or more biopotential sensing electrodes configured to capture biopotential signals;
- an analog-to-digital converter (ADC) operatively coupled to the analog front-end circuit to generate digital biopotential samples;
- a wireless transceiver; and
- a microcontroller unit (MCU) comprising a processor and volatile memory (SRAM), the MCU operatively coupled to the ADC and the wireless transceiver, wherein the MCU is configured to:
  - compute an epoch biopotential feature from the digital biopotential samples;
  - maintain running baseline quantile statistics of the epoch biopotential feature in the SRAM using an iterative streaming quantile estimator occupying less than 512 bytes of SRAM;
  - compute a normalized excursion value from the epoch biopotential feature relative to the running baseline quantile statistics;
  - conditionally suspend updating of the running baseline quantile statistics in the SRAM upon detection of an artifact condition, wherein such suspension may be bounded by a predetermined maximum freeze timeout;
  - accumulate evidence from the normalized excursion value using a leaky integrator to detect candidate biopotential events; and
  - govern wireless alert transmissions by the wireless transceiver using a rate limiter to maintain alert emissions below a predetermined transmission rate.

### Claim 2 (Method of Operation):
A method of monitoring physiological biopotentials in a wearable device, comprising:
- acquiring digital biopotential samples from an analog front-end circuit coupled to biopotential sensing electrodes;
- computing an epoch biopotential feature from the digital biopotential samples;
- maintaining running baseline quantile statistics in a volatile memory of a microcontroller using an iterative streaming quantile estimator occupying less than 512 bytes of SRAM;
- computing a normalized excursion value from the epoch biopotential feature relative to the running baseline quantile statistics;
- conditionally suspending updating of the running baseline quantile statistics upon detection of an artifact condition, wherein such suspension may be bounded by a predetermined maximum freeze timeout;
- accumulating evidence from the normalized excursion value using a leaky integrator to detect candidate biopotential events; and
- governing wireless alert packet transmissions using an integer rate limiter to maintain alert emissions below a predetermined daily transmission budget.

### Claim 3 (Memory Footprint):
The apparatus of claim 1, wherein the iterative streaming quantile estimator comprises dual piecewise-parabolic ($P^2$) quantile estimators per active biopotential channel tracking running median and median absolute deviation, occupying **less than 512 bytes** of SRAM for two active biopotential channels (for example, **396 bytes** for the complete dual-channel streaming normalizer state structure).

### Claim 4 (Optional Outlier Gate and Freeze Timeout):
The apparatus of claim 1, wherein the artifact condition may comprise an instantaneous normalized excursion value $|z_t|$ exceeding an outlier threshold $k$ (for example, $k \in [3, 8]$), and wherein updating of the running baseline quantile statistics may be automatically resumed when suspension persists for the predetermined maximum freeze timeout $T_{\text{max}}$ (for example, between 10 seconds and 60 seconds).

### Claim 5 (Selectable Artifact Freeze Conditions):
The apparatus of claim 1, wherein the artifact condition may comprise one or more independently selectable mechanisms:
- an electrode lead-off detection signal from hardware lead-off comparators;
- digital biopotential sample codes within a predetermined margin of an ADC power supply rail voltage;
- an inertial motion sensor indication exceeding a motion threshold; or
- an instantaneous normalized excursion value exceeding an outlier threshold.

### Claim 6 (Rate Limiter Arithmetic):
The apparatus of claim 1, wherein the rate limiter comprises an integer leaky-bucket rate limiter that maintains bucket level, capacity, and leak rate in integer fixed-point format, executing rate updates using hardware timer registers without runtime floating-point division.

### Claim 7 (Tiered Wake-Gating of Second Inference Stage):
The apparatus of claim 1, wherein the MCU may be further configured to:
- maintain a second inference stage in an unpowered or reduced-power state during continuous monitoring; and
- activate the second inference stage to evaluate biophysical feature sequences upon candidate biopotential event detection by the leaky integrator.

### Claim 8 (Secondary Inference Stage Configuration):
The apparatus of claim 7, wherein the second inference stage may comprise a neural network, a multi-band wavelet classifier, or a high-frequency biopotential ratio validator.

### Claim 9 (Excursion Clamping Options):
The apparatus of claim 1, wherein the MCU may be configured to clamp the normalized excursion value within upper and lower excursion bounds (such as $[-10\sigma, +10\sigma]$ or $[-100\sigma, +100\sigma]$), or to pass the normalized excursion value unclamped to the leaky integrator.
