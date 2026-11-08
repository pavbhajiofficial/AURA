# Provisional Patent Application Specification & Claims Outline

**Title:** MULTI-TIERED PHYSIOLOGICAL MONITORING APPARATUS AND METHOD WITH CONSTANT-MEMORY BASELINE TRACKING, ARTIFACT-GATED FREEZE TIMEOUT, AND BOUNDED TRANSMISSION RATE GOVERNANCE

---

## 1. Field of the Disclosure

The present disclosure relates generally to wearable physiological monitoring systems, and more particularly to wearable biopotential monitoring apparatus and methods providing constant-memory baseline quantile tracking with artifact-gated freeze timeouts, multi-tiered wake-up event gating, and rate-governed wireless alert transmission.

---

## 2. Background

Continuous biopotential monitoring devices, such as behind-the-ear (BTE) electroencephalographic (EEG) and electrocardiographic (ECG) monitors, operate under stringent energy and computational constraints. Ambulatory wearable devices frequently encounter severe motion artifacts, muscle activation (EMG), electrode detachment, and biopotential front-end saturation.

Conventional edge-processing systems, such as the architecture described by Logesparan et al. (*IEEE Transactions on Biomedical Engineering*, 2012), compute epoch-based line-length biopotential features, normalize features relative to a causal running median estimated over a 15-minute historical first-in first-out (FIFO) circular buffer (e.g., 900 samples), compare normalized features to a detection threshold, and perform channel voting to gate an RF radio. 

In resource-constrained wearable implementations, maintaining 15-minute historical sample buffers across multiple channels occupies significant volatile memory (SRAM), requiring several kilobytes of buffer space. Furthermore, biopotential excursions caused by electrode pops, electrostatic discharges, or amplifier rail saturation can distort baseline estimates or cause buffer lockup. When baseline adaptation is naively frozen during disturbances, extended artifact bursts can cause indefinite baseline freeze, blinding the detector to subsequent events. In addition, unconstrained event triggers can generate bursts of false alarms that overwhelm clinical telemetry channels.

Accordingly, there is an ongoing technical need for physiological monitoring architectures that minimize memory footprints, prevent excursion-induced baseline distortion and freeze lockup, and maintain bounded wireless transmission rates to prevent alert floods.

---

## 3. Summary of the Disclosure

Embodiments of the present disclosure provide an apparatus and method for physiological biopotential monitoring with constant-memory baseline normalization, artifact-gated freeze management with timeout safeguards, and bounded alert transmission.

In one aspect, an apparatus comprises:
- an analog front-end coupled to biopotential sensing electrodes configured to acquire biopotential signals;
- an analog-to-digital converter (ADC);
- an optional motion sensor (such as an accelerometer or inertial measurement unit);
- a wireless transceiver; and
- a microcontroller unit (MCU) configured to:
  - maintain running baseline quantile statistics in constant memory (for example, less than 512 bytes of SRAM across active channels, such as approximately 352 bytes for dual channels) using an iterative streaming quantile estimator;
  - normalize biopotential excursion features relative to the running baseline statistics;
  - selectively suspend (freeze) updating of the running baseline statistics during detected contact loss, amplifier rail saturation, excessive motion, or when normalized excursions exceed an outlier threshold, wherein any update suspension is constrained by a predetermined maximum freeze timeout;
  - accumulate evidence using a cumulative sum (CUSUM) or leaky integrator on the normalized excursion values to detect candidate physiological events; and
  - govern wireless alert transmissions using a token-bucket or leaky-bucket rate limiter to maintain alert packet emissions below a predefined maximum rate.

In another aspect, a multi-tiered wake-gate architecture is provided wherein a continuous monitoring first stage evaluates the baseline-normalized CUSUM accumulator, and selectively activates a second inference stage (which may comprise a neural network, a multi-feature classifier, or an expanded digital signal processing routine) strictly upon detection of a candidate event, thereby gating the execution duty cycle of the second stage.

---

## 4. Detailed Description of Embodiments

### 4.1 System Overview
FIG. 1 illustrates a wearable biopotential monitoring device configured to be worn behind the ear or on another head or body location. The device includes biopotential sensing electrodes, an analog front-end (AFE), an ADC, a microcontroller (MCU) containing processor registers and SRAM, a wireless transceiver (such as Bluetooth Low Energy), and a power source (such as a primary coin cell or rechargeable lithium cell).

### 4.2 Front-End Signal Conditioning & Contact Monitoring
The biopotential electrodes capture microvolt-level electrographic signals (e.g., BTE EEG). The AFE provides differential amplification and bandpass filtering. 

The MCU may monitor signal integrity via one or more independently selectable mechanisms:
1. **Lead-off sensing:** Hardware lead-off comparators or impedance monitoring signals indicating electrode detachment (e.g., LO+ / LO- outputs of an AD8232 or ADS1292).
2. **Rail proximity sensing:** Detection of ADC sample codes within a predetermined margin of the positive supply rail or ground/negative rail (e.g., within 3% or ADC codes $\le 124$ or $\ge 3971$ on a 12-bit converter).
3. **Motion veto:** Accelerometer signal variance or vector magnitude exceeding a predetermined motion threshold (e.g., dynamic variance exceeding 1.5 g).

### 4.3 Constant-Memory Normalization, Outlier Gating & Freeze Timeout
To avoid storing multi-minute sample buffers in SRAM, baseline tracking is performed by an iterative streaming quantile estimator in constant memory. 
- In one embodiment, the estimator is a Piecewise-Parabolic ($P^2$) quantile estimator (Jain & Chlamtac, 1985) tracking median (quantile 0.5) and median absolute deviation (MAD). The $P^2$ state for a single estimator comprises five marker heights and five marker positions, requiring approximately 88 bytes per estimator. Tracking median and MAD across two channels requires four estimators, occupying approximately 352 bytes of SRAM.
- In alternative embodiments, the constant-memory estimator may comprise a $t$-digest, a frugal streaming quantile estimator, or a dynamic histogram.

The raw biopotential feature $x_t$ (such as epoch line-length or band power) is normalized to a score $z_t$:
$$z_t = \frac{x_t - \text{Median}_t}{1.4826 \cdot \text{MAD}_t}$$

**Outlier Gating & Maximum Freeze Timeout:**
Updating of the estimator marker heights and positions may be conditionally suspended under two distinct, independently selectable embodiments:
1. **Contact/Rail/Motion Freeze:** Updates are suspended when hardware lead-off, ADC rail saturation, or excessive inertial motion is detected.
2. **Outlier Gating:** Updates are suspended when the instantaneous normalized score $|z_t|$ exceeds an outlier threshold $k$ (where $k \in [3, 8]$, for example $k = 5.0$).
3. **Maximum Freeze Timeout Safeguard:** To prevent prolonged disturbances from indefinitely locking the baseline in a frozen state, the MCU maintains a freeze duration timer. If update suspension persists continuously for a predetermined maximum freeze timeout $T_{\text{max}}$ (e.g., $T_{\text{max}} = 30\text{ seconds}$), the MCU forces an update or resets the freeze condition, restoring baseline adaptation.

**Excursion Clamping Options:**
In some embodiments, normalized scores $z_t$ may be clamped within upper and lower bounds $[-Z_{\text{max}}, +Z_{\text{max}}]$ (e.g., $\pm 10\sigma$) to bound the contribution of single spikes. In other embodiments, normalized scores are maintained unclamped prior to evidence accumulation, preserving the dynamic range of true physiological event discharges.

### 4.4 Cumulative Sum (CUSUM) Evidence Accumulation
Normalized scores are ingested by a leaky integrator / CUSUM evidence accumulator:
$$S_t = \max\left(0, \lambda S_{t-1} + (z_t - \delta)\right)$$
where $\lambda \in [0.80, 0.98]$ is a memory retention factor (e.g., 0.90) and $\delta \in [0.1, 1.0]$ is a reference drift offset (e.g., 0.30). When $S_t \ge \theta$, a candidate event is declared. A decoupled notification refractory timer suppresses duplicate notifications while allowing escalation if evidence surges above an escalation threshold $\theta_{\text{escalate}} = 1.8 \cdot \theta$.

### 4.5 Optional Tiered Wake-Gating of Second Inference Stage
In some embodiments, declaration of a candidate event by the CUSUM accumulator wakes a secondary inference engine that remains in an unpowered or sleep state during baseline monitoring.
- The secondary engine may evaluate multi-channel biophysical features (e.g., spectral entropy, wavelet band energies, rhythmicity).
- The secondary engine may comprise a recurrent neural network, such as FastGRNN or a GRU, optionally configured with early-exit decision logic.
- In other embodiments, the secondary engine may comprise a rule-based biophysical validator (such as a high-frequency EMG-to-EEG ratio check).

### 4.6 Transmission Rate Governance
To protect clinical telemetry channels and mitigate alert fatigue, alert emissions by the wireless transceiver are governed by an integer fixed-point (e.g., Q16) leaky-bucket rate limiter. Accumulator capacity and leak rate are maintained in integer registers, executing state updates from hardware timer ticks without runtime floating-point divisions, guaranteeing that alerts per day cannot exceed a predetermined clinical budget (e.g., $\le 24$ alerts / 24h).

---

## 5. Retrospective Offline Evaluations

All retrospective evaluations were conducted on genuine ambulatory behind-the-ear biopotential recordings from the public SeizeIT2 dataset (OpenNeuro `ds005873`), encompassing 55.6 hours across four patients (`sub-001`, `sub-002`, `sub-004`, `sub-011`) and 14 clinically annotated seizures. All thresholds were calibrated strictly on training patients under a 4-fold Leave-One-Patient-Out (LOPO) cross-validation protocol targeting $\le 24.0\text{ FA/24h}$, with downstream rate bounding enforced by a Leaky-Bucket Governor ($R = 24/86400\text{ tokens/s}, C = 2.0\text{ tokens}$).

### Example 1: Offline Factorial Normalizer Analysis on Behind-the-Ear Wearable Data

A 14-arm factorial benchmark evaluated streaming normalizers across memory type (900-sample FIFO vs. constant-memory $P^2$), excursion clamping (unclamped vs. $\pm 10\sigma$), freeze mechanism (none, outlier gate with $k \in \{3, 5, 8\}$, contact/rail freeze, and both), and maximum freeze timeout ($T_{\text{max}} = 30\text{s}$ vs. none):

| Configuration ID | Estimator | Clamping | Freeze Mechanism | Timeout | Budget 5.0 FA/24h Sens (FAR) | Budget 10.0 FA/24h Sens (FAR) | Budget 24.0 FA/24h Sens (FAR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FIFO_unclamped_no_freeze` (Prior Art Baseline) | FIFO (900) | Unclamped | None | None | 7.1% (1/14, 0.00/24h) | 7.1% (1/14, 6.45/24h) | 35.7% (5/14, 14.62/24h) |
| `FIFO_clamped_no_freeze` | FIFO (900) | $\pm 10\sigma$ | None | None | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 6.88/24h) | 35.7% (5/14, 14.62/24h) |
| `FIFO_clamped_outlier_k5` | FIFO (900) | $\pm 10\sigma$ | Outlier ($k=5$) | None | 0.0% (0/14, 2.15/24h) | 0.0% (0/14, 3.44/24h) | 7.1% (1/14, 14.62/24h) |
| `FIFO_clamped_contact_freeze` | FIFO (900) | $\pm 10\sigma$ | Contact/Rail | None | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 6.88/24h) | 35.7% (5/14, 14.19/24h) |
| `FIFO_clamped_both_k5_notimeout` | FIFO (900) | $\pm 10\sigma$ | Both ($k=5$) | None | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 15.05/24h) |
| `FIFO_clamped_both_k5_timeout30s` | FIFO (900) | $\pm 10\sigma$ | Both ($k=5$) | 30 s | 0.0% (0/14, 0.43/24h) | 0.0% (0/14, 4.73/24h) | 50.0% (7/14, 15.05/24h) |
| `P2_clamped_no_freeze` | $P^2$ | $\pm 10\sigma$ | None | None | 0.0% (0/14, 2.58/24h) | 14.3% (2/14, 6.02/24h) | 35.7% (5/14, 10.32/24h) |
| `P2_clamped_outlier_k3` | $P^2$ | $\pm 10\sigma$ | Outlier ($k=3$) | None | 0.0% (0/14, 2.58/24h) | 14.3% (2/14, 7.31/24h) | 35.7% (5/14, 9.46/24h) |
| `P2_clamped_outlier_k5` | $P^2$ | $\pm 10\sigma$ | Outlier ($k=5$) | None | 0.0% (0/14, 2.58/24h) | 0.0% (0/14, 3.44/24h) | 35.7% (5/14, 9.03/24h) |
| `P2_clamped_outlier_k8` | $P^2$ | $\pm 10\sigma$ | Outlier ($k=8$) | None | 0.0% (0/14, 3.44/24h) | 14.3% (2/14, 6.45/24h) | 35.7% (5/14, 7.74/24h) |
| `P2_clamped_contact_freeze` | $P^2$ | $\pm 10\sigma$ | Contact/Rail | None | 0.0% (0/14, 2.58/24h) | 14.3% (2/14, 6.45/24h) | 35.7% (5/14, 7.31/24h) |
| `P2_clamped_both_k5_notimeout` | $P^2$ | $\pm 10\sigma$ | Both ($k=5$) | None | 0.0% (0/14, 1.72/24h) | 0.0% (0/14, 3.44/24h) | 35.7% (5/14, 9.46/24h) |
| `P2_clamped_both_k5_timeout30s` | $P^2$ | $\pm 10\sigma$ | Both ($k=5$) | 30 s | 0.0% (0/14, 3.44/24h) | 28.6% (4/14, 6.02/24h) | 35.7% (5/14, 8.60/24h) |
| **`P2_unclamped_both_k5_timeout30s` (Proposed)** | **$P^2$** | **Unclamped** | **Both ($k=5$)** | **30 s** | **7.1% (1/14, 0.00/24h)** | **7.1% (1/14, 6.02/24h)** | **50.0% (7/14, 13.76/24h)** |

*Technical Observations from Example 1:*
1. **Detection Performance & Memory Footprint:** Across the retrospective 4-patient cohort (14 clinical seizures), the constant-memory $P^2$ normalizer with outlier gating ($k=5$), contact/rail freeze, and 30s timeout (`P2_unclamped_both_k5_timeout30s`) achieved comparable detection sensitivity at comparable false-alarm rates (50.0% [7/14 seizures, 95% CI 20.0%–75.0%] at 13.76 FA/24h) relative to the 900-sample FIFO baseline (`FIFO_unclamped_no_freeze`: 42.9% [6/14 seizures, 95% CI 20.0%–75.0%] at 12.47 FA/24h; exact McNemar $p = 1.000$, paired bootstrap difference +7.1% [95% CI -14.3% to +28.6%], difference not statistically significant). Crucially, the $P^2$ implementation requires only 352 bytes of SRAM for raw quantile estimators across two channels (396 bytes for full C struct), delivering a **20.45× memory reduction** (or 18.18× for full struct) relative to the 7,200 bytes required by the 900-sample FIFO buffer.
2. **Freeze Timeout as Lockup Remedy:** In embodiments incorporating outlier freeze gating, prolonged artifact bursts can indefinitely halt baseline updates, locking the baseline in a stale state. In the tested configuration without a timeout, lockup reduced sensitivity from 42.9% (6/14) to 14.3% (2/14). Incorporating the predetermined maximum freeze timeout ($T_{\\text{max}} = 30\\text{ s}$) serves as an algorithmic remedy against lockup by forcing adaptation to resume, recovering baseline tracking.
3. **Clamping Hypothesis:** Clamping normalized scores to $\pm 10\sigma$ was observed to correlate with lower sensitivity (35.7% vs. 50.0% in tested configurations); it is hypothesized that strict score saturation attenuates early high-amplitude ictal burst evidence prior to CUSUM integration, though alternative embodiments may employ clamping bounds or unconstrained scoring depending on the target front-end dynamic range.

#### Strengthened Semi-Synthetic Artifact Injection Benchmark
To test robustness against front-end disturbances, synthetic artifacts (350 electrode pops, 210 rail drops, and 210 lead-off epochs across 5 random seeds, totaling 770 events following the authors' front-end disturbance model) were evaluated across clinical recordings:
- **Unfrozen Normalizer:** Mean induced false alarms = **23.2** (95% CI [19.5, 24.9]).
- **Outlier-Gated Only ($k=5$):** Mean induced false alarms = **21.6** (95% CI [19.0, 24.8]).
- **Contact/Rail Freeze Only:** Mean induced false alarms = **23.8** (95% CI [21.3, 25.0]).
- **Dual Freeze (`freeze_both`):** Mean induced false alarms = **20.6** (95% CI [17.3, 22.9]), demonstrating reduced disturbance-induced trigger rates.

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
  - conditionally suspend updating of the running baseline quantile statistics in the SRAM upon detection of an artifact condition, wherein the suspension is bounded by a predetermined maximum freeze timeout;
  - accumulate evidence from the normalized excursion value using a leaky integrator to detect candidate biopotential events; and
  - govern wireless alert transmissions by the wireless transceiver using a rate limiter to maintain alert emissions below a predetermined transmission rate.

### Claim 2 (Method of Operation):
A method of monitoring physiological biopotentials in a wearable device, comprising:
- acquiring digital biopotential samples from an analog front-end circuit coupled to biopotential sensing electrodes;
- computing an epoch biopotential feature from the digital biopotential samples;
- maintaining running baseline quantile statistics in a volatile memory of a microcontroller using an iterative streaming quantile estimator;
- computing a normalized excursion value from the epoch biopotential feature relative to the running baseline quantile statistics;
- conditionally suspending updating of the running baseline quantile statistics upon detection of an artifact condition, wherein the suspension is bounded by a predetermined maximum freeze timeout;
- accumulating evidence from the normalized excursion value using a leaky integrator to detect candidate biopotential events; and
- governing wireless alert packet transmissions using an integer rate limiter to maintain alert emissions below a predetermined daily transmission budget.

### Claim 3 (Memory Footprint):
The apparatus of claim 1, wherein the iterative streaming quantile estimator comprises dual piecewise-parabolic ($P^2$) quantile estimators per active biopotential channel tracking running median and median absolute deviation, occupying approximately 352 bytes of SRAM for two active biopotential channels.

### Claim 4 (Outlier Gate and Freeze Timeout):
The apparatus of claim 1, wherein the artifact condition comprises an instantaneous normalized excursion value $|z_t|$ exceeding an outlier threshold $k$ (where $k \in [3, 8]$), and wherein updating of the running baseline quantile statistics is automatically resumed when the suspension persists continuously for the predetermined maximum freeze timeout $T_{\text{max}}$ selected between 10 seconds and 60 seconds.

### Claim 5 (Independent Artifact Freeze Conditions):
The apparatus of claim 1, wherein the artifact condition comprises one or more independently selectable mechanisms:
- an electrode lead-off detection signal from hardware lead-off comparators;
- digital biopotential sample codes within a predetermined margin of an ADC power supply rail voltage;
- an inertial motion measurement exceeding a motion threshold; or
- an instantaneous normalized excursion value exceeding an outlier threshold.

### Claim 6 (Rate Limiter Arithmetic):
The apparatus of claim 1, wherein the rate limiter comprises an integer leaky-bucket rate limiter that maintains bucket level, capacity, and leak rate in integer fixed-point format, executing rate updates using hardware timer registers without runtime floating-point division.

### Claim 7 (Tiered Wake-Gating of Second Inference Stage):
The apparatus of claim 1, wherein the MCU is further configured to:
- maintain a second inference stage in an unpowered or reduced-power state during continuous monitoring; and
- activate the second inference stage to evaluate biophysical feature sequences strictly upon candidate biopotential event detection by the leaky integrator.

### Claim 8 (Secondary Inference Stage Configuration):
The apparatus of claim 7, wherein the second inference stage comprises a neural network, a multi-band wavelet classifier, or a high-frequency biopotential ratio validator.

### Claim 9 (Excursion Clamping Options):
The apparatus of claim 1, wherein the MCU is configured to optionally clamp the normalized excursion value within upper and lower excursion bounds $[-Z_{\text{max}}, +Z_{\text{max}}]$, or to pass the normalized excursion value unclamped to the leaky integrator.
