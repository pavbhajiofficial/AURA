"""
optimization/streaming_calibration.py

Constant-Memory Streaming Robust Calibration & Electrode-Contact-Aware State Machine
Target: Nordic nRF52840 (ARM Cortex-M4F) + Analog Devices AD8232 Biopotential Front End.

Technical Architectural Subsystems:
1. Constant-Memory Streaming Quantile Estimator (P^2 Algorithm, Jain & Chlamtac 1985):
   - Replaces 15-minute historical FIFO buffer (900 windows * scalar * 4 bytes = 3,600 bytes)
     with an O(1) state of 5 marker heights and positions (~40 bytes per channel).
   - Dynamically tracks running Median and Median Absolute Deviation (MAD).
2. Hardware Electrode-Contact State Machine:
   - Senses AD8232 LO+ / LO- lead-off GPIOs and 12-bit SAADC rail saturation proximity.
   - Freezes baseline adaptation and suppresses alarms during electrode detachment or rail saturation.
   - Note on FR (Fast Restore) pin: The FR pin is pin 15 on the 20-lead LFCSP IC package.
     Standard 6-pin breakout boards do not expose FR; FR pulsing is supported when
     custom hardware routes pin 15 to an MCU GPIO.
"""

import numpy as np


class P2QuantileEstimator:
    """
    Piecewise-Parabolic (P^2) dynamic quantile estimator (Jain & Chlamtac 1985).
    Tracks quantile 'p' (e.g. 0.5 for median) using 5 markers in O(1) constant memory.
    Total state footprint: 5 float32 marker heights + 5 int32 marker positions = 40 bytes.
    """
    def __init__(self, p=0.5):
        self.p = float(p)
        self.q = [0.0] * 5          # Marker heights
        self.n = [0] * 5            # Marker positions
        self.n_prime = [0.0] * 5    # Desired marker positions
        self.dn_prime = [0.0] * 5   # Desired position increments
        self.count = 0
        self.initialized = False

    def update(self, x):
        """Streams a single observation x into the O(1) estimator."""
        if self.count < 5:
            self.q[self.count] = float(x)
            self.count += 1
            if self.count == 5:
                # Sort initial 5 observations
                self.q.sort()
                for i in range(5):
                    self.n[i] = i + 1
                self.n_prime[0] = 1.0
                self.n_prime[1] = 1.0 + 2.0 * self.p
                self.n_prime[2] = 1.0 + 4.0 * self.p
                self.n_prime[3] = 3.0 + 2.0 * self.p
                self.n_prime[4] = 5.0

                self.dn_prime[0] = 0.0
                self.dn_prime[1] = self.p / 2.0
                self.dn_prime[2] = self.p
                self.dn_prime[3] = (1.0 + self.p) / 2.0
                self.dn_prime[4] = 1.0
                self.initialized = True
            return self.q[self.count - 1]

        # 1. Find cell k such that q[k] <= x < q[k+1]
        if x < self.q[0]:
            self.q[0] = float(x)
            k = 0
        elif x >= self.q[4]:
            self.q[4] = float(x)
            k = 3
        else:
            k = 0
            for i in range(4):
                if self.q[i] <= x < self.q[i + 1]:
                    k = i
                    break

        # 2. Increment positions of markers k+1 through 4
        for i in range(k + 1, 5):
            self.n[i] += 1

        # 3. Update desired positions
        for i in range(5):
            self.n_prime[i] += self.dn_prime[i]

        # 4. Adjust heights of markers 1, 2, 3 if necessary
        for i in range(1, 4):
            d = self.n_prime[i] - self.n[i]
            if (d >= 1.0 and (self.n[i + 1] - self.n[i]) > 1) or (d <= -1.0 and (self.n[i - 1] - self.n[i]) < -1):
                step = 1 if d > 0 else -1
                # Try parabolic formula
                q_adj = self._parabolic(i, step)
                if self.q[i - 1] < q_adj < self.q[i + 1]:
                    self.q[i] = q_adj
                else:
                    # Fallback to linear formula
                    self.q[i] = self._linear(i, step)
                self.n[i] += step

        self.count += 1
        return self.q[2]

    def _parabolic(self, i, step):
        d = float(step)
        n0, n1, n2 = float(self.n[i - 1]), float(self.n[i]), float(self.n[i + 1])
        q0, q1, q2 = self.q[i - 1], self.q[i], self.q[i + 1]
        term1 = d / (n2 - n0)
        term2 = (n1 - n0 + d) * (q2 - q1) / (n2 - n1)
        term3 = (n2 - n1 - d) * (q1 - q0) / (n1 - n0)
        return q1 + term1 * (term2 + term3)

    def _linear(self, i, step):
        d = float(step)
        q_target = self.q[i + step]
        return self.q[i] + d * (q_target - self.q[i]) / float(self.n[i + step] - self.n[i])

    def get_estimate(self):
        if not self.initialized:
            if self.count == 0:
                return 0.0
            sorted_q = sorted(self.q[:self.count])
            return sorted_q[self.count // 2]
        return self.q[2]


class StreamingRobustNormalizer:
    """
    Constant-memory streaming normalizer that tracks running Median and MAD
    using dual P^2 quantile estimators per feature stream.
    Total RAM footprint per feature: ~80 bytes.
    Replaces 900-window (3.6 KB per feature) historical buffer with 0(1) storage.
    """
    def __init__(self, num_features=1, warmup_windows=60, mad_multiplier=1.4826, mad_floor=1.0):
        self.num_features = num_features
        self.warmup_windows = warmup_windows
        self.mad_multiplier = mad_multiplier
        self.mad_floor = float(mad_floor)
        self.med_estimators = [P2QuantileEstimator(p=0.5) for _ in range(num_features)]
        self.mad_estimators = [P2QuantileEstimator(p=0.5) for _ in range(num_features)]
        self.window_count = 0

    def update_and_transform(self, x_vec, freeze_update=False):
        """
        Processes a vector of features x_vec:
        - Safe startup guard: outputs z=0.0 until warmup_windows and all P^2 estimators initialize.
        - If freeze_update is True, normalizes using current baseline without state update.
        - Robust outlier rejection: observations exceeding 5.0 * MAD are excluded from updates.
        """
        x_arr = np.atleast_1d(x_vec).astype(np.float32)
        z_norm = np.zeros_like(x_arr)
        z_raw = np.zeros(self.num_features, dtype=np.float32)

        estimators_ready = all(
            self.med_estimators[i].initialized and self.mad_estimators[i].initialized
            for i in range(self.num_features)
        )
        in_warmup = (self.window_count < self.warmup_windows) or (not estimators_ready)

        pre_meds = [self.med_estimators[i].get_estimate() for i in range(self.num_features)]

        for i in range(self.num_features):
            val = float(x_arr[i])
            curr_med = pre_meds[i]
            curr_raw_mad = self.mad_estimators[i].get_estimate()
            curr_mad = max(self.mad_floor, curr_raw_mad * self.mad_multiplier)

            if in_warmup:
                z = 0.0
                z_clipped = 0.0
            else:
                z = (val - curr_med) / curr_mad
                z_clipped = np.clip(z, -10.0, 10.0)

            z_raw[i] = z
            z_norm[i] = z_clipped

        # Robust adaptation: update baseline only if within 5.0 sigma or during initial warmup
        if not freeze_update:
            outlier_exceeded = (not in_warmup) and any(abs(float(z_raw[i])) > 5.0 for i in range(self.num_features))
            if in_warmup or not outlier_exceeded:
                for i in range(self.num_features):
                    val = float(x_arr[i])
                    med_had_samples = (self.med_estimators[i].count > 0)
                    self.med_estimators[i].update(val)
                    if med_had_samples:
                        self.mad_estimators[i].update(abs(val - pre_meds[i]))
                self.window_count += 1

        return z_norm

    def get_baseline(self):
        meds = np.array([self.med_estimators[i].get_estimate() for i in range(self.num_features)])
        mads = np.array([max(self.mad_floor, self.mad_estimators[i].get_estimate() * self.mad_multiplier) for i in range(self.num_features)])
        return meds, mads


class ElectrodeContactStateMachine:
    """
    Hardware-linked Electrode Contact State Machine for AD8232 + SAADC.
    Monitors lead-off pins (LO+, LO-) and ADC rail proximity to govern
    baseline updating, alarm suppression, and fast-restore hardware pulses.
    """
    STATE_UNATTACHED_LEAD_OFF = 0
    STATE_FAST_RESTORE        = 1
    STATE_ATTACHED_SETTLING   = 2
    STATE_CALIBRATING         = 3
    STATE_ACTIVE_MONITORING   = 4
    STATE_RAIL_SATURATED      = 5

    STATE_NAMES = {
        0: "LEAD_OFF",
        1: "FAST_RESTORE",
        2: "SETTLING",
        3: "CALIBRATING",
        4: "MONITORING",
        5: "RAIL_SATURATED"
    }

    def __init__(self, warmup_windows=60, settle_windows=2, v_rail_low_counts=124, v_rail_high_counts=3971):
        self.state = self.STATE_ATTACHED_SETTLING
        self.warmup_windows = warmup_windows
        self.settle_windows = settle_windows
        self.settle_counter = settle_windows
        self.v_rail_low_counts = v_rail_low_counts
        self.v_rail_high_counts = v_rail_high_counts
        self.valid_window_count = 0
        self.last_fr_pulse = False

    def step(self, lo_plus, lo_minus, min_adc_count, max_adc_count):
        """
        Executes one state machine tick (typically every 1.0s window).
        
        Args:
            lo_plus: Boolean, state of AD8232 LO+ GPIO pin.
            lo_minus: Boolean, state of AD8232 LO- GPIO pin.
            min_adc_count: Minimum 12-bit SAADC count observed in window.
            max_adc_count: Maximum 12-bit SAADC count observed in window.

        Returns:
            dict containing:
              - state_name: Human readable current state.
              - allow_alarm: Whether seizure detector alarms may fire.
              - freeze_baseline: Whether normalizer baseline update is frozen.
              - assert_fr_pulse: Whether to drive FR pin HIGH for capacitor fast-restore.
              - is_window_valid: Whether window data should be included in feature pipeline.
        """
        is_lead_off = bool(lo_plus or lo_minus)
        is_saturated = (min_adc_count <= self.v_rail_low_counts) or (max_adc_count >= self.v_rail_high_counts)

        assert_fr_pulse = False

        if is_lead_off:
            self.state = self.STATE_UNATTACHED_LEAD_OFF
            self.settle_counter = self.settle_windows
        elif is_saturated:
            self.state = self.STATE_RAIL_SATURATED
            assert_fr_pulse = True
            self.settle_counter = self.settle_windows
        elif self.state == self.STATE_UNATTACHED_LEAD_OFF:
            # Contact restored -> pulse Fast-Restore to clear coupling capacitors
            self.state = self.STATE_FAST_RESTORE
            assert_fr_pulse = True
            self.settle_counter = self.settle_windows
        elif self.state == self.STATE_FAST_RESTORE:
            self.state = self.STATE_ATTACHED_SETTLING
        elif self.state == self.STATE_RAIL_SATURATED:
            self.state = self.STATE_ATTACHED_SETTLING
        elif self.state == self.STATE_ATTACHED_SETTLING:
            if self.settle_counter > 0:
                self.settle_counter -= 1
            if self.settle_counter == 0:
                if self.valid_window_count < self.warmup_windows:
                    self.state = self.STATE_CALIBRATING
                else:
                    self.state = self.STATE_ACTIVE_MONITORING
        elif self.state == self.STATE_CALIBRATING:
            self.valid_window_count += 1
            if self.valid_window_count >= self.warmup_windows:
                self.state = self.STATE_ACTIVE_MONITORING
        elif self.state == self.STATE_ACTIVE_MONITORING:
            self.valid_window_count += 1

        allow_alarm = (self.state == self.STATE_ACTIVE_MONITORING)
        freeze_baseline = (self.state in [self.STATE_UNATTACHED_LEAD_OFF, self.STATE_FAST_RESTORE,
                                          self.STATE_ATTACHED_SETTLING, self.STATE_RAIL_SATURATED])
        is_window_valid = (self.state in [self.STATE_CALIBRATING, self.STATE_ACTIVE_MONITORING])

        return {
            "state_id": self.state,
            "state_name": self.STATE_NAMES[self.state],
            "allow_alarm": allow_alarm,
            "freeze_baseline": freeze_baseline,
            "assert_fr_pulse": assert_fr_pulse,
            "is_window_valid": is_window_valid
        }
