"""
data_pipeline/ad8232_emulation.py

Analog Front-End Emulation for the Analog Devices AD8232 Single-Lead Heart Rate /
Biopotential Front End coupled to Nordic nRF52840 SAADC.

Engineering Specifications & Physical Hardware Grounding:
1. Frequency Response (0.5 Hz - 40 Hz Causal Passband):
   - 2-pole high-pass filter (cutoff ~0.5 Hz) implemented via instrumentation amplifier
     and external feedback capacitor to reject electrode DC half-cell offset (+/-300 mV).
   - 2-pole low-pass filter (cutoff ~40 Hz) implemented via Sallen-Key topology to reject
     high-frequency biopotential noise, line harmonics, and EMG.
   - CAUSAL FILTERING: Implemented via signal.sosfilt (single-pass IIR forward filtering)
     to model real analog circuit dynamics, replacing non-causal zero-phase sosfiltfilt.
2. Analog Front-End Gain:
   - Fixed nominal instrumentation gain G = 1100 V/V (A1 * A2 = 100 * 11).
3. Input-Referred Noise Floor (Flicker + Thermal):
   - Typical AD8232 input noise: 14 to 22 uV_p-p (0.5 Hz - 40 Hz), ~2.8 uV_RMS.
   - Modeled via combined 1/f flicker noise and Johnson thermal white noise.
4. SAADC Quantization (Nordic nRF52840):
   - 12-bit successive approximation ADC (4096 quantization levels).
   - Supply voltage: 3.3 V. Dynamic range: 0 V to 3.3 V.
   - Center bias: ~1.65 V (REFOUT mid-supply bias pin).
   - Quantization step size at ADC: 3.3 V / 4096 = 805.66 uV.
   - Input-referred LSB: 805.66 uV / 1100 = 0.732 uV/count.
5. Rail Saturation & Contact Loss Dynamics:
   - Output voltage linear range: 0.1 V to 3.2 V.
   - Voltages outside [0.1 V, 3.2 V] trigger rail saturation clipping.
6. Hardware Pinout Reality (Breakout vs Custom PCB):
   - Standard 6-pin breakout boards (SparkFun, generic red/purple boards) expose only:
     GND, 3.3V, OUTPUT, LO-, LO+, and SDN.
   - The Fast-Restore (FR) pin is pin 15 on the 20-lead 4mm x 4mm LFCSP package and is NOT
     broken out on standard commercial breakout modules. It requires custom PCB routing.
"""

import numpy as np
from scipy import signal


class AD8232FrontEndModel:
    def __init__(
        self,
        sample_rate_hz=256.0,
        gain_v_v=1100.0,
        hp_cutoff_hz=0.5,
        lp_cutoff_hz=40.0,
        input_noise_rms_uv=2.8,
        v_supply_v=3.3,
        adc_bits=12,
        v_rail_low_v=0.1,
        v_rail_high_v=3.2,
        seed=42
    ):
        self.sample_rate_hz = float(sample_rate_hz)
        self.gain_v_v = float(gain_v_v)
        self.hp_cutoff_hz = float(hp_cutoff_hz)
        self.lp_cutoff_hz = float(lp_cutoff_hz)
        self.input_noise_rms_uv = float(input_noise_rms_uv)
        self.v_supply_v = float(v_supply_v)
        self.adc_bits = int(adc_bits)
        self.adc_levels = 2 ** self.adc_bits
        self.v_ref_mid_v = self.v_supply_v / 2.0  # 1.65V mid-supply bias
        self.v_rail_low_v = float(v_rail_low_v)
        self.v_rail_high_v = float(v_rail_high_v)
        self.lsb_volts = self.v_supply_v / self.adc_levels
        self.input_lsb_uv = (self.lsb_volts / self.gain_v_v) * 1e6
        self.rng = np.random.RandomState(seed)

        # Precompute 2-pole Butterworth bandpass filter (0.5 Hz - 40 Hz)
        sos_hp = signal.butter(2, self.hp_cutoff_hz, btype="highpass", fs=self.sample_rate_hz, output="sos")
        sos_lp = signal.butter(2, self.lp_cutoff_hz, btype="lowpass", fs=self.sample_rate_hz, output="sos")
        self.sos_bandpass = np.vstack([sos_hp, sos_lp])
        self.zi = signal.sosfilt_zi(self.sos_bandpass)

    def _generate_pink_noise(self, n_samples):
        """Generates 1/f flicker noise matching biopotential instrumentation specs."""
        # Voss-McCartney 1/f noise generator approximation using 16 white noise octaves
        n_rows = 16
        array = self.rng.randn(n_rows, n_samples)
        for i in range(1, n_rows):
            step = 2 ** i
            if step < n_samples:
                # Hold values constant across octave intervals
                reshaped = array[i, : (n_samples // step) * step].reshape(-1, step)
                reshaped[:, :] = reshaped[:, 0:1]
        pink = np.sum(array, axis=0)
        std_p = np.std(pink)
        if std_p > 1e-6:
            pink = pink / std_p
        return pink

    def emulate_channel(
        self,
        raw_eeg_uv,
        add_noise=True,
        quantize=True,
        mains_freq_hz=50.0,
        mains_amp_uv=0.0,
        dc_halfcell_offset_mv=0.0,
        inject_motion_bursts=False
    ):
        """
        Emulates continuous biopotential signal through the AD8232 analog front end
        and nRF52840 SAADC using strictly CAUSAL filtering and realistic physical dynamics.

        Args:
            raw_eeg_uv: 1D numpy array of microvolt-scale EEG.
            add_noise: If True, injects realistic AD8232 1/f flicker and thermal noise.
            quantize: If True, quantizes output through 12-bit SAADC.
            mains_freq_hz: Powerline frequency (50.0 Hz India/EU, 60.0 Hz US).
            mains_amp_uv: Injected mains pickup amplitude in microvolts (e.g., 20.0 uV).
            dc_halfcell_offset_mv: Electrode DC half-cell offset in millivolts (e.g. +-150 to +-300 mV).
            inject_motion_bursts: If True, injects low-frequency motion artifact baseline wander.

        Returns:
            reconstructed_uv: Signal reconstructed back to input-referred microvolts.
            adc_counts: Raw integer 12-bit counts [0, 4095].
            rail_saturated_mask: Boolean mask indicating rail saturation.
        """
        signal_uv = raw_eeg_uv.astype(np.float64).copy()
        n_pts = len(signal_uv)
        t = np.arange(n_pts) / self.sample_rate_hz

        # 1. Add electrode DC half-cell offset (in uV: 1 mV = 1000 uV)
        # Demonstrates that 2-pole analog HPF blocks up to +-300 mV DC without amplifier saturation
        if dc_halfcell_offset_mv != 0.0:
            signal_uv += (dc_halfcell_offset_mv * 1000.0)

        # 2. Add powerline mains hum interference (50 Hz or 60 Hz)
        if mains_amp_uv > 0.0:
            mains_hum = mains_amp_uv * np.sin(2.0 * np.pi * mains_freq_hz * t)
            signal_uv += mains_hum

        # 3. Add transient motion artifact baseline wander
        if inject_motion_bursts and n_pts > int(10 * self.sample_rate_hz):
            # Slow 0.2-0.8 Hz sinusoidal motion wander
            motion = 150.0 * np.sin(2.0 * np.pi * 0.3 * t) * (1.0 + np.sin(2.0 * np.pi * 0.05 * t))
            signal_uv += motion

        # 4. Add input-referred AD8232 instrumentation noise (2.8 uV RMS total: 50% pink + 50% white)
        if add_noise and self.input_noise_rms_uv > 0:
            white = self.rng.normal(0.0, 1.0, size=n_pts)
            pink = self._generate_pink_noise(n_pts)
            combined_noise = (0.707 * pink + 0.707 * white) * self.input_noise_rms_uv
            signal_uv += combined_noise

        # 5. Strictly Causal Analog Bandpass Filtering (0.5 Hz - 40 Hz forward IIR response)
        # Uses single-pass sosfilt with state initialization to prevent step transients
        zi_init = self.zi * signal_uv[0]
        filtered_uv, _ = signal.sosfilt(self.sos_bandpass, signal_uv, zi=zi_init)

        # 6. Analog Amplification & Mid-Supply Bias
        # Input uV -> Volts * Gain -> Add 1.65V bias
        v_in_volts = filtered_uv * 1e-6
        v_out_volts = (v_in_volts * self.gain_v_v) + self.v_ref_mid_v

        # 7. Rail Saturation ([0.1 V, 3.2 V] linear output range)
        rail_saturated_mask = (v_out_volts <= self.v_rail_low_v) | (v_out_volts >= self.v_rail_high_v)
        v_clipped = np.clip(v_out_volts, 0.0, self.v_supply_v)

        # 8. 12-bit SAADC Quantization
        if quantize:
            adc_counts = np.clip(np.round((v_clipped / self.v_supply_v) * (self.adc_levels - 1)), 0, self.adc_levels - 1).astype(np.int32)
            v_digitized = (adc_counts / (self.adc_levels - 1)) * self.v_supply_v
        else:
            adc_counts = np.round((v_clipped / self.v_supply_v) * (self.adc_levels - 1)).astype(np.int32)
            v_digitized = v_clipped

        # 9. Input-Referred Reconstruction (removing nominal 1.65V bias & gain)
        reconstructed_uv = ((v_digitized - self.v_ref_mid_v) / self.gain_v_v) * 1e6

        return reconstructed_uv.astype(np.float32), adc_counts, rail_saturated_mask

    def decimate_to_128hz(self, signal_256hz):
        """
        Anti-aliased decimation from 256 Hz to 128 Hz (factor of 2 downsampling).
        Cuts processing cycles and window RAM in half on the Cortex-M4F.
        """
        return signal.decimate(signal_256hz, q=2, ftype="fir", zero_phase=False).astype(np.float32)
