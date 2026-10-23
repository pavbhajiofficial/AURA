"""
data_pipeline/preprocessing.py

Causal Biosignal Preprocessing, Filtering, and Quality Gating for AURA.

Implements the embedded signal cleaning chain:
1. Causal Filter Chain (2nd-order High-Pass 0.5 Hz + 50/60 Hz Mains Notch):
   Uses Second-Order Sections (SOS) with streaming filter state (zi) carried
   across contiguous sliding windows, ensuring strict causal runtime equivalence
   between Python training/evaluation and Cortex-M4 embedded firmware execution.
2. Signal Quality Gate (Clipping, Flatline, Electrode Disconnect / Large Pops):
   Detects corrupted or non-physiological biopotential windows, masking detection
   alarms and freezing the online normalizer baseline to prevent corruption.
3. High-to-Low Spectral EMG Gate:
   Evaluates high-frequency muscle artifact (chewing/speech) vs. rhythmic EEG power.
4. Physical Unit Scaling:
   Robustly standardizes biopotentials to clinical microvolts (uV) once per recording,
   eliminating single-window amplitude explosion bugs.
5. Modeled Cortex-M4 Preprocessing Budget:
   Instruments cycle consumption for 4 biquad IIR filter stages (10-15 cycles/sample).
"""

import numpy as np
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi


class CausalFilterChain:
    """
    Causal streaming IIR biquad filter chain.
    Maintains internal filter delays (zi) across consecutive sliding windows
    to prevent edge ringing, boundary discontinuities, and acausal filter leakage.
    Applies 0.5 - 40.0 Hz 2nd-order bandpass + 50.0 Hz mains notch filter.
    """

    def __init__(self, fs=256, hp_cutoff=0.5, lp_cutoff=40.0, mains_notch=50.0, notch_q=30.0):
        self.fs = float(fs)
        self.hp_cutoff = float(hp_cutoff)
        self.lp_cutoff = float(lp_cutoff) if lp_cutoff is not None else None
        self.mains_notch = float(mains_notch)
        self.notch_q = float(notch_q)

        # 1. 2nd-order Butterworth bandpass (0.5 to 40 Hz) or highpass filter
        if self.lp_cutoff is not None and self.lp_cutoff < (self.fs / 2.0):
            bp_sos = butter(2, [self.hp_cutoff, self.lp_cutoff], btype='bandpass', fs=self.fs, output='sos')
        else:
            bp_sos = butter(2, self.hp_cutoff, 'high', fs=self.fs, output='sos')

        # 2. IIR Notch filter (removes 50 Hz or 60 Hz mains powerline hum)
        if self.mains_notch > 0.0 and self.mains_notch < (self.fs / 2.0):
            b_notch, a_notch = iirnotch(self.mains_notch, self.notch_q, fs=self.fs)
            notch_sos = tf2sos(b_notch, a_notch)
            self.sos = np.vstack([bp_sos, notch_sos])
        else:
            self.sos = bp_sos

        # Total biquad sections (each SOS row is 1 biquad: [b0, b1, b2, a0, a1, a2])
        self.num_biquads = self.sos.shape[0]
        self.zi = None

        # Modeled Cortex-M4 cycle cost per sample for ARM CMSIS-DSP arm_biquad_cascade_df1_f32
        # (~12 cycles per biquad section)
        self.cycles_per_sample = self.num_biquads * 12

    def reset(self):
        """Resets filter state at the start of a new recording or channel."""
        self.zi = None

    def filter_stream(self, x):
        """
        Filters a chunk or window of signal causally.
        Carries filter state self.zi forward in time.
        """
        arr = np.asarray(x, dtype=np.float32)
        if len(arr) == 0:
            return arr

        if self.zi is None:
            # Initialize filter delays matching first sample to suppress startup step transient
            self.zi = sosfilt_zi(self.sos) * arr[0]

        filtered, self.zi = sosfilt(self.sos, arr, zi=self.zi)
        return filtered.astype(np.float32)

    def get_cycle_cost(self, num_samples):
        """Returns modeled Cortex-M4 cycles required to filter num_samples."""
        return int(num_samples * self.cycles_per_sample)


def clean_biopotential_stream(data, fs=256, hp_cutoff=0.5, lp_cutoff=40.0, mains_notch=50.0):
    """
    Causally filters 1D or 2D biopotential streams using CausalFilterChain.
    Ensures 0.5-40 Hz bandpass and 50 Hz mains rejection per channel.
    """
    arr = np.asarray(data, dtype=np.float32)
    chain = CausalFilterChain(fs=fs, hp_cutoff=hp_cutoff, lp_cutoff=lp_cutoff, mains_notch=mains_notch)
    if arr.ndim == 1:
        return chain.filter_stream(arr)
    elif arr.ndim == 2:
        out = np.zeros_like(arr)
        for ch in range(arr.shape[0]):
            chain.reset()
            out[ch] = chain.filter_stream(arr[ch])
        return out
    else:
        return arr


class SignalQualityGate:
    """
    Edge Signal Quality Checker.
    Identifies non-physiological artifacts before feature extraction:
      - Flatline (sensor disconnect / dead channel)
      - Rail clipping (ADC saturation)
      - High-amplitude electrode pops / motion displacement
    """

    def __init__(
        self,
        min_rms_uV=1.0,
        max_amplitude_uV=500.0,
        max_gradient_uV=250.0,
        clipping_threshold_uV=490.0
    ):
        self.min_rms_uV = min_rms_uV
        self.max_amplitude_uV = max_amplitude_uV
        self.max_gradient_uV = max_gradient_uV
        self.clipping_threshold_uV = clipping_threshold_uV

    def evaluate_window(self, window_uV):
        """
        Assesses window quality.
        Returns:
            is_valid: bool (True if acceptable for feature extraction and normalizer update)
            quality_code: str ('clean', 'flatline', 'clipping', 'electrode_pop')
        """
        arr = np.asarray(window_uV, dtype=np.float32)
        if arr.size == 0:
            return False, 'empty'

        # 1. Flatline check
        rms = float(np.sqrt(np.mean(arr ** 2)))
        ptp = float(np.ptp(arr))
        if rms < self.min_rms_uV or ptp < (2.0 * self.min_rms_uV):
            return False, 'flatline'

        # 2. Rail clipping check
        max_abs = float(np.max(np.abs(arr)))
        if max_abs >= self.clipping_threshold_uV:
            # Check if multiple samples are pinned near the rail
            clipped_samples = np.sum(np.abs(arr) >= self.clipping_threshold_uV)
            if clipped_samples >= 3:
                return False, 'clipping'

        # 3. Electrode pop / large amplitude transient
        if max_abs > self.max_amplitude_uV:
            return False, 'electrode_pop'

        diff = np.abs(np.diff(arr))
        if len(diff) > 0 and np.max(diff) > self.max_gradient_uV:
            return False, 'electrode_pop'

        return True, 'clean'


class EMGArtifactGate:
    """
    Spectral Ratio Muscle Artifact Gate.
    Calculates the ratio of high-frequency power (35-100 Hz, EMG)
    to low-frequency power (0.5-16 Hz, clinical EEG).
    """

    def __init__(self, emg_ratio_threshold=2.5):
        self.emg_ratio_threshold = emg_ratio_threshold

    def is_emg_contaminated(self, subband_energies):
        """
        subband_energies: list or array of energies across DWT levels:
          Level 1 detail (64-128 Hz) -> index 0
          Level 2 detail (32-64 Hz)  -> index 1
          Level 3 detail (16-32 Hz)  -> index 2
          Level 4 detail (8-16 Hz)   -> index 3
          Level 4 approx (0-8 Hz)    -> index 4
        """
        hf_energy = float(subband_energies[0] + 0.5 * subband_energies[1])
        lf_energy = float(subband_energies[3] + subband_energies[4] + 1e-6)
        ratio = hf_energy / lf_energy
        return ratio >= self.emg_ratio_threshold, ratio


def ensure_microvolts(data, input_units=None):
    """
    Standardizes biopotential signals to clinical microvolts (uV) once per recording.
    Eliminates fragile per-window scaling while preserving numerical precision.

    Args:
        data: ndarray (samples,) or (channels, samples)
        input_units: optional string ('V', 'uV', or None for auto-detection)

    Returns:
        ndarray scaled to microvolts (uV).
    """
    arr = np.asarray(data)
    if input_units == "uV":
        return arr
    if input_units == "V":
        return arr * 1e6

    q99 = float(np.quantile(np.abs(arr), 0.99)) if arr.size > 0 else 0.0
    if q99 < 0.05 and q99 > 0.0:
        return arr * 1e6

    return arr
