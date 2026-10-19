"""
data_pipeline/features.py

Shared feature-extraction logic used by every classifier (baseline RF,
PyTorch RNN, FastGRNN). Keeping this in one place means every model in
the ablation table is compared on identical features.

Two output shapes:
  - flat:       one long vector per window  -> for the Random Forest baseline
  - sequential: (n_bands, 4) per window     -> for RNN / FastGRNN, which need
                                                a time dimension

Sequential treats each wavelet sub-band as one "timestep" -- this mirrors
Jaffino et al.'s original design (per-sub-band stats feeding a recurrent
classifier) and lets you swap in a causal model without touching feature
extraction at all.
"""

import numpy as np
import pywt


def _band_stats(band):
    """
    Extracts 4 distinct biophysical features per DWT sub-band:
      1. Line Length (amplitude variation / spike energy)
      2. Band Energy (mean square power)
      3. Hjorth Mobility (mean frequency / rhythm, strictly gain-invariant)
      4. Zero-Crossing Rate (regularity / waveform periodicity, strictly gain-invariant)
    
    Replacing the redundant autocorr/periodogram (which were mathematically identical
    under Parseval's theorem) with Hjorth mobility and zero-crossing rate provides
    essential frequency and regularity cues without increasing computational cost,
    and protects the classifier against electrode impedance / amplifier gain shifts.
    """
    band = np.asarray(band, dtype=np.float64)
    n = len(band)
    if n <= 1:
        return [0.0, 0.0, 0.0, 0.0]

    diff_band = np.diff(band)
    line_length = float(np.sum(np.abs(diff_band)))
    energy = float(np.mean(band ** 2))

    var_band = float(np.var(band))
    var_diff = float(np.var(diff_band))
    # Biophysical uV epsilon (1e-6) eliminates volt-scale underflow near 1e-12 and matches firmware exactly
    mobility = float(np.sqrt(var_diff / (var_band + 1e-6)))

    # Zero crossing rate: fraction of samples where sign changes
    zcr = float(np.mean(np.diff(band > 0) != 0))

    return [line_length, energy, mobility, zcr]


def apply_gain_augmentation(X_seq, gain_range=(0.7, 1.5)):
    """
    Mild gain augmentation (0.7x to 1.5x) modeling electrode impedance fluctuations
    and analog front-end gain drift.
    Feature 0 (Line Length) scales linearly with gain: g
    Feature 1 (Band Energy) scales quadratically with gain: g^2
    Feature 2 (Hjorth Mobility) is scale/gain-invariant: g^0 = 1.0
    Feature 3 (Zero Crossing Rate) is scale/gain-invariant: g^0 = 1.0
    """
    g = np.random.uniform(gain_range[0], gain_range[1])
    scale_vector = np.array([g, g ** 2, 1.0, 1.0], dtype=np.float32)
    return X_seq * scale_vector



def _get_1d_signal(window):
    """Extracts a 1D single-channel time series from single-channel ear EEG or multi-channel window.
    Ensures standard clinical microvolt (uV) scale (1 V = 1e6 uV), preventing variance underflow."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        sig = arr
    elif arr.ndim == 2:
        sig = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
    else:
        sig = arr.squeeze()
    
    # Scale from Volts to microvolts (uV) if data is in standard SI Volts
    if np.max(np.abs(sig)) < 1.0:
        sig = sig * 1e6
    return sig


def dwt_features_flat(window):
    """One flat feature vector per window -- for the Random Forest baseline."""
    signal = _get_1d_signal(window)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    features = []
    for band in coeffs:
        features.extend(_band_stats(band))
    return features


def dwt_features_sequential(window, finest_first=True):
    """(n_bands, 4) array -- one row of 4 stats per sub-band, a 5-step sequence.
    When finest_first=True, subbands are ordered finest-first (coeffs[::-1]),
    matching streaming DWT where Level 1 (64-128 Hz) completes first."""
    signal = _get_1d_signal(window)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    bands = coeffs[::-1] if finest_first else coeffs
    return np.array([_band_stats(band) for band in bands])


def selective_dwt_features_sequential(window, energy_threshold_percentile=40, finest_first=True):
    """
    Same as dwt_features_sequential, but zeroes out low-energy sub-bands
    instead of computing full stats for them. Returns the sequence PLUS
    how many bands were actually processed -- your "less computation"
    evidence for the ablation table.
    """
    signal = _get_1d_signal(window)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    bands = coeffs[::-1] if finest_first else coeffs
    energies = [np.sum(b ** 2) for b in bands]
    threshold = np.percentile(energies, energy_threshold_percentile)

    rows = []
    bands_processed = 0
    for band, energy in zip(bands, energies):
        if energy >= threshold:
            rows.append(_band_stats(band))
            bands_processed += 1
        else:
            rows.append([0.0, 0.0, 0.0, 0.0])
    return np.array(rows), bands_processed

_EPS = 1e-30


def fit_normalizer(X_seq):
    logged = np.log10(np.clip(X_seq, _EPS, None))
    mean = logged.mean(axis=0)
    std = logged.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def apply_normalizer(X_seq, mean, std):
    logged = np.log10(np.clip(X_seq, _EPS, None))
    z = (logged - mean) / std
    return np.clip(z, -10, 10).astype(np.float32)


class OnlineNormalizer:
    """
    Mechanism 1: Self-calibrating online normalization on the device.
    Learns wearer's quiet baseline (running mean and variance of log features)
    during normal/rest windows and normalizes causally against that.

    Key algorithmic safeguards against baseline corruption (Novelty-MDM principle):
      1. Slower adaptation rate (alpha=0.005, effective window ~13.3 minutes).
      2. Strictly updates ONLY when predicted/labeled normal (is_normal=True).
      3. Outlier guard: Never updates if window energy exceeds energy_threshold.
      4. Clamps variance floor at 0.25 * v0 to prevent noise magnification.
    """
    def __init__(self, mean0, std0, alpha=0.005, warm=60):
        self.m = np.array(mean0, dtype=np.float32).copy()
        self.v0 = (np.array(std0, dtype=np.float32) ** 2).copy()
        self.v = self.v0.copy()
        self.a = float(alpha)
        self.warm = int(warm)
        self.n = 0
        self.f = None

    def __call__(self, raw):
        """raw is (5, 4) stats matrix for one window."""
        self.f = np.log10(np.clip(raw, _EPS, None)).astype(np.float32)
        std_safe = np.sqrt(np.maximum(self.v, 1e-8))
        return np.clip((self.f - self.m) / std_safe, -10.0, 10.0).astype(np.float32)

    def update(self, is_normal=True, raw_energy=None, energy_threshold=None):
        """
        Call after classifying: update ONLY on confirmed normal windows.
        Guards baseline against corrupting high-energy seizure or artifact bursts.
        """
        if self.f is None:
            return
        # Outlier guard: if energy exceeds threshold, never update baseline
        if energy_threshold is not None and raw_energy is not None:
            if raw_energy > energy_threshold:
                self.n += 1
                return
        if self.n < self.warm or is_normal:
            self.m = (1.0 - self.a) * self.m + self.a * self.f
            self.v = np.maximum((1.0 - self.a) * self.v + self.a * (self.f - self.m) ** 2, 0.25 * self.v0)
        self.n += 1

    def reset(self, mean0=None, std0=None):
        if mean0 is not None:
            self.m = np.array(mean0, dtype=np.float32).copy()
        if std0 is not None:
            self.v0 = (np.array(std0, dtype=np.float32) ** 2).copy()
        self.v = self.v0.copy()
        self.n = 0
        self.f = None

    def transform_sequence(self, raw_seq, is_normal_seq=None, energy_seq=None, energy_threshold=None):
        """Causally normalizes a sequence of windows in time order."""
        out = np.zeros_like(raw_seq, dtype=np.float32)
        for i in range(len(raw_seq)):
            out[i] = self(raw_seq[i])
            is_norm = True if is_normal_seq is None else bool(is_normal_seq[i])
            raw_e = None if energy_seq is None else energy_seq[i]
            self.update(is_norm, raw_energy=raw_e, energy_threshold=energy_threshold)
        return out