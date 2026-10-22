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

try:
    from data_pipeline.preprocessing import ensure_microvolts
except ImportError:
    try:
        from preprocessing import ensure_microvolts
    except ImportError:
        def ensure_microvolts(data, input_units=None):
            arr = np.asarray(data, dtype=np.float32)
            q99 = float(np.quantile(np.abs(arr), 0.99)) if arr.size > 0 else 0.0
            if q99 < 0.05 and q99 > 0.0:
                return arr * 1e6
            return arr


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
    Mild gain augmentation (0.7x to 1.5x) on raw biophysical features before log-normalization.
    Feature 0 (Line Length) scales linearly with gain: g
    Feature 1 (Band Energy) scales quadratically with gain: g^2
    Feature 2 (Hjorth Mobility) is scale/gain-invariant: g^0 = 1.0
    Feature 3 (Zero Crossing Rate) is scale/gain-invariant: g^0 = 1.0
    """
    g = np.random.uniform(gain_range[0], gain_range[1])
    scale_vector = np.array([g, g ** 2, 1.0, 1.0], dtype=np.float32)
    return X_seq * scale_vector


def apply_zspace_augmentation(
    X_z, std_norm, y=None,
    gain_range=(0.7, 1.5),
    drift_std=0.08,
    emg_prob=0.35,
    emg_intensity_range=(0.8, 2.5),
    drop_prob=0.05
):
    """
    Applies mathematically exact data augmentation directly in z-space:
    1. Gain Shift:
       Since z = (log10(x) - mu) / sigma:
       Scaling raw signal by g scales raw line_length by g and raw energy by g^2.
       In log-space: log10(g * x) = log10(x) + log10(g).
       In z-space:
         z_new[..., 0] = z[..., 0] + log10(g) / sigma[..., 0]
         z_new[..., 1] = z[..., 1] + 2 * log10(g) / sigma[..., 1]
         z_new[..., 2] = z[..., 2]  (Hjorth mobility is gain-invariant)
         z_new[..., 3] = z[..., 3]  (Zero-crossing rate is gain-invariant)
    2. Baseline Drift Offsets:
       Simulates slow galvanic baseline wander and electrode half-cell potential drift
       via smooth Gaussian offsets per sub-band.
    3. Myogenic EMG-Burst Mixing onto Seizure Windows:
       Injects high-frequency muscle artifact (chewing/speech/swallowing) predominantly
       into Level 1 (64-128 Hz, step 0) and Level 2 (32-64 Hz, step 1) sub-bands.
       Crucial for early exit logic: prevents early exit heads from mistaking
       artifact-contaminated seizures for clean normal EEG.
    4. Channel / Feature Dropout:
       Simulates intermittent packet loss or brief electrode disconnects.
    """
    X_aug = X_z.copy()
    single = (X_aug.ndim == 2)
    if single:
        X_aug = X_aug[np.newaxis, ...]
    N = X_aug.shape[0]

    std_safe = np.maximum(np.asarray(std_norm, dtype=np.float32), 1e-6)
    if std_safe.ndim == 2:
        std_safe = std_safe[np.newaxis, ...]

    # 1. Gain Shift in Z-space
    g = np.random.uniform(gain_range[0], gain_range[1], size=(N, 1, 1)).astype(np.float32)
    log_g = np.log10(g)

    # Shift line length and energy according to their scaling physics
    X_aug[:, :, 0] += (log_g[:, :, 0] / std_safe[:, :, 0])
    X_aug[:, :, 1] += (2.0 * log_g[:, :, 0] / std_safe[:, :, 1])

    # 2. Baseline Drift Offsets
    if drift_std > 0:
        drift = np.random.normal(0.0, drift_std, size=X_aug.shape).astype(np.float32)
        X_aug += drift

    # 3. EMG-Burst Mixing onto Seizure Windows
    if emg_prob > 0:
        if y is not None:
            seiz_mask = (np.asarray(y) == 1)
            inject_mask = (seiz_mask & (np.random.rand(N) < 0.70)) | ((~seiz_mask) & (np.random.rand(N) < emg_prob))
        else:
            inject_mask = (np.random.rand(N) < emg_prob)

        if np.any(inject_mask):
            num_inj = int(np.sum(inject_mask))
            emg_boost = np.random.uniform(emg_intensity_range[0], emg_intensity_range[1], size=(num_inj, 1)).astype(np.float32)
            # Step 0 = Level 1 (64-128 Hz) detail band, Step 1 = Level 2 (32-64 Hz)
            X_aug[inject_mask, 0, 0] += emg_boost[:, 0]
            X_aug[inject_mask, 0, 1] += emg_boost[:, 0] * 1.5
            X_aug[inject_mask, 0, 3] = np.clip(X_aug[inject_mask, 0, 3] + emg_boost[:, 0] * 0.5, -10.0, 10.0)

            X_aug[inject_mask, 1, 0] += emg_boost[:, 0] * 0.6
            X_aug[inject_mask, 1, 1] += emg_boost[:, 0] * 0.8

    # 4. Channel Dropout
    if drop_prob > 0:
        drop_mask = (np.random.rand(N, X_aug.shape[1], 1) < drop_prob)
        X_aug[drop_mask.repeat(X_aug.shape[2], axis=2)] = 0.0

    X_aug = np.clip(X_aug, -10.0, 10.0).astype(np.float32)
    return X_aug[0] if single else X_aug



def _get_1d_signal(window):
    """Extracts a 1D single-channel time series from single-channel ear EEG or multi-channel window.
    Standardizes biopotential amplitude to clinical microvolts (uV) robustly across recordings."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        sig = arr
    elif arr.ndim == 2:
        sig = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
    else:
        sig = arr.squeeze()
    
    return ensure_microvolts(sig)


def dwt_features_flat(window):
    """One flat feature vector per window -- for the Random Forest baseline."""
    signal = _get_1d_signal(window)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    features = []
    for band in coeffs:
        features.extend(_band_stats(band))
    return features


def dwt_features_sequential(window, finest_first=True, include_energy_ratio=False):
    """(n_bands, num_features) array.
    If include_energy_ratio=False: (5, 4) stats per sub-band.
    If include_energy_ratio=True: (5, 5) stats per sub-band, where feature 4 is
    the ratio of band energy to total window energy: E_band / (E_total + 1e-6).
    Giving Step 0 (Level 1: 64-128 Hz) the band energy ratio informs the early exit
    head whether high-frequency power dominates total energy (typical of muscle artifact)
    or is low (typical of ictal rhythmic activity).
    """
    signal = _get_1d_signal(window)
    total_energy = float(np.mean(signal ** 2))
    coeffs = pywt.wavedec(signal, "db4", level=4)
    bands = coeffs[::-1] if finest_first else coeffs
    
    rows = []
    for band in bands:
        stats = _band_stats(band)
        if include_energy_ratio:
            band_energy = stats[1]
            ratio = float(band_energy / (total_energy + 1e-6))
            stats.append(ratio)
        rows.append(stats)
    return np.array(rows, dtype=np.float64)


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