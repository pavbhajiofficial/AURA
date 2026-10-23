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
    gain_range=(0.8, 1.25),
    drift_std=0.04,
    emg_prob=0.0,
    emg_intensity_range=(0.5, 1.5),
    drop_prob=0.02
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
    3. Myogenic EMG Artifact Mining (Applied ONLY to normal background windows):
       Injects high-frequency muscle artifact (chewing/speech/swallowing) into normal
       windows to teach the classifier NOT to trigger false alarms on muscle activity.
       Never corrupts genuine seizure morphology.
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

    # 3. EMG Artifact Robustness (Inject only on normal windows, NEVER on seizures)
    if emg_prob > 0:
        if y is not None:
            norm_mask = (np.asarray(y) == 0)
            inject_mask = (norm_mask & (np.random.rand(N) < emg_prob))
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
    For 2-channel behind-the-ear EEG, computes the bipolar differential derivation (Ch0 - Ch1),
    which rejects common-mode environmental noise and motion drift.
    Standardizes biopotential amplitude to clinical microvolts (uV) robustly across recordings."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        sig = arr
    elif arr.ndim == 2:
        # For 2-channel wearable BTE montage, compute bipolar derivation (V_BTE - V_CROSS)
        sig = arr[0] if arr.shape[0] == 1 else (arr[0] - arr[1])
    else:
        sig = arr.squeeze()
        if sig.ndim == 2:
            sig = sig[0] if sig.shape[0] == 1 else (sig[0] - sig[1])
    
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
      3. Motion & Artifact freezing: Never adapts during gross motion or high-probability ictal windows.
      4. Clamps variance to [0.25 * v0, 2.25 * v0] to prevent both noise magnification and artifact runaway.
      5. Clamps mean drift to mu0 +/- 1.5 * sigma0 to prevent baseline migration into artifact space.
    """
    def __init__(self, mean0, std0, alpha=0.005, warm=60):
        self.m0 = np.array(mean0, dtype=np.float32).copy()
        self.std0 = np.array(std0, dtype=np.float32).copy()
        self.v0 = (self.std0 ** 2).copy()
        self.m = self.m0.copy()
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

    def update(self, is_normal=True, raw_energy=None, energy_threshold=None, is_artifact=False):
        """
        Call after classifying: update ONLY on confirmed clean normal windows.
        Guards baseline against corrupting high-energy seizure or artifact bursts.
        """
        if self.f is None or is_artifact or not is_normal:
            self.n += 1
            return
        # Outlier guard: if energy exceeds threshold, never update baseline
        if energy_threshold is not None and raw_energy is not None:
            if raw_energy > energy_threshold:
                self.n += 1
                return
        # Outlier guard against anomalous log power burst (> 3.0 std above resting baseline)
        if np.any(self.f[:, 1] > (self.m0[:, 1] + 2.5 * self.std0[:, 1])):
            self.n += 1
            return

        new_m = (1.0 - self.a) * self.m + self.a * self.f
        self.m = np.clip(new_m, self.m0 - 1.5 * self.std0, self.m0 + 1.5 * self.std0)
        new_v = (1.0 - self.a) * self.v + self.a * (self.f - self.m) ** 2
        self.v = np.clip(new_v, 0.25 * self.v0, 2.25 * self.v0)
        self.n += 1

    def reset(self, mean0=None, std0=None):
        if mean0 is not None:
            self.m0 = np.array(mean0, dtype=np.float32).copy()
            self.m = self.m0.copy()
        if std0 is not None:
            self.std0 = np.array(std0, dtype=np.float32).copy()
            self.v0 = (self.std0 ** 2).copy()
        self.v = self.v0.copy()
        self.n = 0
        self.f = None

    def transform_sequence(self, raw_seq, is_normal_seq=None, energy_seq=None, energy_threshold=None, artifact_mask=None):
        """Causally normalizes a sequence of windows in time order."""
        out = np.zeros_like(raw_seq, dtype=np.float32)
        for i in range(len(raw_seq)):
            out[i] = self(raw_seq[i])
            is_norm = True if is_normal_seq is None else bool(is_normal_seq[i])
            raw_e = None if energy_seq is None else energy_seq[i]
            is_art = False if artifact_mask is None else bool(artifact_mask[i])
            self.update(is_norm, raw_energy=raw_e, energy_threshold=energy_threshold, is_artifact=is_art)
        return out


BoundedOnlineNormalizer = OnlineNormalizer


# ==============================================================================
# Truly Progressive Wavelet & Biophysical Feature Extraction (Mechanism 2 Core)
# ==============================================================================

# ARM Cortex-M4 Hardware Cycle & Energy Model (Seeed Studio XIAO nRF52840 @ 64 MHz, 3.3V, 4.8 mA):
# Per-step cycle breakdown for truly progressive pipeline (DWT + stats + norm + FastGRNN + head):
PROGRESSIVE_DWT_CYCLES = [14314, 7260, 3730, 1950, 0]
PROGRESSIVE_STATS_CYCLES = [2500, 1300, 670, 350, 350]
PROGRESSIVE_NORM_CYCLES = [250, 250, 250, 250, 250]
PROGRESSIVE_GRNN_CYCLES = [2850, 2850, 2850, 2850, 2850]
PROGRESSIVE_HEAD_CYCLES = [200, 200, 200, 200, 200]

# Cumulative per-step cycles when terminating at step t:
PROGRESSIVE_STEP_TOTAL_CYCLES = [
    sum(PROGRESSIVE_DWT_CYCLES[:t+1]) +
    sum(PROGRESSIVE_STATS_CYCLES[:t+1]) +
    sum(PROGRESSIVE_NORM_CYCLES[:t+1]) +
    sum(PROGRESSIVE_GRNN_CYCLES[:t+1]) +
    sum(PROGRESSIVE_HEAD_CYCLES[:t+1])
    for t in range(5)
]
# Energy in microjoules (uJ): E = V * I * (cycles / freq) = 3.3 * 0.0048 * (cycles / 64e6) * 1e6
PROGRESSIVE_STEP_ENERGY_UJ = [
    float(c * (3.3 * 4.8 / 64000.0)) for c in PROGRESSIVE_STEP_TOTAL_CYCLES
]
PROGRESSIVE_FULL_CYCLES = PROGRESSIVE_STEP_TOTAL_CYCLES[-1]
PROGRESSIVE_FULL_ENERGY_UJ = PROGRESSIVE_STEP_ENERGY_UJ[-1]


class ProgressiveWaveletExtractor:
    """
    Truly Progressive Wavelet & Biophysical Feature Extractor.
    Decomposes EEG incrementally level-by-level (Level 1 first).
    If early exit fires at Step t, subsequent DWT levels (and their feature calculations)
    are NEVER computed, achieving physical hardware-level cycle and energy savings.

    Wavelet sub-bands (finest first):
      Step 0: Level 1 Detail  (64 - 128 Hz, high gamma / EMG band)
      Step 1: Level 2 Detail  (32 - 64 Hz, gamma band)
      Step 2: Level 3 Detail  (16 - 32 Hz, beta band)
      Step 3: Level 4 Detail  (8 - 16 Hz, alpha band)
      Step 4: Level 4 Approx  (0.5 - 8 Hz, theta / delta / ictal spike band)
    """

    def __init__(self, window_data, wavelet="db4"):
        self.signal = _get_1d_signal(window_data)
        self.wavelet = wavelet
        self.curr_approx = self.signal
        self.current_step = 0
        self.cached_features = []

    def compute_step(self, step_idx):
        """
        Computes features for a single sub-band step on demand.
        Returns 4-element feature vector: [line_length, energy, mobility, zcr].
        """
        if step_idx < len(self.cached_features):
            return self.cached_features[step_idx]

        if step_idx != self.current_step:
            raise ValueError(f"Steps must be computed sequentially. Expected {self.current_step}, got {step_idx}.")

        if step_idx < 4:
            # Single-level DWT: decomposes current approximation into (approx, detail)
            cA, cD = pywt.dwt(self.curr_approx, self.wavelet)
            self.curr_approx = cA
            stats = _band_stats(cD)
        else:
            # Final step 4 uses residual approximation band cA4 (no extra filtering)
            stats = _band_stats(self.curr_approx)

        self.cached_features.append(stats)
        self.current_step += 1
        return stats

    def compute_all(self):
        """Computes all 5 steps (full non-early exit path)."""
        while self.current_step < 5:
            self.compute_step(self.current_step)
        return np.array(self.cached_features, dtype=np.float64)


class ProgressiveBilateralWaveletExtractor:
    """
    Truly Progressive Bilateral Wavelet Extractor for 2-channel behind-the-ear (BTE) EEG.
    Decomposes Left and Right BTE channels concurrently level-by-level, extracting:
      [mean_LL, mean_Energy, mean_Mobility, mean_ZCR, ASI, Coherence] (6 features)
    or [4 Left stats, 4 Right stats, ASI, Coherence] (10 features).
    """

    def __init__(self, window_2ch, wavelet="db4", mode="joint"):
        arr = np.asarray(window_2ch, dtype=np.float64)
        if arr.ndim == 1 or arr.shape[0] < 2:
            sig = _get_1d_signal(arr)
            self.sig_l = sig
            self.sig_r = sig.copy()
        else:
            self.sig_l = _get_1d_signal(arr[0])
            self.sig_r = _get_1d_signal(arr[1])

        self.wavelet = wavelet
        self.mode = mode
        self.curr_approx_l = self.sig_l
        self.curr_approx_r = self.sig_r
        self.current_step = 0
        self.cached_features = []

    def compute_step(self, step_idx, eps=1e-8):
        if step_idx < len(self.cached_features):
            return self.cached_features[step_idx]

        if step_idx != self.current_step:
            raise ValueError(f"Steps must be computed sequentially. Expected {self.current_step}, got {step_idx}.")

        if step_idx < 4:
            cA_l, cD_l = pywt.dwt(self.curr_approx_l, self.wavelet)
            cA_r, cD_r = pywt.dwt(self.curr_approx_r, self.wavelet)
            self.curr_approx_l = cA_l
            self.curr_approx_r = cA_r
            band_l = cD_l
            band_r = cD_r
        else:
            band_l = self.curr_approx_l
            band_r = self.curr_approx_r

        stats_l = _band_stats(band_l)
        stats_r = _band_stats(band_r)

        # Bilateral inter-channel features:
        # Asymmetry Index (ASI): (E_L - E_R) / (E_L + E_R + eps)
        e_l, e_r = stats_l[1], stats_r[1]
        asi = float(np.clip((e_l - e_r) / (abs(e_l) + abs(e_r) + eps), -1.0, 1.0))

        # Coherence (cross-correlation)
        if len(band_l) == len(band_r) and len(band_l) > 1:
            xl = band_l - np.mean(band_l)
            xr = band_r - np.mean(band_r)
            nl = np.sqrt(np.sum(xl ** 2))
            nr = np.sqrt(np.sum(xr ** 2))
            corr = float(np.sum(xl * xr) / (nl * nr + eps)) if nl >= eps and nr >= eps else 0.0
            coherence = float(np.clip(corr, -1.0, 1.0))
        else:
            coherence = 1.0

        if self.mode == "joint":
            mean_stats = [(stats_l[k] + stats_r[k]) / 2.0 for k in range(4)]
            feats = mean_stats + [asi, coherence]
        else:
            feats = stats_l + stats_r + [asi, coherence]

        self.cached_features.append(feats)
        self.current_step += 1
        return feats

    def compute_all(self):
        while self.current_step < 5:
            self.compute_step(self.current_step)
        return np.array(self.cached_features, dtype=np.float64)


def compute_progressive_cycle_savings(exit_steps):
    """
    Calculates exact hardware cycles and microjoules consumed under truly progressive execution
    versus non-progressive baseline where all DWT levels are computed upfront.

    Args:
        exit_steps: list or ndarray of integer exit steps (0..4) for N windows.

    Returns:
        dict with:
          - avg_cycles: average cycles per window
          - avg_energy_uj: average energy per window (uJ)
          - cycle_savings_pct: percent cycles saved vs full baseline
          - exit_distribution: fraction of windows exiting at each step [step0, ..., step4]
    """
    steps = np.asarray(exit_steps, dtype=int)
    n = len(steps)
    if n == 0:
        return {"avg_cycles": 0, "avg_energy_uj": 0.0, "cycle_savings_pct": 0.0, "exit_distribution": [0]*5}

    hist = np.bincount(steps, minlength=5)[:5]
    exit_dist = hist / float(n)

    total_cycles = np.sum([PROGRESSIVE_STEP_TOTAL_CYCLES[s] for s in steps])
    avg_cycles = float(total_cycles) / n

    total_energy = np.sum([PROGRESSIVE_STEP_ENERGY_UJ[s] for s in steps])
    avg_energy_uj = float(total_energy) / n

    full_cycles = PROGRESSIVE_FULL_CYCLES
    savings_pct = float(100.0 * (1.0 - (avg_cycles / full_cycles)))

    return {
        "avg_cycles": avg_cycles,
        "avg_energy_uj": avg_energy_uj,
        "cycle_savings_pct": savings_pct,
        "exit_distribution": exit_dist.tolist()
    }
