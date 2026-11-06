"""
data_pipeline/seizure_evolution_features.py

Biophysical Features Capturing Seizure Evolution for Wearable Behind-The-Ear EEG:
  1. Rhythmicity:
     Autocorrelation peak strength and prominence within the electrographic seizure
     frequency band (2 - 15 Hz). Seizures are characterized by sustained hypersynchronous
     periodic rhythmicity, whereas background and muscle artifacts exhibit decaying or noisy ACF.
  2. Relative Band Power:
     Power in canonical EEG sub-bands relative to total 0.5 - 40 Hz passband:
     - Delta (0.5 - 4 Hz)
     - Theta (4 - 8 Hz)
     - Alpha (8 - 13 Hz)
     - Beta (13 - 30 Hz)
     - Low Gamma (30 - 40 Hz)
  3. Dominant-Frequency Drift:
     Instantaneous spectral peak frequency and its temporal rate of change (delta f_dom)
     across consecutive windows, capturing ictal frequency evolution (e.g. initial fast
     discharge slowing into rhythmic clonic bursts).
  4. Spectral Entropy:
     - Shannon Spectral Entropy: Measures spectral flatness / complexity.
     - Wiener Entropy (spectral flatness ratio: geometric mean / arithmetic mean).
     Hypersynchronous ictal discharge collapses entropy towards zero.
  5. Full-Window Hjorth Parameters:
     - Activity (variance)
     - Mobility (mean frequency)
     - Complexity (spectral bandwidth / change in frequency)
  6. Higher-Order Statistics:
     - Sample Kurtosis (captures sharp epileptiform spikes and bursting)
     - Skewness
  7. Regularized Low-Dimensional Bilateral Coherence:
     Magnitude-squared coherence between Left and Right BTE channels, regularized
     with shrinkage to avoid cross-patient overfitting.
"""

import numpy as np
from scipy import signal


def extract_rhythmicity_features(x, fs=256.0, min_freq=2.0, max_freq=15.0):
    """
    Computes normalized autocorrelation peak strength and lag within [min_freq, max_freq].
    Seizures exhibit prominent periodic peaks at the discharge frequency (e.g., 3-6 Hz).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 8:
        return 0.0, 0.0

    x_dm = x - np.mean(x)
    var = np.var(x_dm)
    if var < 1e-12:
        return 0.0, 0.0

    # Fast FFT-based autocorrelation
    n_fft = 2 ** int(np.ceil(np.log2(2 * n - 1)))
    fx = np.fft.rfft(x_dm, n=n_fft)
    rx = np.fft.irfft(fx * np.conj(fx), n=n_fft)[:n]
    rx_norm = rx / (rx[0] + 1e-12)

    # Lags corresponding to [min_freq, max_freq]
    lag_min = max(1, int(fs / max_freq))
    lag_max = min(n - 1, int(fs / min_freq))

    if lag_max <= lag_min:
        return 0.0, 0.0

    band_acf = rx_norm[lag_min:lag_max]
    peak_idx = np.argmax(band_acf)
    peak_val = float(np.clip(band_acf[peak_idx], -1.0, 1.0))
    peak_lag = lag_min + peak_idx
    peak_freq = float(fs / peak_lag) if peak_lag > 0 else 0.0

    return peak_val, peak_freq


def extract_relative_band_power(x, fs=256.0):
    """
    Computes relative power in 5 physiological sub-bands:
      Delta: 0.5 - 4 Hz
      Theta: 4 - 8 Hz
      Alpha: 8 - 13 Hz
      Beta: 13 - 30 Hz
      Low Gamma: 30 - 40 Hz
    All relative to total power in [0.5, 40.0 Hz].
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 16:
        return np.zeros(5, dtype=np.float32), 0.0

    # Welch periodogram with Hann window
    nperseg = min(n, int(fs * 2.0))
    freqs, psd = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

    # Mask valid band [0.5, 40.0]
    total_mask = (freqs >= 0.5) & (freqs <= 40.0)
    total_power = np.sum(psd[total_mask]) + 1e-12

    bands = [
        (0.5, 4.0),   # Delta
        (4.0, 8.0),   # Theta
        (8.0, 13.0),  # Alpha
        (13.0, 30.0), # Beta
        (30.0, 40.0)  # Low Gamma
    ]

    rel_powers = []
    for f_low, f_high in bands:
        b_mask = (freqs >= f_low) & (freqs < f_high)
        b_power = np.sum(psd[b_mask])
        rel_powers.append(float(b_power / total_power))

    # Dominant frequency
    dom_freq = float(freqs[total_mask][np.argmax(psd[total_mask])]) if np.any(total_mask) else 0.0

    return np.array(rel_powers, dtype=np.float32), dom_freq


def extract_spectral_entropy(x, fs=256.0):
    """
    Computes Shannon spectral entropy and Wiener entropy (spectral flatness)
    over the passband [0.5, 40.0 Hz].
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 16:
        return 1.0, 1.0

    nperseg = min(n, int(fs * 2.0))
    freqs, psd = signal.welch(x, fs=fs, nperseg=nperseg)
    mask = (freqs >= 0.5) & (freqs <= 40.0)
    psd_band = psd[mask]
    sum_psd = np.sum(psd_band)
    if sum_psd < 1e-12:
        return 1.0, 1.0

    # Normalized PSD as probability density
    p = psd_band / sum_psd
    p_nz = p[p > 1e-12]
    shannon_ent = float(-np.sum(p_nz * np.log2(p_nz)) / np.log2(len(p)))

    # Wiener entropy (geometric mean / arithmetic mean)
    geo_mean = np.exp(np.mean(np.log(psd_band + 1e-12)))
    arith_mean = np.mean(psd_band) + 1e-12
    wiener_ent = float(np.clip(geo_mean / arith_mean, 0.0, 1.0))

    return shannon_ent, wiener_ent


def extract_hjorth_parameters(x):
    """
    Computes full-window Hjorth parameters:
      Activity: var(x)
      Mobility: sqrt(var(dx) / var(x))
      Complexity: Mobility(dx) / Mobility(x)
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return 0.0, 0.0, 0.0

    dx0 = np.diff(x)
    dx1 = np.diff(dx0)

    var0 = float(np.var(x))
    var1 = float(np.var(dx0))
    var2 = float(np.var(dx1))

    activity = var0
    mobility0 = float(np.sqrt(var1 / (var0 + 1e-6)))
    mobility1 = float(np.sqrt(var2 / (var1 + 1e-6)))
    complexity = float(mobility1 / (mobility0 + 1e-6))

    return activity, mobility0, complexity


def extract_higher_order_statistics(x):
    """
    Computes sample kurtosis and skewness.
    Kurtosis is elevated during sharp paroxysmal epileptiform spikes and bursting.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return 0.0, 0.0

    m = np.mean(x)
    std = np.std(x)
    if std < 1e-8:
        return 0.0, 0.0

    z = (x - m) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4) - 3.0)  # Excess kurtosis (normal distribution = 0)

    return kurt, skew


def extract_regularized_bilateral_coherence(ch0, ch1, fs=256.0, shrinkage=0.10):
    """
    Computes regularized mean coherence in the seizure band [2, 16 Hz]
    between bilateral BTE channels.
    Applying Ledoit-Wolf-style shrinkage prevents overfitting to individual recordings.
    """
    ch0 = np.asarray(ch0, dtype=np.float64)
    ch1 = np.asarray(ch1, dtype=np.float64)
    n = min(len(ch0), len(ch1))
    if n < 32:
        return 0.0

    nperseg = min(n, int(fs * 2.0))
    f, cxy = signal.coherence(ch0[:n], ch1[:n], fs=fs, nperseg=nperseg)
    mask = (f >= 2.0) & (f <= 16.0)
    if not np.any(mask):
        return 0.0

    raw_coh = float(np.mean(cxy[mask]))
    # Shrinkage towards median baseline coherence (0.3)
    reg_coh = float((1.0 - shrinkage) * raw_coh + shrinkage * 0.30)
    return reg_coh


def extract_window_evolution_vector(window_2ch, fs=256.0, prev_dom_freq=None):
    """
    Extracts a comprehensive 16-dimensional biophysical evolution vector for a 4.0s window:
      0: Line-Length (differential Ch0 - Ch1)
      1: Band Energy
      2: Rhythmicity Peak Strength (ACF)
      3: Rhythmicity Peak Frequency
      4-8: Relative Band Powers (Delta, Theta, Alpha, Beta, Low-Gamma)
      9: Dominant Frequency (Hz)
      10: Dominant Frequency Temporal Drift (Hz/window) vs prev_dom_freq
      11: Shannon Spectral Entropy
      12: Wiener Entropy (Spectral Flatness)
      13: Hjorth Mobility
      14: Hjorth Complexity
      15: Sample Kurtosis
    """
    arr = np.asarray(window_2ch, dtype=np.float64)
    if arr.ndim == 1:
        sig = arr
        ch0 = arr
        ch1 = arr
    elif arr.ndim == 2:
        if arr.shape[0] >= 2:
            sig = arr[0] - arr[1]  # Bipolar differential derivation
            ch0 = arr[0]
            ch1 = arr[1]
        else:
            sig = arr[0]
            ch0 = arr[0]
            ch1 = arr[0]
    else:
        sig = arr.squeeze()
        ch0 = sig
        ch1 = sig

    # Basic amplitude features
    diff_sig = np.diff(sig)
    line_length = float(np.sum(np.abs(diff_sig)))
    energy = float(np.mean(sig ** 2))

    # Rhythmicity
    rhythm_val, rhythm_freq = extract_rhythmicity_features(sig, fs=fs)

    # Relative band powers & dominant frequency
    rel_powers, dom_freq = extract_relative_band_power(sig, fs=fs)

    # Frequency drift
    freq_drift = float(dom_freq - prev_dom_freq) if prev_dom_freq is not None else 0.0

    # Spectral entropy
    shannon_ent, wiener_ent = extract_spectral_entropy(sig, fs=fs)

    # Hjorth parameters
    _, mobility, complexity = extract_hjorth_parameters(sig)

    # Kurtosis
    kurt, _ = extract_higher_order_statistics(sig)

    vec = [
        line_length,
        energy,
        rhythm_val,
        rhythm_freq,
        rel_powers[0],
        rel_powers[1],
        rel_powers[2],
        rel_powers[3],
        rel_powers[4],
        dom_freq,
        freq_drift,
        shannon_ent,
        wiener_ent,
        mobility,
        complexity,
        kurt
    ]

    return np.array(vec, dtype=np.float32), dom_freq
