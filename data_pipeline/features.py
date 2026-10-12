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
    line_length = np.sum(np.abs(np.diff(band)))
    autocorr = np.correlate(band, band, mode="full")[len(band) - 1]
    autocov = np.cov(band)
    periodogram = np.mean(np.abs(np.fft.fft(band)) ** 2)
    return [line_length, autocorr, autocov, periodogram]


def dwt_features_flat(window):
    """One flat feature vector per window -- for the Random Forest baseline."""
    signal = window.mean(axis=0)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    features = []
    for band in coeffs:
        features.extend(_band_stats(band))
    return features


def dwt_features_sequential(window):
    """(n_bands, 4) array -- one row of 4 stats per sub-band, a 5-step sequence."""
    signal = window.mean(axis=0)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    return np.array([_band_stats(band) for band in coeffs])


def selective_dwt_features_sequential(window, energy_threshold_percentile=40):
    """
    Same as dwt_features_sequential, but zeroes out low-energy sub-bands
    instead of computing full stats for them. Returns the sequence PLUS
    how many bands were actually processed -- your "less computation"
    evidence for the ablation table.
    """
    signal = window.mean(axis=0)
    coeffs = pywt.wavedec(signal, "db4", level=4)
    energies = [np.sum(b ** 2) for b in coeffs]
    threshold = np.percentile(energies, energy_threshold_percentile)

    rows = []
    bands_processed = 0
    for band, energy in zip(coeffs, energies):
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