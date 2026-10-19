"""
data_pipeline/channel_features.py

Explicit Bilateral Channel Handling and Inter-Channel Spatial Feature Extraction.

Addresses the limitation of naive channel averaging by explicitly extracting:
1. Sub-band Asymmetry Index (ASI):
       ASI_t = (E_{L, t} - E_{R, t}) / (E_{L, t} + E_{R, t} + eps)
   Captures unilateral focal seizure onsets and lateralized ictal discharges
   (crucial for ear-EEG biopotentials across T7-P7 and T8-P8).
2. Sub-band Coherence / Cross-Correlation:
       r_t = Pearson Correlation(C_{L, t}, C_{R, t})
   Differentiates bilateral synchronous generalized epileptiform spikes (high coherence)
   from asymmetric movement/chewing muscle artifacts (low or discordant coherence).
3. Mode options:
   - 'joint': (5, 6) matrix per window [mean_LL, mean_Energy, mean_Mobility, mean_ZCR, ASI, Coherence]
   - 'split': (5, 10) matrix per window [4 left features, 4 right features, ASI, Coherence]
"""

import numpy as np
import pywt
from data_pipeline.features import _band_stats, _get_1d_signal


def compute_band_coherence(band_left, band_right, eps=1e-8):
    """
    Computes zero-lag normalized cross-correlation / Pearson correlation
    between corresponding DWT sub-band coefficients of left and right channels.
    """
    x = np.asarray(band_left, dtype=np.float64)
    y = np.asarray(band_right, dtype=np.float64)
    if len(x) != len(y) or len(x) <= 1:
        return 0.0

    x_zm = x - np.mean(x)
    y_zm = y - np.mean(y)

    norm_x = np.sqrt(np.sum(x_zm ** 2))
    norm_y = np.sqrt(np.sum(y_zm ** 2))

    if norm_x < eps or norm_y < eps:
        return 0.0

    corr = float(np.sum(x_zm * y_zm) / (norm_x * norm_y + eps))
    return float(np.clip(corr, -1.0, 1.0))


def compute_asymmetry_index(stat_left, stat_right, eps=1e-8):
    """
    Computes normalized asymmetry index:
        ASI = (L - R) / (L + R + eps)
    Values range from -1.0 (purely right-lateralized) to +1.0 (purely left-lateralized).
    Zero indicates perfectly symmetric background.
    """
    l = float(stat_left)
    r = float(stat_right)
    denom = abs(l) + abs(r) + eps
    return float(np.clip((l - r) / denom, -1.0, 1.0))


def dwt_features_bilateral(
    window_2ch,
    wavelet="db4",
    level=4,
    finest_first=True,
    mode="joint"
):
    """
    Extracts multi-channel sequential DWT features across bilateral channels.

    Args:
        window_2ch: ndarray of shape (2, N_samples) or (N_channels, N_samples)
                    Channel 0 is Left (e.g., T7-P7), Channel 1 is Right (e.g., T8-P8).
        wavelet: Wavelet family (default 'db4' to match Cortex-M4 firmware)
        level: DWT decomposition depth (default 4)
        finest_first: If True, steps ordered Level 1 (step 0) -> Level 4 approx (step 4)
        mode:
          - 'joint': returns (5, 6) array: [mean_LL, mean_Energy, mean_Mobility, mean_ZCR, ASI_energy, Coherence]
          - 'split': returns (5, 10) array: [4 Left stats, 4 Right stats, ASI_energy, Coherence]

    Returns:
        ndarray of shape (5, 6) or (5, 10).
    """
    arr = np.asarray(window_2ch, dtype=np.float64)
    if arr.ndim == 1:
        # Single channel fallback: replicate channel with 0 asymmetry and 1.0 coherence
        sig_l = _get_1d_signal(arr)
        sig_r = sig_l.copy()
    elif arr.shape[0] < 2:
        sig_l = _get_1d_signal(arr[0])
        sig_r = sig_l.copy()
    else:
        sig_l = _get_1d_signal(arr[0])
        sig_r = _get_1d_signal(arr[1])

    coeffs_l = pywt.wavedec(sig_l, wavelet, level=level)
    coeffs_r = pywt.wavedec(sig_r, wavelet, level=level)

    # pywt returns [cA4, cD4, cD3, cD2, cD1]
    if finest_first:
        coeffs_l = list(reversed(coeffs_l))
        coeffs_r = list(reversed(coeffs_r))

    steps = len(coeffs_l)
    rows = []

    for t in range(steps):
        band_l = coeffs_l[t]
        band_r = coeffs_r[t]

        stats_l = _band_stats(band_l)  # [LL, Energy, Mobility, ZCR]
        stats_r = _band_stats(band_r)

        asi_energy = compute_asymmetry_index(stats_l[1], stats_r[1])
        coherence = compute_band_coherence(band_l, band_r)

        if mode == "joint":
            mean_stats = [
                0.5 * (stats_l[i] + stats_r[i]) for i in range(4)
            ]
            row = mean_stats + [asi_energy, coherence]
        elif mode == "split":
            row = stats_l + stats_r + [asi_energy, coherence]
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'joint' or 'split'.")

        rows.append(row)

    return np.asarray(rows, dtype=np.float32)
