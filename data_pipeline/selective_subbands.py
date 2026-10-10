"""
data_pipeline/selective_subbands.py

Adaptive lifting/wavelet processing: instead of always computing full
statistics for every sub-band, check each band's energy first and only
run the full 4-stat extraction on the bands that look informative.

This is a genuine experiment, not a guaranteed win. Log results from
BOTH this version and the original full-processing version (Week 1's
extract_features) side by side using ablation_table.py, and report
whichever one actually wins on your data -- don't assume this helps
before you've measured it.
"""

import numpy as np
import pywt


def band_energy(band):
    """Cheap first-pass check: how much energy is in this sub-band."""
    return np.sum(band ** 2)


def selective_extract_features(window, energy_threshold_percentile=40):
    """
    1. Run the wavelet decomposition (this part is always cheap).
    2. Compute energy per sub-band.
    3. Skip full feature extraction on the lowest-energy bands -- they're
       unlikely to carry seizure-relevant information.
    4. Only compute the full 4-stat feature set on the remaining bands.

    Returns (feature_vector, bands_processed). bands_processed is your
    "we did less computation" evidence -- log it every time.
    """
    signal = window.mean(axis=0)
    coeffs = pywt.wavedec(signal, "db4", level=4)

    energies = [band_energy(b) for b in coeffs]
    threshold = np.percentile(energies, energy_threshold_percentile)

    features = []
    bands_processed = 0
    for band, energy in zip(coeffs, energies):
        if energy >= threshold:
            line_length = np.sum(np.abs(np.diff(band)))
            autocorr = np.correlate(band, band, mode="full")[len(band) - 1]
            autocov = np.cov(band)
            periodogram = np.mean(np.abs(np.fft.fft(band)) ** 2)
            features.extend([line_length, autocorr, autocov, periodogram])
            bands_processed += 1
        else:
            # keep the feature vector a consistent length across windows
            features.extend([0.0, 0.0, 0.0, 0.0])

    return features, bands_processed


if __name__ == "__main__":
    fake_window = np.random.randn(1, 1024)
    feats, n_bands = selective_extract_features(fake_window)
    print(f"Feature vector length: {len(feats)}, bands actually processed: {n_bands} / 5")
    print("Try a few different energy_threshold_percentile values (e.g. 20, 40, 60)")
    print("and compare accuracy vs bands_processed using ablation_table.py")
