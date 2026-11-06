"""
data_pipeline/bilateral_evolution_features.py

Bilateral 72-Dimensional Biophysical Seizure Evolution Feature Extractor:
Processes synchronous 2-channel behind-the-ear (BTE) biopotentials (Ch0: BTE, Ch1: CROSSTop)
over continuous 4.0s sliding windows (1.0s stride).

Structure: 36 features per channel = 72 features per timestep.
Channel c in {0, 1}:
  1-4: Basic time-domain amplitude (Line-Length, Energy, RMS, Variance)
  5-8: 4-level DWT Wavelet Sub-Band Energies (cA4 [delta], cD4 [theta], cD3 [alpha], cD2 [beta, low-weighted])
       (cD1 noise band >32Hz on AD8232 is dropped)
  9-12: 4-level DWT Wavelet Sub-Band Line-Lengths (cA4, cD4, cD3, cD2 [low-weighted])
  13-17: Real FFT Relative Sub-Band Powers (Delta 0.5-4Hz, Theta 4-8Hz, Alpha 8-13Hz, Beta 13-30Hz, Low Gamma 30-40Hz)
  18: Total in-band power (0.5 - 40.0 Hz)
  19: Instantaneous Dominant Frequency (Hz)
  20: Running Dominant Frequency Temporal Drift (vs 15-second trailing median/mean)
  21: Running Dominant Frequency Variance (over 15-second trailing window)
  22: Rhythmicity ACF Peak Prominence in Seizure Band (2 - 15 Hz)
  23: Rhythmicity Peak Frequency (Hz)
  24: Shannon Spectral Entropy (passband [0.5, 40 Hz])
  25: Wiener Spectral Entropy (Spectral Flatness: geometric mean / arithmetic mean)
  26-28: Full-Window Hjorth Parameters (Activity, Mobility, Complexity)
  29-30: Higher-Order Statistics (Excess Kurtosis, Skewness)
  31: Zero-Crossing Rate
  32: Teager-Kaiser Non-linear Energy Operator Mean
  33: Slow-to-Fast Spectral Power Ratio: (Delta + Theta) / (Alpha + Beta)
  34: Sub-band Entropy across 5 relative band powers
  35-36: Cross-Channel Interaction Features:
       Ch0: [35] Inter-channel line-length log-ratio log((LL0+1)/(LL1+1))
            [36] Regularized Bilateral Coherence (2 - 16 Hz, Ledoit-Wolf shrinkage)
       Ch1: [35] Inter-channel energy log-ratio log((E0+1)/(E1+1))
            [36] Bipolar differential line-length fraction LL(Ch0 - Ch1) / (LL0 + LL1 + eps)
"""

import os
import sys
import numpy as np
import pywt

EPS = 1e-12

# Precomputed global constants for 4.0s @ 256 Hz (1024 samples)
_N = 1024
_FS = 256.0
_HANN = np.hanning(_N)
_FREQS = np.fft.rfftfreq(_N, 1.0 / _FS)
_IDX_PASSBAND = np.where((_FREQS >= 0.5) & (_FREQS <= 40.0))[0]
_IDX_DELTA = np.where((_FREQS >= 0.5) & (_FREQS < 4.0))[0]
_IDX_THETA = np.where((_FREQS >= 4.0) & (_FREQS < 8.0))[0]
_IDX_ALPHA = np.where((_FREQS >= 8.0) & (_FREQS < 13.0))[0]
_IDX_BETA = np.where((_FREQS >= 13.0) & (_FREQS < 30.0))[0]
_IDX_GAMMA = np.where((_FREQS >= 30.0) & (_FREQS <= 40.0))[0]
_IDX_COH = np.where((_FREQS >= 2.0) & (_FREQS <= 16.0))[0]
_LAG_MIN = max(1, int(_FS / 15.0))
_LAG_MAX = min(_N - 1, int(_FS / 2.0))
_LOG2_5 = np.log2(5.0)


def extract_single_channel_features(
    x,
    fs=256.0,
    prev_dom_freqs=None
):
    """
    Extracts 34 core biophysical features for a single 4.0s EEG channel.
    Returns:
      core_feats: (34,) float32
      dom_f: float
      fx: complex rfft array for fast coherence reuse
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 16:
        return np.zeros(34, dtype=np.float32), 0.0, np.zeros(N // 2 + 1, dtype=np.complex128)

    # 1-4. Basic amplitude & variability
    diff_x = x[1:] - x[:-1]
    ll = float(np.sum(np.abs(diff_x)))
    energy = float(np.mean(x ** 2))
    rms = float(np.sqrt(energy))
    var = float(np.var(x))

    # 5-12. 4-Level DWT (Daubechies 'db4')
    try:
        cA4, cD4, cD3, cD2, _ = pywt.wavedec(x, "db4", level=4)
        e_cA4 = float(np.mean(cA4 ** 2))
        e_cD4 = float(np.mean(cD4 ** 2))
        e_cD3 = float(np.mean(cD3 ** 2))
        e_cD2 = float(np.mean(cD2 ** 2)) * 0.25

        ll_cA4 = float(np.sum(np.abs(cA4[1:] - cA4[:-1])))
        ll_cD4 = float(np.sum(np.abs(cD4[1:] - cD4[:-1])))
        ll_cD3 = float(np.sum(np.abs(cD3[1:] - cD3[:-1])))
        ll_cD2 = float(np.sum(np.abs(cD2[1:] - cD2[:-1]))) * 0.25
    except Exception:
        e_cA4 = e_cD4 = e_cD3 = e_cD2 = 0.0
        ll_cA4 = ll_cD4 = ll_cD3 = ll_cD2 = 0.0

    # 13-19. Real FFT Relative Sub-Band Powers & Dominant Frequency
    hann = _HANN if N == _N else np.hanning(N)
    freqs = _FREQS if N == _N else np.fft.rfftfreq(N, 1.0 / fs)
    idx_pb = _IDX_PASSBAND if N == _N else np.where((freqs >= 0.5) & (freqs <= 40.0))[0]

    x_dm = x - np.mean(x)
    fx = np.fft.rfft(x_dm * hann)
    psd_all = np.abs(fx) ** 2

    if len(idx_pb) > 0:
        psd_band = psd_all[idx_pb]
        tot_power = float(np.sum(psd_band)) + EPS

        if N == _N:
            p0 = float(np.sum(psd_all[_IDX_DELTA])) / tot_power
            p1 = float(np.sum(psd_all[_IDX_THETA])) / tot_power
            p2 = float(np.sum(psd_all[_IDX_ALPHA])) / tot_power
            p3 = float(np.sum(psd_all[_IDX_BETA])) / tot_power
            p4 = float(np.sum(psd_all[_IDX_GAMMA])) / tot_power
        else:
            p0 = float(np.sum(psd_all[(freqs >= 0.5) & (freqs < 4.0)])) / tot_power
            p1 = float(np.sum(psd_all[(freqs >= 4.0) & (freqs < 8.0)])) / tot_power
            p2 = float(np.sum(psd_all[(freqs >= 8.0) & (freqs < 13.0)])) / tot_power
            p3 = float(np.sum(psd_all[(freqs >= 13.0) & (freqs < 30.0)])) / tot_power
            p4 = float(np.sum(psd_all[(freqs >= 30.0) & (freqs <= 40.0)])) / tot_power

        dom_f = float(freqs[idx_pb][np.argmax(psd_band)])
    else:
        tot_power = EPS
        p0 = p1 = p2 = p3 = p4 = 0.2
        dom_f = 0.0

    # 20-21. Running Dominant Frequency Temporal Drift & Variance
    if prev_dom_freqs is not None and len(prev_dom_freqs) > 0:
        drift = float(dom_f - np.mean(prev_dom_freqs))
        f_var = float(np.var(prev_dom_freqs))
    else:
        drift = 0.0
        f_var = 0.0

    # 22-23. Rhythmicity Autocorrelation Peak in 2 - 15 Hz
    vx = np.var(x_dm)
    if vx > EPS:
        n_fft = 2 ** int(np.ceil(np.log2(2 * N - 1)))
        f_rx = np.fft.rfft(x_dm, n=n_fft)
        rx = np.fft.irfft(f_rx * np.conj(f_rx), n=n_fft)[:N]
        rx_norm = rx / (rx[0] + EPS)
        lag_min = _LAG_MIN if N == _N else max(1, int(fs / 15.0))
        lag_max = _LAG_MAX if N == _N else min(N - 1, int(fs / 2.0))
        if lag_max > lag_min:
            band_acf = rx_norm[lag_min:lag_max]
            p_idx = np.argmax(band_acf)
            rhythm_val = float(np.clip(band_acf[p_idx], -1.0, 1.0))
            p_lag = lag_min + p_idx
            rhythm_freq = float(fs / p_lag)
        else:
            rhythm_val, rhythm_freq = 0.0, 0.0
    else:
        rhythm_val, rhythm_freq = 0.0, 0.0

    # 24-25. Spectral Entropies
    p_norm = psd_band / tot_power
    p_nz = p_norm[p_norm > EPS]
    sh_ent = float(-np.sum(p_nz * np.log2(p_nz)) / np.log2(max(2, len(p_norm))))
    geo_mean = np.exp(np.mean(np.log(psd_band + EPS)))
    arith_mean = np.mean(psd_band) + EPS
    wiener_ent = float(np.clip(geo_mean / arith_mean, 0.0, 1.0))

    # 26-28. Hjorth Parameters
    dx0 = diff_x
    dx1 = dx0[1:] - dx0[:-1]
    v0, v1, v2 = var, float(np.var(dx0)), float(np.var(dx1))
    act = v0
    mob = float(np.sqrt(v1 / (v0 + EPS)))
    comp = float(np.sqrt(v2 / (v1 + EPS)) / (mob + EPS))

    # 29-31. Higher-Order Statistics & Zero-Crossing Rate
    std = float(np.sqrt(var))
    if std > EPS:
        z = x_dm / std
        kurt = float(np.clip(np.mean(z ** 4) - 3.0, -10.0, 50.0))
        skew = float(np.clip(np.mean(z ** 3), -10.0, 10.0))
    else:
        kurt, skew = 0.0, 0.0
    zcr = float(np.mean(np.abs(np.sign(x_dm[1:]) - np.sign(x_dm[:-1])) > 0))

    # 32. Teager-Kaiser Non-linear Energy Operator Mean
    teager = x[1:-1] ** 2 - x[:-2] * x[2:]
    teager_mean = float(np.mean(teager))

    # 33. Slow-to-Fast Spectral Power Ratio: (Delta + Theta) / (Alpha + Beta)
    slow_ratio = float((p0 + p1) / (p2 + p3 + EPS))

    # 34. Sub-band Spectral Entropy
    sb_p = np.array([p0, p1, p2, p3, p4], dtype=np.float64) + EPS
    sb_p = sb_p / np.sum(sb_p)
    sb_ent = float(-np.sum(sb_p * np.log2(sb_p)) / _LOG2_5)

    core_feats = [
        ll, energy, rms, var,
        e_cA4, e_cD4, e_cD3, e_cD2,
        ll_cA4, ll_cD4, ll_cD3, ll_cD2,
        p0, p1, p2, p3, p4,
        tot_power, dom_f, drift, f_var,
        rhythm_val, rhythm_freq,
        sh_ent, wiener_ent,
        act, mob, comp,
        kurt, skew, zcr,
        teager_mean, slow_ratio, sb_ent
    ]
    return np.array(core_feats, dtype=np.float32), dom_f, fx


def extract_regularized_coherence(sig0, sig1, fs=256.0, N=1024, shrinkage=0.15):
    """
    Computes regularized bilateral coherence in [2.0, 16.0 Hz] with frequency
    smoothing and Ledoit-Wolf shrinkage. Supports both complex rfft spectra and
    raw time-domain signals.
    """
    if np.iscomplexobj(sig0):
        fx0, fx1 = sig0, sig1
    else:
        hann = _HANN if len(sig0) == _N else np.hanning(len(sig0))
        fx0 = np.fft.rfft((sig0 - np.mean(sig0)) * hann)
        fx1 = np.fft.rfft((sig1 - np.mean(sig1)) * hann)
        N = len(sig0)

    idx_coh = _IDX_COH if N == _N else np.where((np.fft.rfftfreq(N, 1.0 / fs) >= 2.0) & (np.fft.rfftfreq(N, 1.0 / fs) <= 16.0))[0]
    if len(idx_coh) == 0:
        return 0.30

    s01 = fx0[idx_coh] * np.conj(fx1[idx_coh])
    s00 = np.abs(fx0[idx_coh]) ** 2
    s11 = np.abs(fx1[idx_coh]) ** 2

    k = min(5, len(s01))
    if k > 1:
        kernel = np.ones(k) / k
        s01_sm = np.convolve(s01, kernel, mode="same")
        s00_sm = np.convolve(s00, kernel, mode="same")
        s11_sm = np.convolve(s11, kernel, mode="same")
    else:
        s01_sm, s00_sm, s11_sm = s01, s00, s11

    denom = s00_sm * s11_sm + EPS
    coh_profile = np.clip(np.abs(s01_sm) ** 2 / denom, 0.0, 1.0)
    raw_coh = float(np.mean(coh_profile))
    return float(np.clip((1.0 - shrinkage) * raw_coh + shrinkage * 0.30, 0.0, 1.0))


def extract_bilateral_72d_window(
    w_2ch,
    fs=256.0,
    dom_history_ch0=None,
    dom_history_ch1=None
):
    """
    Extracts 72 biophysical features from a 2-channel 4.0s window:
      Ch0: 34 core + [Inter-channel LL log-ratio, Regularized Bilateral Coherence] = 36
      Ch1: 34 core + [Inter-channel Energy log-ratio, Bipolar Differential LL fraction] = 36
      Combined = 72 dimensions.
    """
    arr = np.asarray(w_2ch, dtype=np.float64)
    if arr.ndim == 1 or arr.shape[0] < 2:
        ch0 = arr.squeeze()
        ch1 = ch0
    else:
        ch0 = arr[0]
        ch1 = arr[1]

    N = len(ch0)

    # Extract 34 core features per channel
    feats0, dom0, fx0 = extract_single_channel_features(
        ch0, fs=fs, prev_dom_freqs=dom_history_ch0
    )
    feats1, dom1, fx1 = extract_single_channel_features(
        ch1, fs=fs, prev_dom_freqs=dom_history_ch1
    )

    ll0, e0 = float(feats0[0]), float(feats0[1])
    ll1, e1 = float(feats1[0]), float(feats1[1])

    # Cross-channel interactions
    ll_ratio = float(np.log((ll0 + 1.0) / (ll1 + 1.0)))
    e_ratio = float(np.log((e0 + 1.0) / (e1 + 1.0)))

    reg_coh = extract_regularized_coherence(fx0, fx1, fs=fs, N=N, shrinkage=0.15)

    diff_sig = ch0 - ch1
    diff_ll = float(np.sum(np.abs(diff_sig[1:] - diff_sig[:-1])))
    diff_ll_frac = float(diff_ll / (ll0 + ll1 + EPS))

    # Append 2 cross-channel features per channel
    vec0 = np.concatenate([feats0, [ll_ratio, reg_coh]])
    vec1 = np.concatenate([feats1, [e_ratio, diff_ll_frac]])

    out_72d = np.concatenate([vec0, vec1]).astype(np.float32)
    return out_72d, dom0, dom1


def extract_recording_features(
    raw_2ch,
    fs=256.0,
    window_sec=4.0,
    stride_sec=1.0,
    history_len=15
):
    """
    Extracts synchronous 72-D temporal features across an entire continuous recording.
    Maintains running history of dominant frequency (15s) within this recording.
    Returns:
      feats: (N_windows, 72)
      w_times: (N_windows,)
    """
    n_samples = raw_2ch.shape[1]
    win_len = int(window_sec * fs)
    step = int(stride_sec * fs)
    if n_samples < win_len:
        return np.zeros((0, 72), dtype=np.float32), np.zeros(0, dtype=np.float64)

    n_windows = (n_samples - win_len) // step + 1
    feats = np.zeros((n_windows, 72), dtype=np.float32)
    w_times = np.zeros(n_windows, dtype=np.float64)

    dom_hist0 = []
    dom_hist1 = []

    for i in range(n_windows):
        st = i * step
        en = st + win_len
        w = raw_2ch[:, st:en]
        t_st = st / fs
        w_times[i] = t_st

        f_vec, dom0, dom1 = extract_bilateral_72d_window(
            w, fs=fs,
            dom_history_ch0=dom_hist0,
            dom_history_ch1=dom_hist1
        )
        feats[i] = f_vec

        dom_hist0.append(dom0)
        dom_hist1.append(dom1)
        if len(dom_hist0) > history_len:
            dom_hist0.pop(0)
            dom_hist1.pop(0)

    return feats, w_times
