/*
  ==============================================================================
  firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h

  Cortex-M4F Production Implementation of:
  1. 1024-Sample Sliding Ring Buffer with 256-Sample Stride (4.0s Window @ 256 Hz):
     - Maintains 1024 samples (4.0 seconds @ 256 Hz) in RAM circular buffers.
     - Advances with 256 samples (1.0 second) evaluation stride.
     - Unrolls in chronological order for multiresolution wavelet analysis.
  2. True 5-Level Daubechies-4 (db4) Discrete Wavelet Transform (DWT):
     - Exact multiresolution filter bank matching PyWavelets wavedec(x, 'db4', level=4).
     - Sub-bands: cD1 (64-128 Hz), cD2 (32-64 Hz), cD3 (16-32 Hz), cD4 (8-16 Hz), cA4 (0-8 Hz).
     - Computes per-sub-band line length: sum_{i=1}^{N-1} |b[i] - b[i-1]|.
     - Extracts max sub-band line length across the 5 bands for Channel 0 and Channel 1.
  3. Constant-Memory Streaming Robust Normalizer (P^2 Quantile Estimator):
     - Constant O(1) RAM: 5 marker heights + 5 positions = ~40 bytes per channel.
     - Tracks running Median and MAD without storing a historical FIFO buffer.
     - Standardizes biopotential line length to clinical z-scores: z = (x - med) / (1.4826 * mad).
  4. Electrode-Contact State Machine:
     - Senses AD8232 LO+ / LO- lead-off GPIOs and 12-bit SAADC rail saturation.
     - Freezes running baseline and suppresses false alarms during lead-off and saturation.
     - Note: Architectural safety interlock validated on synthetic rail injections;
       common 6-pin breakout boards do not route Fast-Restore (FR, pin 15).
  5. Dual-Channel Biophysical Thresholding with Temporal Persistence:
     - Ingests true biopotential line length: s = max(z0, z1).
     - Emits alarm when s >= threshold for consecutive evaluation strides.
  ==============================================================================
*/

#pragma once

#if defined(ARDUINO)
  #include <Arduino.h>
#else
  #include <stdint.h>
  #include <stdbool.h>
  #include <string.h>
  #include <math.h>
#endif

// --- Cycle Counter Register Definitions for ARM Cortex-M4F ---
#if defined(__arm__) || defined(ARDUINO)
  #ifndef DWT_CTRL
  #define DWT_CTRL   (*(volatile uint32_t*)0xE0001000)
  #define DWT_CYCCNT (*(volatile uint32_t*)0xE0001004)
  #define DEMCR      (*(volatile uint32_t*)0xE000EDFC)
  #endif
#else
  static volatile uint32_t DWT_CYCCNT = 0;
  static volatile uint32_t DWT_CTRL = 0;
  static volatile uint32_t DEMCR = 0;
#endif

// ==============================================================================
// 1. Sliding Ring Buffer: 1024-sample window (4.0s @ 256 Hz) with 256 stride (1.0s)
// ==============================================================================
#define DWT_WINDOW_SAMPLES 1024
#define DWT_STRIDE_SAMPLES 256
#define DWT_NUM_BANDS      5

typedef struct {
    int16_t buffer[DWT_WINDOW_SAMPLES];
    int write_idx;
    int count;
    float dc_bias; // Dynamic midscale bias (nominally 2048.0 counts)
} SlidingRingBuffer;

static inline void ring_buffer_init(SlidingRingBuffer* rb) {
    memset(rb->buffer, 0, sizeof(rb->buffer));
    rb->write_idx = 0;
    rb->count = 0;
    rb->dc_bias = 2048.0f;
}

static inline void ring_buffer_calibrate_midscale(SlidingRingBuffer* rb) {
    if (rb->count == 0) return;
    int n = rb->count;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += (float)rb->buffer[i];
    }
    rb->dc_bias = sum / (float)n;
}

static inline void ring_buffer_update_midscale_slow(SlidingRingBuffer* rb, float alpha) {
    if (rb->count == 0) return;
    int prev = (rb->write_idx - 1 + DWT_WINDOW_SAMPLES) % DWT_WINDOW_SAMPLES;
    rb->dc_bias = (1.0f - alpha) * rb->dc_bias + alpha * (float)rb->buffer[prev];
}

static inline void ring_buffer_push(SlidingRingBuffer* rb, int16_t sample) {
    rb->buffer[rb->write_idx] = sample;
    rb->write_idx = (rb->write_idx + 1) % DWT_WINDOW_SAMPLES;
    if (rb->count < DWT_WINDOW_SAMPLES) {
        rb->count++;
    }
}

static inline void ring_buffer_push_stride(SlidingRingBuffer* rb, const int16_t* samples, int n_samples) {
    for (int i = 0; i < n_samples; i++) {
        ring_buffer_push(rb, samples[i]);
    }
}

static inline void ring_buffer_extract_ordered(const SlidingRingBuffer* rb, float* out_uv) {
    int start = (rb->count < DWT_WINDOW_SAMPLES) ? 0 : rb->write_idx;
    for (int i = 0; i < DWT_WINDOW_SAMPLES; i++) {
        int idx = (start + i) % DWT_WINDOW_SAMPLES;
        // Convert 12-bit SAADC count to input-referred uV with dynamic calibrated midscale
        // V_diff = (count - dc_bias) * (3.3V / 4096) / 1100 * 1e6 = count * 0.732421875 uV
        out_uv[i] = ((float)rb->buffer[idx] - rb->dc_bias) * 0.732421875f;
    }
}

// ==============================================================================
// 1b. Configurable Digital Biquad Notch Filter (50 Hz / 60 Hz at fs = 256 Hz)
// ==============================================================================
typedef enum {
    NOTCH_OFF = 0,
    NOTCH_50HZ = 50,
    NOTCH_60HZ = 60
} NotchFilterMode;

typedef struct {
    float b0, b1, b2;
    float a1, a2;
    float x1, x2;
    float y1, y2;
    NotchFilterMode mode;
} BiquadNotchFilter;

static inline void notch_filter_init(BiquadNotchFilter* nf, NotchFilterMode mode) {
    memset(nf, 0, sizeof(BiquadNotchFilter));
    nf->mode = mode;
    if (mode == NOTCH_50HZ) {
        // Direct Form I biquad coefficients at fs=256 Hz, Q=10 (50 Hz mains rejection)
        nf->b0 = 0.95503941f;
        nf->b1 = -0.64348574f;
        nf->b2 = 0.95503941f;
        nf->a1 = -0.64348574f;
        nf->a2 = 0.91007883f;
    } else if (mode == NOTCH_60HZ) {
        // Direct Form I biquad coefficients at fs=256 Hz, Q=10 (60 Hz mains rejection)
        nf->b0 = 0.95259938f;
        nf->b1 = -0.18674213f;
        nf->b2 = 0.95259938f;
        nf->a1 = -0.18674213f;
        nf->a2 = 0.90519877f;
    } else {
        nf->b0 = 1.0f;
        nf->b1 = 0.0f;
        nf->b2 = 0.0f;
        nf->a1 = 0.0f;
        nf->a2 = 0.0f;
    }
}

static inline float notch_filter_step(BiquadNotchFilter* nf, float x) {
    if (nf->mode == NOTCH_OFF) return x;
    float y = nf->b0 * x + nf->b1 * nf->x1 + nf->b2 * nf->x2 - nf->a1 * nf->y1 - nf->a2 * nf->y2;
    nf->x2 = nf->x1;
    nf->x1 = x;
    nf->y2 = nf->y1;
    nf->y1 = y;
    return y;
}

static inline void notch_filter_process_window(BiquadNotchFilter* nf, float* buffer, int n) {
    if (nf->mode == NOTCH_OFF) return;
    for (int i = 0; i < n; i++) {
        buffer[i] = notch_filter_step(nf, buffer[i]);
    }
}

// ==============================================================================
// 2. True 5-Level Daubechies-4 (db4) Discrete Wavelet Transform
// ==============================================================================
static const float DB4_LO[8] = {
    -0.010597401785069032f, 0.0328830116668852f, 0.030841381835560764f, -0.18703481171909309f,
    -0.027983769416859854f, 0.6308807679298589f, 0.7148465705529157f, 0.2303778133088965f
};

static const float DB4_HI[8] = {
    -0.2303778133088965f, 0.7148465705529157f, -0.6308807679298589f, -0.027983769416859854f,
     0.18703481171909309f, 0.030841381835560764f, -0.0328830116668852f, -0.010597401785069032f
};

// Half-sample symmetric extension indexing (matches PyWavelets mode='symmetric' exactly)
static inline float get_symmetric_pad(const float* sig, int n, int p) {
    if (p < 7) {
        return sig[6 - p];
    } else if (p < 7 + n) {
        return sig[p - 7];
    } else {
        int excess = p - (7 + n);
        return sig[n - 1 - excess];
    }
}

static inline void dwt_decomposition_step(
    const float* in_sig,
    int in_len,
    float* out_cA,
    float* out_cD,
    int* out_len
) {
    int o_len = (in_len + 8 - 1) / 2;
    *out_len = o_len;
    for (int k = 0; k < o_len; k++) {
        float s_lo = 0.0f;
        float s_hi = 0.0f;
        for (int j = 0; j < 8; j++) {
            int p = 2 * k + 8 - j;
            float val = get_symmetric_pad(in_sig, in_len, p);
            s_lo += val * DB4_LO[j];
            s_hi += val * DB4_HI[j];
        }
        out_cA[k] = s_lo;
        out_cD[k] = s_hi;
    }
}

static inline float compute_band_line_length(const float* band, int n) {
    if (n <= 1) return 0.0f;
    float sum_diff = 0.0f;
    for (int i = 1; i < n; i++) {
        sum_diff += fabsf(band[i] - band[i - 1]);
    }
    return sum_diff;
}

// Scale Note:
// - compute_window_dwt_line_length() produces sum_{i=1}^{N-1} |b[i] - b[i-1]| in linear uV
//   units (~10^3 - 10^5 on SeizeIT2 BTE EEG), so MAD >> 1.0 and AURA_NORMALIZER_MAD_FLOOR = 1.0f
//   matches firmware deployment scale without attenuating biological SNR.
// - compute_window_line_length() outputs mean ADC count diff per sample (counts/sample).
// - Python offline benchmarks operating on log10-compressed multi_patient_data.npy features
//   (typical MAD ~0.05 - 0.15) explicitly override mad_floor=1e-4 to match their feature scale.
static inline void compute_window_dwt_line_length(
    const float* sig_window_1024,
    float* out_subband_ll,
    float* out_max_ll
) {
    // Static scratch buffers in BSS (zero stack overhead on Cortex-M4F)
    static float s_cA_buf1[515];
    static float s_cD_buf1[515];
    static float s_cA_buf2[261];
    static float s_cD_buf2[261];
    static float s_cA_buf3[134];
    static float s_cD_buf3[134];
    static float s_cA_buf4[70];
    static float s_cD_buf4[70];

    int l1, l2, l3, l4;
    // Level 1: in 1024 -> cA1 (515), cD1 (515) -> Band 0: cD1 (64-128 Hz)
    dwt_decomposition_step(sig_window_1024, 1024, s_cA_buf1, s_cD_buf1, &l1);
    out_subband_ll[0] = compute_band_line_length(s_cD_buf1, l1);

    // Level 2: in cA1 (515) -> cA2 (261), cD2 (261) -> Band 1: cD2 (32-64 Hz)
    dwt_decomposition_step(s_cA_buf1, l1, s_cA_buf2, s_cD_buf2, &l2);
    out_subband_ll[1] = compute_band_line_length(s_cD_buf2, l2);

    // Level 3: in cA2 (261) -> cA3 (134), cD3 (134) -> Band 2: cD3 (16-32 Hz)
    dwt_decomposition_step(s_cA_buf2, l2, s_cA_buf3, s_cD_buf3, &l3);
    out_subband_ll[2] = compute_band_line_length(s_cD_buf3, l3);

    // Level 4: in cA3 (134) -> cA4 (70), cD4 (70) -> Band 3: cD4 (8-16 Hz), Band 4: cA4 (0-8 Hz)
    dwt_decomposition_step(s_cA_buf3, l3, s_cA_buf4, s_cD_buf4, &l4);
    out_subband_ll[3] = compute_band_line_length(s_cD_buf4, l4);
    out_subband_ll[4] = compute_band_line_length(s_cA_buf4, l4);

    float max_v = out_subband_ll[0];
    for (int i = 1; i < 5; i++) {
        if (out_subband_ll[i] > max_v) max_v = out_subband_ll[i];
    }
    *out_max_ll = max_v;
}

// Broadband line-length calculation helper for comparison / lightweight baseline
static inline void compute_window_line_length(
    const int16_t* ch0_samples,
    const int16_t* ch1_samples,
    int n_samples,
    float* ll_ch0,
    float* ll_ch1,
    uint16_t* min_adc_out,
    uint16_t* max_adc_out
) {
    if (n_samples <= 1) {
        *ll_ch0 = 0.0f;
        *ll_ch1 = 0.0f;
        *min_adc_out = 2048;
        *max_adc_out = 2048;
        return;
    }

    float sum_diff0 = 0.0f;
    float sum_diff1 = 0.0f;
    uint16_t min_v = 4095;
    uint16_t max_v = 0;

    int16_t prev0 = ch0_samples[0];
    int16_t prev1 = ch1_samples[0];

    if ((uint16_t)prev0 < min_v) min_v = (uint16_t)prev0;
    if ((uint16_t)prev0 > max_v) max_v = (uint16_t)prev0;
    if ((uint16_t)prev1 < min_v) min_v = (uint16_t)prev1;
    if ((uint16_t)prev1 > max_v) max_v = (uint16_t)prev1;

    for (int i = 1; i < n_samples; i++) {
        int16_t curr0 = ch0_samples[i];
        int16_t curr1 = ch1_samples[i];

        sum_diff0 += fabsf((float)(curr0 - prev0));
        sum_diff1 += fabsf((float)(curr1 - prev1));

        if ((uint16_t)curr0 < min_v) min_v = (uint16_t)curr0;
        if ((uint16_t)curr0 > max_v) max_v = (uint16_t)curr0;
        if ((uint16_t)curr1 < min_v) min_v = (uint16_t)curr1;
        if ((uint16_t)curr1 > max_v) max_v = (uint16_t)curr1;

        prev0 = curr0;
        prev1 = curr1;
    }

    *ll_ch0 = sum_diff0 / (float)(n_samples - 1);
    *ll_ch1 = sum_diff1 / (float)(n_samples - 1);
    *min_adc_out = min_v;
    *max_adc_out = max_v;
}

// ==============================================================================
// 3. Constant-Memory P^2 Streaming Quantile Estimator (Jain & Chlamtac 1985)
// ==============================================================================
typedef struct {
    float p;             // Target quantile (e.g., 0.5f for median)
    float q[5];          // Marker heights
    int n[5];            // Marker positions
    float n_prime[5];    // Desired marker positions
    float dn_prime[5];   // Desired position increments
    int count;           // Observations ingested
    bool initialized;
} P2Estimator;

static inline void p2_init(P2Estimator* est, float p) {
    est->p = p;
    est->count = 0;
    est->initialized = false;
    for (int i = 0; i < 5; i++) {
        est->q[i] = 0.0f;
        est->n[i] = 0;
        est->n_prime[i] = 0.0f;
        est->dn_prime[i] = 0.0f;
    }
}

static inline float p2_parabolic(const P2Estimator* est, int i, int step) {
    float d = (float)step;
    float n0 = (float)est->n[i - 1];
    float n1 = (float)est->n[i];
    float n2 = (float)est->n[i + 1];
    float q0 = est->q[i - 1];
    float q1 = est->q[i];
    float q2 = est->q[i + 1];
    float term1 = d / (n2 - n0);
    float term2 = (n1 - n0 + d) * (q2 - q1) / (n2 - n1);
    float term3 = (n2 - n1 - d) * (q1 - q0) / (n1 - n0);
    return q1 + term1 * (term2 + term3);
}

static inline float p2_linear(const P2Estimator* est, int i, int step) {
    float d = (float)step;
    float q_target = est->q[i + step];
    return est->q[i] + d * (q_target - est->q[i]) / (float)(est->n[i + step] - est->n[i]);
}

static inline float p2_update(P2Estimator* est, float x) {
    if (est->count < 5) {
        est->q[est->count] = x;
        est->count++;
        if (est->count == 5) {
            // Insertion sort for initial 5 elements
            for (int i = 0; i < 4; i++) {
                for (int j = i + 1; j < 5; j++) {
                    if (est->q[i] > est->q[j]) {
                        float tmp = est->q[i];
                        est->q[i] = est->q[j];
                        est->q[j] = tmp;
                    }
                }
            }
            for (int i = 0; i < 5; i++) {
                est->n[i] = i + 1;
            }
            est->n_prime[0] = 1.0f;
            est->n_prime[1] = 1.0f + 2.0f * est->p;
            est->n_prime[2] = 1.0f + 4.0f * est->p;
            est->n_prime[3] = 3.0f + 2.0f * est->p;
            est->n_prime[4] = 5.0f;

            est->dn_prime[0] = 0.0f;
            est->dn_prime[1] = est->p / 2.0f;
            est->dn_prime[2] = est->p;
            est->dn_prime[3] = (1.0f + est->p) / 2.0f;
            est->dn_prime[4] = 1.0f;
            est->initialized = true;
        }
        return est->q[est->count - 1];
    }

    // 1. Find cell k
    int k = 0;
    if (x < est->q[0]) {
        est->q[0] = x;
        k = 0;
    } else if (x >= est->q[4]) {
        est->q[4] = x;
        k = 3;
    } else {
        for (int i = 0; i < 4; i++) {
            if (est->q[i] <= x && x < est->q[i + 1]) {
                k = i;
                break;
            }
        }
    }

    // 2. Increment positions
    for (int i = k + 1; i < 5; i++) {
        est->n[i]++;
    }

    // 3. Update desired positions
    for (int i = 0; i < 5; i++) {
        est->n_prime[i] += est->dn_prime[i];
    }

    // 4. Adjust marker heights
    for (int i = 1; i < 4; i++) {
        float d = est->n_prime[i] - (float)est->n[i];
        if ((d >= 1.0f && (est->n[i + 1] - est->n[i]) > 1) ||
            (d <= -1.0f && (est->n[i - 1] - est->n[i]) < -1)) {
            int step = (d > 0.0f) ? 1 : -1;
            float q_adj = p2_parabolic(est, i, step);
            if (est->q[i - 1] < q_adj && q_adj < est->q[i + 1]) {
                est->q[i] = q_adj;
            } else {
                est->q[i] = p2_linear(est, i, step);
            }
            est->n[i] += step;
        }
    }
    est->count++;
    return est->q[2];
}

static inline float p2_get_estimate(const P2Estimator* est) {
    if (!est->initialized) {
        if (est->count == 0) return 0.0f;
        float tmp[5];
        int n = est->count;
        if (n > 5) n = 5;
        for (int i = 0; i < n; i++) {
            tmp[i] = est->q[i];
        }
        for (int i = 0; i < n - 1; i++) {
            for (int j = i + 1; j < n; j++) {
                if (tmp[i] > tmp[j]) {
                    float sw = tmp[i];
                    tmp[i] = tmp[j];
                    tmp[j] = sw;
                }
            }
        }
        return tmp[n / 2];
    }
    return est->q[2];
}

// ==============================================================================
// 4. Dual-Channel Streaming Robust Normalizer
// ==============================================================================
#define AURA_NORMALIZER_MAD_FLOOR 1.0f

typedef struct {
    P2Estimator med_est[2];
    P2Estimator mad_est[2];
    int window_count;
    int warmup_windows;
    bool clamp;
    float clamp_limit;
    float outlier_k;
    int max_freeze_windows; // e.g. 30 windows (30s @ 1.0s stride)
    int frozen_windows;     // Consecutive frozen windows counter
} StreamingNormalizer;

typedef struct {
    float med[2];
    float mad[2];
    float z[2];
    bool frozen;
    int frozen_windows;
    int window_count;
} StreamingNormalizerDebug;

static inline void normalizer_init_streaming(StreamingNormalizer* norm, int warmup) {
    p2_init(&norm->med_est[0], 0.5f);
    p2_init(&norm->med_est[1], 0.5f);
    p2_init(&norm->mad_est[0], 0.5f);
    p2_init(&norm->mad_est[1], 0.5f);
    norm->window_count = 0;
    norm->warmup_windows = warmup;
    norm->clamp = false;               // Unclamped by default (proposed AURA)
    norm->clamp_limit = 10.0f;
    norm->outlier_k = 5.0f;            // Outlier gate threshold k=5.0
    norm->max_freeze_windows = 30;     // 30s timeout safeguard
    norm->frozen_windows = 0;
}

static inline void normalizer_init_streaming_ext(
    StreamingNormalizer* norm,
    int warmup,
    bool clamp,
    float clamp_limit,
    float outlier_k,
    int max_freeze_windows
) {
    normalizer_init_streaming(norm, warmup);
    norm->clamp = clamp;
    norm->clamp_limit = clamp_limit;
    norm->outlier_k = outlier_k;
    norm->max_freeze_windows = max_freeze_windows;
}

static inline void normalizer_step_streaming_debug(
    StreamingNormalizer* norm,
    float raw_ll_ch0,
    float raw_ll_ch1,
    float* z_ch0,
    float* z_ch1,
    bool freeze_updates,
    StreamingNormalizerDebug* dbg
) {
    float raw_vals[2] = {raw_ll_ch0, raw_ll_ch1};
    float z_raw[2] = {0.0f, 0.0f};
    float z_out[2] = {0.0f, 0.0f};
    float med[2] = {0.0f, 0.0f};
    float mad[2] = {AURA_NORMALIZER_MAD_FLOOR, AURA_NORMALIZER_MAD_FLOOR};

    bool estimators_ready = (norm->med_est[0].initialized && norm->mad_est[0].initialized &&
                             norm->med_est[1].initialized && norm->mad_est[1].initialized);
    bool in_warmup = (norm->window_count < norm->warmup_windows) || !estimators_ready;

    for (int ch = 0; ch < 2; ch++) {
        med[ch] = p2_get_estimate(&norm->med_est[ch]);
        float raw_mad = p2_get_estimate(&norm->mad_est[ch]);
        float scaled_mad = raw_mad * 1.4826f;
        mad[ch] = (scaled_mad < AURA_NORMALIZER_MAD_FLOOR) ? AURA_NORMALIZER_MAD_FLOOR : scaled_mad;

        if (in_warmup) {
            // Safe startup guard: zero z-score until warm-up and initial P^2 markers complete
            z_raw[ch] = 0.0f;
            z_out[ch] = 0.0f;
        } else {
            float z = (raw_vals[ch] - med[ch]) / mad[ch];
            z_raw[ch] = z;

            if (norm->clamp) {
                if (z > norm->clamp_limit) z = norm->clamp_limit;
                if (z < -norm->clamp_limit) z = -norm->clamp_limit;
            }
            z_out[ch] = z;
        }
    }

    bool should_freeze = false;

    if (!in_warmup) {
        bool outlier_condition = (norm->outlier_k > 0.0f) &&
            (fabsf(z_raw[0]) > norm->outlier_k || fabsf(z_raw[1]) > norm->outlier_k);

        should_freeze = (freeze_updates || outlier_condition);

        if (should_freeze) {
            norm->frozen_windows++;
            if (norm->max_freeze_windows > 0 && norm->frozen_windows > norm->max_freeze_windows) {
                // Timeout reached: force update to prevent indefinite lockup
                should_freeze = false;
                norm->frozen_windows = 0;
            }
        } else {
            norm->frozen_windows = 0;
        }
    }

    if (!should_freeze) {
        for (int ch = 0; ch < 2; ch++) {
            bool med_had_samples = (norm->med_est[ch].count > 0);
            p2_update(&norm->med_est[ch], raw_vals[ch]);
            if (med_had_samples) {
                p2_update(&norm->mad_est[ch], fabsf(raw_vals[ch] - med[ch]));
            }
        }
        norm->window_count++;
    }

    if (dbg != NULL) {
        for (int ch = 0; ch < 2; ch++) {
            dbg->med[ch] = med[ch];
            dbg->mad[ch] = mad[ch];
            dbg->z[ch] = z_out[ch];
        }
        dbg->frozen = should_freeze;
        dbg->frozen_windows = norm->frozen_windows;
        dbg->window_count = norm->window_count;
    }

    *z_ch0 = z_out[0];
    *z_ch1 = z_out[1];
}

static inline void normalizer_step_streaming(
    StreamingNormalizer* norm,
    float raw_ll_ch0,
    float raw_ll_ch1,
    float* z_ch0,
    float* z_ch1,
    bool freeze_updates
) {
    normalizer_step_streaming_debug(norm, raw_ll_ch0, raw_ll_ch1, z_ch0, z_ch1, freeze_updates, NULL);
}

// ==============================================================================
// 4b. Fixed-Horizon Sliding-Block P^2 Streaming Normalizer (900-Window Horizon)
// ==============================================================================
#define SBP2_NUM_BLOCKS 10
#define SBP2_BLOCK_LEN  90

typedef struct {
    float block_q[2][SBP2_NUM_BLOCKS][5]; // Completed block P^2 marker heights (400 B)
    P2Estimator curr_p2[2];               // Active block P^2 estimators (184 B)
    float med[2];                         // Cached running median (8 B)
    float mad[2];                         // Cached running raw MAD (8 B)
    float clamp_limit;                    // Optional z-score clamp bound (4 B)
    float outlier_k;                      // Outlier freeze threshold (4 B)
    int block_head;                       // Ring buffer write index [0..SBP2_NUM_BLOCKS-1] (4 B)
    int block_count;                      // Completed blocks stored [0..SBP2_NUM_BLOCKS] (4 B)
    int curr_len;                         // Samples ingested in active block [0..SBP2_BLOCK_LEN-1] (4 B)
    int block_len;                        // Block duration in windows (default 90) (4 B)
    int window_count;                     // Total non-frozen windows ingested (4 B)
    int warmup_windows;                   // Startup guard duration in windows (4 B)
    int max_freeze_windows;               // Timeout safeguard in consecutive windows (4 B)
    int frozen_windows;                   // Consecutive frozen windows counter (4 B)
    bool clamp;                           // Enable z-score clamping (1 B + 3 B pad = 4 B)
} SlidingBlockP2Normalizer;

typedef struct {
    float med[2];
    float mad[2];
    float z[2];
    bool frozen;
    int frozen_windows;
    int window_count;
} SlidingBlockP2NormalizerDebug;

static inline float sbp2_piecewise_cdf(const float q[5], float x) {
    if (x <= q[0]) return 0.0f;
    if (x >= q[4]) return 1.0f;
    if (x < q[1]) {
        return (q[1] > q[0]) ? (0.25f * (x - q[0]) / (q[1] - q[0])) : 0.25f;
    }
    if (x < q[2]) {
        return (q[2] > q[1]) ? (0.25f + 0.25f * (x - q[1]) / (q[2] - q[1])) : 0.50f;
    }
    if (x < q[3]) {
        return (q[3] > q[2]) ? (0.50f + 0.25f * (x - q[2]) / (q[3] - q[2])) : 0.75f;
    }
    return (q[4] > q[3]) ? (0.75f + 0.25f * (x - q[3]) / (q[4] - q[3])) : 1.00f;
}

static inline void sbp2_query_channel(
    const SlidingBlockP2Normalizer* norm,
    int ch,
    float* out_med,
    float* out_mad
) {
    const float* q_ptrs[SBP2_NUM_BLOCKS + 1];
    float weights[SBP2_NUM_BLOCKS + 1];
    int n_items = 0;
    float tot_w = 0.0f;

    for (int b = 0; b < norm->block_count; b++) {
        q_ptrs[n_items] = norm->block_q[ch][b];
        weights[n_items] = (float)norm->block_len;
        tot_w += weights[n_items];
        n_items++;
    }
    if (norm->curr_p2[ch].initialized) {
        q_ptrs[n_items] = norm->curr_p2[ch].q;
        weights[n_items] = (float)norm->curr_p2[ch].count;
        tot_w += weights[n_items];
        n_items++;
    }

    if (n_items == 0 || tot_w <= 0.0f) {
        *out_med = 0.0f;
        *out_mad = 0.0f;
        return;
    }

    float lo = q_ptrs[0][0];
    float hi = q_ptrs[0][4];
    for (int i = 1; i < n_items; i++) {
        if (q_ptrs[i][0] < lo) lo = q_ptrs[i][0];
        if (q_ptrs[i][4] > hi) hi = q_ptrs[i][4];
    }
    if (hi <= lo + 1e-12f) {
        *out_med = lo;
        *out_mad = 0.0f;
        return;
    }

    float target = 0.5f * tot_w;
    for (int iter = 0; iter < 16; iter++) {
        float mid = 0.5f * (lo + hi);
        float s = 0.0f;
        for (int i = 0; i < n_items; i++) {
            s += weights[i] * sbp2_piecewise_cdf(q_ptrs[i], mid);
        }
        if (s < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float m = 0.5f * (lo + hi);

    float d_lo = 0.0f;
    float d_hi = 0.0f;
    for (int i = 0; i < n_items; i++) {
        float d0 = fabsf(m - q_ptrs[i][0]);
        float d4 = fabsf(q_ptrs[i][4] - m);
        if (d0 > d_hi) d_hi = d0;
        if (d4 > d_hi) d_hi = d4;
    }
    if (d_hi <= 1e-12f) {
        *out_med = m;
        *out_mad = 0.0f;
        return;
    }

    for (int iter = 0; iter < 16; iter++) {
        float d = 0.5f * (d_lo + d_hi);
        float x_hi = m + d;
        float x_lo = m - d;
        float s = 0.0f;
        for (int i = 0; i < n_items; i++) {
            float c_hi = sbp2_piecewise_cdf(q_ptrs[i], x_hi);
            float c_lo = sbp2_piecewise_cdf(q_ptrs[i], x_lo);
            s += weights[i] * (c_hi - c_lo);
        }
        if (s < target) {
            d_lo = d;
        } else {
            d_hi = d;
        }
    }
    *out_med = m;
    *out_mad = 0.5f * (d_lo + d_hi);
}

static inline void sliding_block_p2_init(SlidingBlockP2Normalizer* norm, int warmup) {
    memset(norm->block_q, 0, sizeof(norm->block_q));
    p2_init(&norm->curr_p2[0], 0.5f);
    p2_init(&norm->curr_p2[1], 0.5f);
    norm->med[0] = 0.0f;
    norm->med[1] = 0.0f;
    norm->mad[0] = 0.0f;
    norm->mad[1] = 0.0f;
    norm->clamp = false;
    norm->clamp_limit = 10.0f;
    norm->outlier_k = 5.0f;
    norm->block_head = 0;
    norm->block_count = 0;
    norm->curr_len = 0;
    norm->block_len = SBP2_BLOCK_LEN;
    norm->window_count = 0;
    norm->warmup_windows = warmup;
    norm->max_freeze_windows = 30;
    norm->frozen_windows = 0;
}

static inline void sliding_block_p2_init_ext(
    SlidingBlockP2Normalizer* norm,
    int warmup,
    int block_len,
    bool clamp,
    float clamp_limit,
    float outlier_k,
    int max_freeze_windows
) {
    sliding_block_p2_init(norm, warmup);
    norm->block_len = (block_len > 0) ? block_len : SBP2_BLOCK_LEN;
    norm->clamp = clamp;
    norm->clamp_limit = clamp_limit;
    norm->outlier_k = outlier_k;
    norm->max_freeze_windows = max_freeze_windows;
}

static inline void sliding_block_p2_step_debug(
    SlidingBlockP2Normalizer* norm,
    float raw_ll_ch0,
    float raw_ll_ch1,
    float* z_ch0,
    float* z_ch1,
    bool freeze_updates,
    SlidingBlockP2NormalizerDebug* dbg
) {
    float raw_vals[2] = {raw_ll_ch0, raw_ll_ch1};
    float z_raw[2] = {0.0f, 0.0f};
    float z_out[2] = {0.0f, 0.0f};
    float med[2] = {norm->med[0], norm->med[1]};
    float mad[2] = {AURA_NORMALIZER_MAD_FLOOR, AURA_NORMALIZER_MAD_FLOOR};

    bool estimators_ready = (norm->block_count > 0) ||
                            (norm->curr_p2[0].initialized && norm->curr_p2[1].initialized);
    bool in_warmup = (norm->window_count < norm->warmup_windows) || !estimators_ready;

    for (int ch = 0; ch < 2; ch++) {
        float scaled_mad = norm->mad[ch] * 1.4826f;
        mad[ch] = (scaled_mad < AURA_NORMALIZER_MAD_FLOOR) ? AURA_NORMALIZER_MAD_FLOOR : scaled_mad;

        if (in_warmup) {
            z_raw[ch] = 0.0f;
            z_out[ch] = 0.0f;
        } else {
            float z = (raw_vals[ch] - med[ch]) / mad[ch];
            z_raw[ch] = z;
            if (norm->clamp) {
                if (z > norm->clamp_limit) z = norm->clamp_limit;
                if (z < -norm->clamp_limit) z = -norm->clamp_limit;
            }
            z_out[ch] = z;
        }
    }

    bool should_freeze = false;
    if (!in_warmup) {
        bool outlier_condition = (norm->outlier_k > 0.0f) &&
            (fabsf(z_raw[0]) > norm->outlier_k || fabsf(z_raw[1]) > norm->outlier_k);
        should_freeze = (freeze_updates || outlier_condition);

        if (should_freeze) {
            norm->frozen_windows++;
            if (norm->max_freeze_windows > 0 && norm->frozen_windows > norm->max_freeze_windows) {
                should_freeze = false;
                norm->frozen_windows = 0;
            }
        } else {
            norm->frozen_windows = 0;
        }
    }

    if (!should_freeze) {
        norm->curr_len++;
        bool block_done = (norm->curr_len >= norm->block_len);
        for (int ch = 0; ch < 2; ch++) {
            p2_update(&norm->curr_p2[ch], raw_vals[ch]);
            if (block_done) {
                for (int m = 0; m < 5; m++) {
                    norm->block_q[ch][norm->block_head][m] = norm->curr_p2[ch].q[m];
                }
                p2_init(&norm->curr_p2[ch], 0.5f);
            }
        }
        if (block_done) {
            norm->block_head = (norm->block_head + 1) % SBP2_NUM_BLOCKS;
            if (norm->block_count < SBP2_NUM_BLOCKS) {
                norm->block_count++;
            }
            norm->curr_len = 0;
        }
        for (int ch = 0; ch < 2; ch++) {
            sbp2_query_channel(norm, ch, &norm->med[ch], &norm->mad[ch]);
        }
        norm->window_count++;
    }

    if (dbg != NULL) {
        for (int ch = 0; ch < 2; ch++) {
            dbg->med[ch] = med[ch];
            dbg->mad[ch] = mad[ch];
            dbg->z[ch] = z_out[ch];
        }
        dbg->frozen = should_freeze;
        dbg->frozen_windows = norm->frozen_windows;
        dbg->window_count = norm->window_count;
    }

    *z_ch0 = z_out[0];
    *z_ch1 = z_out[1];
}

static inline void sliding_block_p2_step(
    SlidingBlockP2Normalizer* norm,
    float raw_ll_ch0,
    float raw_ll_ch1,
    float* z_ch0,
    float* z_ch1,
    bool freeze_updates
) {
    sliding_block_p2_step_debug(norm, raw_ll_ch0, raw_ll_ch1, z_ch0, z_ch1, freeze_updates, NULL);
}

// ==============================================================================
// 5. Electrode Contact State Machine
// ==============================================================================
typedef enum {
    STATE_LEAD_OFF = 0,
    STATE_FAST_RESTORE = 1,
    STATE_SETTLING = 2,
    STATE_CALIBRATING = 3,
    STATE_ACTIVE_MONITORING = 4,
    STATE_RAIL_SATURATED = 5
} ContactState;

typedef struct {
    ContactState state;
    int settle_counter;
    int settle_windows;
    int valid_windows;
    int warmup_windows;
} ElectrodeStateMachine;

static inline void electrode_sm_init(ElectrodeStateMachine* sm, int warmup, int settle) {
    sm->state = STATE_SETTLING;
    sm->settle_counter = settle;
    sm->settle_windows = settle;
    sm->valid_windows = 0;
    sm->warmup_windows = warmup;
}

static inline bool electrode_sm_tick(
    ElectrodeStateMachine* sm,
    bool lo_plus,
    bool lo_minus,
    uint16_t min_adc,
    uint16_t max_adc,
    bool* assert_fr_pulse,
    bool* freeze_baseline,
    bool* allow_alarm
) {
    bool is_lead_off = (lo_plus || lo_minus);
    bool is_saturated = (min_adc <= 124 || max_adc >= 3971); // SAADC rails (0.1V, 3.2V)
    *assert_fr_pulse = false;

    if (is_lead_off) {
        sm->state = STATE_LEAD_OFF;
        sm->settle_counter = sm->settle_windows;
    } else if (is_saturated) {
        sm->state = STATE_RAIL_SATURATED;
        *assert_fr_pulse = true;
        sm->settle_counter = sm->settle_windows;
    } else if (sm->state == STATE_LEAD_OFF) {
        sm->state = STATE_FAST_RESTORE;
        *assert_fr_pulse = true;
        sm->settle_counter = sm->settle_windows;
    } else if (sm->state == STATE_FAST_RESTORE) {
        sm->state = STATE_SETTLING;
    } else if (sm->state == STATE_RAIL_SATURATED) {
        sm->state = STATE_SETTLING;
    } else if (sm->state == STATE_SETTLING) {
        if (sm->settle_counter > 0) sm->settle_counter--;
        if (sm->settle_counter == 0) {
            sm->state = (sm->valid_windows < sm->warmup_windows) ? STATE_CALIBRATING : STATE_ACTIVE_MONITORING;
        }
    } else if (sm->state == STATE_CALIBRATING) {
        sm->valid_windows++;
        if (sm->valid_windows >= sm->warmup_windows) {
            sm->state = STATE_ACTIVE_MONITORING;
        }
    } else if (sm->state == STATE_ACTIVE_MONITORING) {
        sm->valid_windows++;
    }

    *freeze_baseline = (sm->state == STATE_LEAD_OFF || sm->state == STATE_FAST_RESTORE ||
                        sm->state == STATE_SETTLING || sm->state == STATE_RAIL_SATURATED);
    *allow_alarm = (sm->state == STATE_ACTIVE_MONITORING);

    return (sm->state == STATE_CALIBRATING || sm->state == STATE_ACTIVE_MONITORING);
}

// ==============================================================================
// 6. Hardware-Enforced Leaky-Bucket Alarm Governor
// ==============================================================================
typedef struct {
    float target_far_24h;       // Clinical false-alarm budget (e.g. 10.0, 24.0, 48.0 / 24h)
    float refill_rate_per_sec;  // target_far_24h / 86400.0f
    float capacity;             // Maximum token burst capacity (e.g. 2.0 or 3.0 tokens)
    float tokens;               // Current token balance
    uint32_t last_timestamp_ms; // Last update timestamp in milliseconds
} LeakyBucketGovernor;

static inline void leaky_bucket_init(LeakyBucketGovernor* gov, float target_far_24h, float capacity) {
    gov->target_far_24h = target_far_24h;
    gov->refill_rate_per_sec = target_far_24h / 86400.0f;
    gov->capacity = capacity;
    gov->tokens = capacity;
    gov->last_timestamp_ms = 0;
}

static inline bool leaky_bucket_check_alarm(LeakyBucketGovernor* gov, uint32_t current_time_ms) {
    if (gov->last_timestamp_ms == 0) {
        gov->last_timestamp_ms = current_time_ms;
    }
    float dt_sec = (float)(current_time_ms - gov->last_timestamp_ms) / 1000.0f;
    if (dt_sec < 0.0f) dt_sec = 0.0f;
    gov->last_timestamp_ms = current_time_ms;

    gov->tokens += dt_sec * gov->refill_rate_per_sec;
    if (gov->tokens > gov->capacity) {
        gov->tokens = gov->capacity;
    }

    if (gov->tokens >= 1.0f) {
        gov->tokens -= 1.0f;
        return true;  // Permit alarm
    }
    return false;     // Governed / Rate-limited
}

// Q16.16 Fixed-Point Integer Leaky-Bucket Governor (zero float ops / zero float division)
typedef struct {
    uint64_t refill_rem;        // Sub-LSB refill remainder modulo 86,400,000 ms (exact zero-drift 1s ticks)
    uint32_t target_far_24h;    // Clinical false-alarm budget per 24h (e.g. 10, 24, 48)
    uint32_t capacity_q16;      // Maximum burst capacity in Q16.16 tokens (capacity << 16)
    uint32_t tokens_q16;        // Current balance in Q16.16 tokens
    uint32_t last_timestamp_ms; // Last update timestamp in milliseconds
    bool started;               // Distinguishes initial t=0 ms tick from subsequent ticks
} LeakyBucketGovernorQ16;

static inline void leaky_bucket_q16_init(
    LeakyBucketGovernorQ16* gov,
    uint32_t target_far_24h,
    uint32_t capacity_tokens
) {
    gov->refill_rem = 0ULL;
    gov->target_far_24h = target_far_24h;
    gov->capacity_q16 = capacity_tokens << 16;
    gov->tokens_q16 = gov->capacity_q16;
    gov->last_timestamp_ms = 0U;
    gov->started = false;
}

static inline bool leaky_bucket_q16_check_alarm(
    LeakyBucketGovernorQ16* gov,
    uint32_t current_time_ms
) {
    if (!gov->started) {
        gov->last_timestamp_ms = current_time_ms;
        gov->started = true;
    }

    uint32_t dt_ms = 0U;
    if (current_time_ms > gov->last_timestamp_ms) {
        dt_ms = current_time_ms - gov->last_timestamp_ms;
    }
    gov->last_timestamp_ms = current_time_ms;

    if (gov->tokens_q16 < gov->capacity_q16 && dt_ms > 0U && gov->target_far_24h > 0U) {
        uint64_t num = (uint64_t)dt_ms * (uint64_t)gov->target_far_24h * 65536ULL + gov->refill_rem;
        uint64_t delta_q16 = num / 86400000ULL;
        gov->refill_rem = num % 86400000ULL;
        uint64_t updated = (uint64_t)gov->tokens_q16 + delta_q16;
        if (updated >= (uint64_t)gov->capacity_q16) {
            gov->tokens_q16 = gov->capacity_q16;
            gov->refill_rem = 0ULL;
        } else {
            gov->tokens_q16 = (uint32_t)updated;
        }
    } else if (gov->tokens_q16 >= gov->capacity_q16) {
        gov->refill_rem = 0ULL;
    }

    if (gov->tokens_q16 >= 65536U) {
        gov->tokens_q16 -= 65536U;
        return true;  // Permit alarm
    }
    return false;     // Governed / Rate-limited
}

// ==============================================================================
// 7. Leaky CUSUM Evidence Accumulator with Decoupled Notification Refractory
// ==============================================================================
typedef struct {
    float threshold;                    // Alarm threshold on evidence S_t
    float decay;                        // Memory retention factor lambda in [0, 1] (e.g. 0.90)
    float drift;                        // Reference level / drift delta subtracted at each step (e.g. 0.30)
    float notification_refractory_sec;  // Minimum seconds between normal notifications (e.g. 60.0s)
    float escalate_threshold;           // Escalate threshold (e.g. threshold * 1.8)
    float clear_threshold;              // Evidence level to clear internal detection state (e.g. 0.5)

    // Running state
    float evidence;                     // Current accumulated evidence S_t
    bool in_detection;                  // Internal continuous detection state
    float last_notification_time_sec;   // Timestamp of last emitted notification
} EvidenceAccumulatorC;

static inline void evidence_accumulator_init(
    EvidenceAccumulatorC* acc,
    float threshold,
    float decay,
    float drift,
    float notification_refractory_sec,
    float escalate_multiplier,
    float clear_threshold
) {
    acc->threshold = threshold;
    acc->decay = decay;
    acc->drift = drift;
    acc->notification_refractory_sec = notification_refractory_sec;
    acc->escalate_threshold = threshold * escalate_multiplier;
    acc->clear_threshold = clear_threshold;
    acc->evidence = 0.0f;
    acc->in_detection = false;
    acc->last_notification_time_sec = -1e9f;
}

static inline bool evidence_accumulator_update(
    EvidenceAccumulatorC* acc,
    float score,
    float current_time_sec,
    bool* is_escalation
) {
    if (is_escalation) *is_escalation = false;

    // Leaky integration: S_t = max(0, lambda * S_{t-1} + (s_t - delta))
    float step_val = score - acc->drift;
    acc->evidence = acc->decay * acc->evidence + step_val;
    if (acc->evidence < 0.0f) {
        acc->evidence = 0.0f;
    }

    bool emit_notification = false;
    float time_since_last = current_time_sec - acc->last_notification_time_sec;

    if (!acc->in_detection) {
        if (acc->evidence >= acc->threshold) {
            acc->in_detection = true;
            if (time_since_last >= acc->notification_refractory_sec) {
                emit_notification = true;
                acc->last_notification_time_sec = current_time_sec;
            } else if (acc->evidence >= acc->escalate_threshold) {
                emit_notification = true;
                if (is_escalation) *is_escalation = true;
                acc->last_notification_time_sec = current_time_sec;
            }
        }
    } else {
        if (acc->evidence >= acc->escalate_threshold && time_since_last >= 15.0f) {
            emit_notification = true;
            if (is_escalation) *is_escalation = true;
            acc->last_notification_time_sec = current_time_sec;
        }
        if (acc->evidence < acc->clear_threshold) {
            acc->in_detection = false;
        }
    }

    return emit_notification;
}


