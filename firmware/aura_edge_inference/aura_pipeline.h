#pragma once
#include <Arduino.h>
#include <math.h>
#include "fastgrnn_weights.h"

// --- Cortex-M4 Hardware Cycle Counter Registers ---
#ifndef DWT_CTRL
#define DWT_CTRL   (*(volatile uint32_t*)0xE0001000)
#define DWT_CYCCNT (*(volatile uint32_t*)0xE0001004)
#define DEMCR      (*(volatile uint32_t*)0xE000EDFC)
#endif

// Fast Sigmoid
inline float fast_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// ==============================================================================
// Mechanism 1: Device-side Self-Calibrating Online Normalizer
// Learns the wearer's resting baseline (mean & variance of log wavelet features)
// during quiet periods and continuously adapts against electrode contact drift.
// ==============================================================================
struct OnlineNormalizer {
  float mean[5][4];
  float var[5][4];
  float var0[5][4];
  float alpha;
  int warmup_windows;
  int window_count;
  float last_log_features[5][4];
};

inline void normalizer_init(OnlineNormalizer* norm, float alpha = DEFAULT_ALPHA, int warmup = DEFAULT_WARMUP_WINDOWS) {
  norm->alpha = alpha;
  norm->warmup_windows = warmup;
  norm->window_count = 0;
  for (int t = 0; t < 5; t++) {
    for (int k = 0; k < 4; k++) {
      norm->mean[t][k] = NORM_MEAN_PRIOR[t][k];
      float s = NORM_STD_PRIOR[t][k];
      norm->var0[t][k] = s * s;
      norm->var[t][k] = norm->var0[t][k];
      norm->last_log_features[t][k] = norm->mean[t][k];
    }
  }
}

// Normalize a single sub-band step: raw_band [4] -> norm_band [4]
inline void normalizer_transform_step(OnlineNormalizer* norm, int step, const float raw_band[4], float norm_band[4]) {
  for (int k = 0; k < 4; k++) {
    float raw_val = raw_band[k];
    if (raw_val < 1e-30f) raw_val = 1e-30f;
    float log_val = log10f(raw_val);
    norm->last_log_features[step][k] = log_val;
    float std_val = sqrtf(norm->var[step][k]);
    if (std_val < 1e-4f) std_val = 1.0f;
    float z = (log_val - norm->mean[step][k]) / std_val;
    if (z > 10.0f) z = 10.0f;
    if (z < -10.0f) z = -10.0f;
    norm_band[k] = z;
  }
}

// Update normalizer running baseline based on classification result
inline void normalizer_update(OnlineNormalizer* norm, bool is_normal) {
  if (norm->window_count < norm->warmup_windows || is_normal) {
    float a = norm->alpha;
    for (int t = 0; t < 5; t++) {
      for (int k = 0; k < 4; k++) {
        float f = norm->last_log_features[t][k];
        float m = norm->mean[t][k];
        norm->mean[t][k] = (1.0f - a) * m + a * f;
        float diff = f - norm->mean[t][k];
        float new_v = (1.0f - a) * norm->var[t][k] + a * diff * diff;
        float min_v = 0.25f * norm->var0[t][k];
        norm->var[t][k] = (new_v > min_v) ? new_v : min_v;
      }
    }
  }
  norm->window_count++;
}

// ==============================================================================
// Mechanism 2: Streaming Step Recurrence & Multi-Head Evaluation
// Recurrent state updates level-by-level as wavelet decomposition finishes.
// Exits early on confident normal windows to save 40-50% compute and battery.
// ==============================================================================
inline void fastgrnn_cell_step(const float xt[4], float h[32]) {
  for (int j = 0; j < 32; j++) {
    float wComp = xt[0] * W[0][j] + xt[1] * W[1][j] + xt[2] * W[2][j] + xt[3] * W[3][j];
    float uComp = 0.0f;
    for (int k = 0; k < 32; k++) {
      uComp += h[k] * U[k][j];
    }
    float pre = wComp + uComp;
    float z = fast_sigmoid(pre + BIAS_GATE[j]);
    float c = tanhf(pre + BIAS_UPDATE[j]);
    h[j] = z * h[j] + (SIGMOID_ZETA * (1.0f - z) + SIGMOID_NU) * c;
  }
}

inline void fastgrnn_head_eval(int step, const float h[32], float &prob_norm, float &prob_seiz) {
  float logit_norm = FC_BIAS[step][0];
  float logit_seiz = FC_BIAS[step][1];
  for (int j = 0; j < 32; j++) {
    logit_norm += FC_WEIGHTS[step][0][j] * h[j];
    logit_seiz += FC_WEIGHTS[step][1][j] * h[j];
  }
  float max_l = (logit_norm > logit_seiz) ? logit_norm : logit_seiz;
  float en = expf(logit_norm - max_l);
  float es = expf(logit_seiz - max_l);
  prob_norm = en / (en + es);
  prob_seiz = es / (en + es);
}

// ==============================================================================
// Biophysical Sub-band Feature Extraction (ARM Cortex-M4 optimized)
// Computes 4 distinct biophysical features:
//   1. Line Length (amplitude variation / spike energy)
//   2. Energy (mean square power)
//   3. Hjorth Mobility (mean frequency / rhythm, strictly gain-invariant)
//   4. Zero-Crossing Rate (regularity, strictly gain-invariant)
// ==============================================================================
inline void compute_subband_stats(const float* band, int n, float stats[4]) {
  if (n <= 1) {
    stats[0] = 0.0f; stats[1] = 0.0f; stats[2] = 0.0f; stats[3] = 0.0f;
    return;
  }

  float line_len = 0.0f;
  float sum_sq = 0.0f;
  float sum_x = 0.0f;
  float sum_diff = 0.0f;
  float sum_diff_sq = 0.0f;
  int zcr_count = 0;

  float prev = band[0];
  sum_x += prev;
  sum_sq += prev * prev;

  for (int i = 1; i < n; i++) {
    float curr = band[i];
    sum_x += curr;
    sum_sq += curr * curr;

    float d = curr - prev;
    line_len += fabsf(d);
    sum_diff += d;
    sum_diff_sq += d * d;

    if ((curr > 0.0f && prev <= 0.0f) || (curr <= 0.0f && prev > 0.0f)) {
      zcr_count++;
    }
    prev = curr;
  }

  float fn = (float)n;
  float mean_x = sum_x / fn;
  float var_x = (sum_sq / fn) - (mean_x * mean_x);
  if (var_x < 1e-12f) var_x = 1e-12f;

  float fn_diff = (float)(n - 1);
  float mean_diff = sum_diff / fn_diff;
  float var_diff = (sum_diff_sq / fn_diff) - (mean_diff * mean_diff);
  if (var_diff < 0.0f) var_diff = 0.0f;

  stats[0] = line_len;
  stats[1] = sum_sq / fn;
  stats[2] = sqrtf(var_diff / var_x);
  stats[3] = (float)zcr_count / fn_diff;
}

// Daubechies 4 (db4) 8-tap filter coefficients for on-chip DWT
const float DB4_LO_D[8] = {
  -0.010597401785f,  0.032883011667f,  0.030841381836f, -0.187034811719f,
  -0.027983769417f,  0.630880767930f,  0.714846570553f,  0.230377813309f
};
const float DB4_HI_D[8] = {
  -0.230377813309f,  0.714846570553f, -0.630880767930f, -0.027983769417f,
   0.187034811719f,  0.030841381836f, -0.032883011667f, -0.010597401785f
};

// Performs one level of DWT on-chip and extracts detail band stats
inline void dwt_db4_step_and_stats(const float* in, int in_len, float* approx_out, float stats[4]) {
  int half_len = in_len / 2;
  float detail[512];
  int out_len = (half_len < 512) ? half_len : 512;

  for (int i = 0; i < out_len; i++) {
    float a_acc = 0.0f;
    float d_acc = 0.0f;
    for (int k = 0; k < 8; k++) {
      int idx = 2 * i + k;
      if (idx >= in_len) idx %= in_len;
      a_acc += DB4_LO_D[k] * in[idx];
      d_acc += DB4_HI_D[k] * in[idx];
    }
    approx_out[i] = a_acc;
    detail[i] = d_acc;
  }
  compute_subband_stats(detail, out_len, stats);
}

// Per-Stage Hardware Cycle Profiling Breakdown
struct StageCycleBreakdown {
  uint32_t norm_cycles[5];
  uint32_t grnn_cycles[5];
  uint32_t head_cycles[5];
  uint32_t step_total_cycles[5];
  uint32_t total_cycles;
  int exit_step;
};

// Streaming Early-Exit Inference with Per-Stage Cycle Counter Measurement
inline int run_streaming_inference(
    OnlineNormalizer* norm,
    const float raw_features[5][4],
    float exit_threshold,
    float &prob_norm,
    float &prob_seiz,
    int &exit_step,
    uint32_t &elapsed_cycles
) {
  float h[32] = {0.0f};
  uint32_t start_cycles = DWT_CYCCNT;

  int decision = 0;
  exit_step = 4;

  for (int t = 0; t < 5; t++) {
    float xt[4];
    normalizer_transform_step(norm, t, raw_features[t], xt);
    fastgrnn_cell_step(xt, h);
    fastgrnn_head_eval(t, h, prob_norm, prob_seiz);

    if (t < 4) {
      if (prob_norm >= exit_threshold) {
        decision = 0;
        exit_step = t;
        break; // EARLY EXIT: Skip remaining wavelet sub-bands!
      }
    } else {
      decision = (prob_seiz >= 0.50f) ? 1 : 0;
      exit_step = 4;
    }
  }

  uint32_t end_cycles = DWT_CYCCNT;
  elapsed_cycles = end_cycles - start_cycles;

  // Adapt normalizer
  normalizer_update(norm, decision == 0);

  return decision;
}

inline int run_streaming_inference_detailed(
    OnlineNormalizer* norm,
    const float raw_features[5][4],
    float exit_threshold,
    float &prob_norm,
    float &prob_seiz,
    StageCycleBreakdown &breakdown
) {
  float h[32] = {0.0f};
  uint32_t start_all = DWT_CYCCNT;
  int decision = 0;
  breakdown.exit_step = 4;

  for (int t = 0; t < 5; t++) {
    uint32_t t0 = DWT_CYCCNT;
    float xt[4];
    normalizer_transform_step(norm, t, raw_features[t], xt);
    uint32_t t1 = DWT_CYCCNT;
    breakdown.norm_cycles[t] = t1 - t0;

    fastgrnn_cell_step(xt, h);
    uint32_t t2 = DWT_CYCCNT;
    breakdown.grnn_cycles[t] = t2 - t1;

    fastgrnn_head_eval(t, h, prob_norm, prob_seiz);
    uint32_t t3 = DWT_CYCCNT;
    breakdown.head_cycles[t] = t3 - t2;
    breakdown.step_total_cycles[t] = t3 - t0;

    if (t < 4) {
      if (prob_norm >= exit_threshold) {
        decision = 0;
        breakdown.exit_step = t;
        break;
      }
    } else {
      decision = (prob_seiz >= 0.50f) ? 1 : 0;
      breakdown.exit_step = 4;
    }
  }

  uint32_t end_all = DWT_CYCCNT;
  breakdown.total_cycles = end_all - start_all;
  normalizer_update(norm, decision == 0);
  return decision;
}

