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

// Streaming Early-Exit Inference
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
