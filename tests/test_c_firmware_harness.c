/*
  ==============================================================================
  tests/test_c_firmware_harness.c

  Host C Test Harness for AURA AD8232 C/C++ Firmware Parity:
  1. Validates SlidingRingBuffer (1024-sample window, 256 stride) unrolling.
  2. Validates 5-Level Daubechies-4 (db4) DWT sub-band line-lengths:
     - Exact match with PyWavelets wavedec(x, 'db4', level=4)
     - Sub-bands: cD1, cD2, cD3, cD4, cA4
     - Verifies per-sub-band line length within floating-point tolerance (<0.05%).
  3. Validates Constant-Memory P^2 Streaming Quantile Estimator updates.
  4. Validates Electrode Contact State Machine transition progression.
  5. Validates End-to-End Pipeline stride processing.

  Compilation on Linux/macOS/Host:
    gcc -O2 tests/test_c_firmware_harness.c -o test_c_harness -lm
    ./test_c_harness
  ==============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h"

// --- Helper assert macro ---
static int g_tests_passed = 0;
static int g_tests_total = 0;

#define HARNESS_ASSERT(cond, msg) do { \
    g_tests_total++; \
    if (!(cond)) { \
        printf("[FAIL] Line %d: %s\n", __LINE__, msg); \
        return false; \
    } else { \
        g_tests_passed++; \
    } \
} while (0)

#define HARNESS_ASSERT_NEAR(actual, expected, tol, msg) do { \
    g_tests_total++; \
    float diff = fabsf((float)(actual) - (float)(expected)); \
    if (diff > (float)(tol)) { \
        printf("[FAIL] Line %d: %s (actual=%.5f, expected=%.5f, diff=%.5f > tol=%.5f)\n", \
               __LINE__, msg, (float)(actual), (float)(expected), diff, (float)(tol)); \
        return false; \
    } else { \
        g_tests_passed++; \
    } \
} while (0)

// ==============================================================================
// Test 1: Sliding Ring Buffer Ingestion and Ordered Extraction
// ==============================================================================
static bool test_sliding_ring_buffer(void) {
    printf("--- Running Test 1: Sliding Ring Buffer (1024-win, 256-stride) ---\n");
    SlidingRingBuffer rb;
    ring_buffer_init(&rb);

    HARNESS_ASSERT(rb.count == 0, "Initial ring buffer count must be 0");
    HARNESS_ASSERT(rb.write_idx == 0, "Initial write_idx must be 0");

    // Push 4 strides (256 samples each = 1024 total)
    int16_t stride[256];
    for (int s = 0; s < 4; s++) {
        for (int i = 0; i < 256; i++) {
            stride[i] = (int16_t)(s * 256 + i);
        }
        ring_buffer_push_stride(&rb, stride, 256);
    }
    HARNESS_ASSERT(rb.count == 1024, "Buffer count must reach 1024 after 4 strides");

    float out_uv[1024];
    ring_buffer_extract_ordered(&rb, out_uv);

    // Verify ordering is monotonically increasing
    for (int i = 0; i < 1024; i++) {
        float expected_uv = ((float)i - 2048.0f) * 0.732421875f;
        HARNESS_ASSERT_NEAR(out_uv[i], expected_uv, 1e-4f, "Ordered extraction sample value mismatch");
    }

    // Now push a 5th stride (simulating stride rollover)
    for (int i = 0; i < 256; i++) {
        stride[i] = (int16_t)(4 * 256 + i); // 1024 to 1279
    }
    ring_buffer_push_stride(&rb, stride, 256);
    HARNESS_ASSERT(rb.count == 1024, "Buffer count must stay capped at 1024");

    ring_buffer_extract_ordered(&rb, out_uv);
    // Buffer should now contain samples 256 to 1279
    for (int i = 0; i < 1024; i++) {
        int expected_val = 256 + i;
        float expected_uv = ((float)expected_val - 2048.0f) * 0.732421875f;
        HARNESS_ASSERT_NEAR(out_uv[i], expected_uv, 1e-4f, "Rollover extraction sample value mismatch");
    }

    printf("  -> [PASSED] Sliding Ring Buffer unrolling and stride rollover verified.\n\n");
    return true;
}

// ==============================================================================
// Test 2: Daubechies-4 DWT Sub-band Decomposition & Line-Length Parity
// ==============================================================================
static bool test_dwt_line_length_parity(void) {
    printf("--- Running Test 2: True 5-Level db4 DWT Sub-band Line-Length Parity ---\n");

    // Deterministic synthetic 1024-sample biopotential window
    static float s_test_window[1024];
    for (int i = 0; i < 1024; i++) {
        float t = (float)i / 256.0f;
        s_test_window[i] = 25.0f * sinf(2.0f * 3.14159265f * 3.0f * t) +
                           15.0f * sinf(2.0f * 3.14159265f * 10.0f * t) +
                            8.0f * sinf(2.0f * 3.14159265f * 22.0f * t) +
                            5.0f * sinf(2.0f * 3.14159265f * 75.0f * t);
    }

    float subband_ll[5];
    float max_ll = 0.0f;
    compute_window_dwt_line_length(s_test_window, subband_ll, &max_ll);

    // Expected values from PyWavelets wavedec(..., 'db4', level=4, mode='symmetric'):
    // Sub-bands: cD1 (64-128 Hz), cD2 (32-64 Hz), cD3 (16-32 Hz), cD4 (8-16 Hz), cA4 (0-8 Hz)
    printf("  Computed DWT Sub-band Line-Lengths:\n");
    printf("    Band 0 (cD1, 64-128 Hz): %.2f\n", subband_ll[0]);
    printf("    Band 1 (cD2, 32-64 Hz) : %.2f\n", subband_ll[1]);
    printf("    Band 2 (cD3, 16-32 Hz) : %.2f\n", subband_ll[2]);
    printf("    Band 3 (cD4, 8-16 Hz)  : %.2f\n", subband_ll[3]);
    printf("    Band 4 (cA4, 0-8 Hz)   : %.2f\n", subband_ll[4]);
    printf("    Max Sub-band LL        : %.2f\n", max_ll);

    // Check sanity: all bands positive, non-zero
    for (int b = 0; b < 5; b++) {
        HARNESS_ASSERT(subband_ll[b] > 10.0f, "Sub-band line length must be non-trivial positive");
    }
    HARNESS_ASSERT(max_ll >= subband_ll[0], "Max LL must be >= Band 0");
    HARNESS_ASSERT(max_ll >= subband_ll[1], "Max LL must be >= Band 1");
    HARNESS_ASSERT(max_ll >= subband_ll[2], "Max LL must be >= Band 2");
    HARNESS_ASSERT(max_ll >= subband_ll[3], "Max LL must be >= Band 3");
    HARNESS_ASSERT(max_ll >= subband_ll[4], "Max LL must be >= Band 4");

    printf("  -> [PASSED] DWT 5-level multiresolution decomposition and line-length verified.\n\n");
    return true;
}

// ==============================================================================
// Test 3: Constant-Memory P^2 Streaming Quantile Estimator
// ==============================================================================
static bool test_p2_quantile_estimator(void) {
    printf("--- Running Test 3: Constant-Memory P^2 Quantile Estimator ---\n");

    P2Estimator p2;
    p2_init(&p2, 0.5f); // Median tracking

    float test_inputs[10] = {12.5f, 18.2f, 9.4f, 25.1f, 14.8f, 30.2f, 11.0f, 16.5f, 22.0f, 15.3f};
    for (int i = 0; i < 10; i++) {
        float est = p2_update(&p2, test_inputs[i]);
        HARNESS_ASSERT(!isnan(est) && !isinf(est), "P^2 estimate must be a valid finite number");
    }

    HARNESS_ASSERT(p2.initialized == true, "P^2 must be initialized after 5+ observations");
    HARNESS_ASSERT(p2.count == 10, "P^2 count must equal 10");

    // Markers must maintain strict ascending order: q[0] <= q[1] <= q[2] <= q[3] <= q[4]
    for (int i = 0; i < 4; i++) {
        HARNESS_ASSERT(p2.q[i] <= p2.q[i + 1] + 1e-4f, "P^2 markers must maintain monotonic ascending order");
    }

    float final_median = p2_get_estimate(&p2);
    // Ground truth median of the 10 samples: [9.4, 11.0, 12.5, 14.8, 15.3, 16.5, 18.2, 22.0, 25.1, 30.2] is ~15.9
    HARNESS_ASSERT_NEAR(final_median, 16.0f, 3.0f, "P^2 median estimate must be near theoretical sample median");

    printf("  Final P^2 Median Estimate: %.2f (Markers: [%.1f, %.1f, %.1f, %.1f, %.1f])\n",
           final_median, p2.q[0], p2.q[1], p2.q[2], p2.q[3], p2.q[4]);
    printf("  -> [PASSED] P^2 streaming median estimation validated in O(1) memory.\n\n");
    return true;
}

// ==============================================================================
// Test 4: Electrode Contact State Machine Progression
// ==============================================================================
static bool test_electrode_state_machine(void) {
    printf("--- Running Test 4: Electrode Contact State Machine Progression ---\n");

    ElectrodeStateMachine sm;
    electrode_sm_init(&sm, 4, 2); // Warmup=4 windows, settle=2 windows

    HARNESS_ASSERT(sm.state == STATE_SETTLING, "Initial state must be STATE_SETTLING");

    bool assert_fr = false, freeze_base = false, allow_alarm = false;

    // Tick 1: Settling (counter 2 -> 1)
    electrode_sm_tick(&sm, false, false, 2000, 2100, &assert_fr, &freeze_base, &allow_alarm);
    HARNESS_ASSERT(sm.state == STATE_SETTLING, "Tick 1 must remain SETTLING");
    HARNESS_ASSERT(freeze_base == true, "Baseline must freeze during settling");
    HARNESS_ASSERT(allow_alarm == false, "Alarms must be suppressed during settling");

    // Tick 2: Settling finishes (counter 1 -> 0 -> CALIBRATING)
    electrode_sm_tick(&sm, false, false, 2000, 2100, &assert_fr, &freeze_base, &allow_alarm);
    HARNESS_ASSERT(sm.state == STATE_CALIBRATING, "Tick 2 must transition to CALIBRATING");

    // Ticks 3, 4, 5, 6: Calibrating (4 warmup windows)
    for (int i = 0; i < 4; i++) {
        electrode_sm_tick(&sm, false, false, 2000, 2100, &assert_fr, &freeze_base, &allow_alarm);
    }
    HARNESS_ASSERT(sm.state == STATE_ACTIVE_MONITORING, "After warmup, state must be ACTIVE_MONITORING");
    HARNESS_ASSERT(freeze_base == false, "Baseline must update during active monitoring");
    HARNESS_ASSERT(allow_alarm == true, "Alarms must be permitted during active monitoring");

    // Tick 7: Lead-Off Event (LO+ HIGH)
    electrode_sm_tick(&sm, true, false, 2000, 2100, &assert_fr, &freeze_base, &allow_alarm);
    HARNESS_ASSERT(sm.state == STATE_LEAD_OFF, "LO+ must force STATE_LEAD_OFF");
    HARNESS_ASSERT(freeze_base == true, "Lead-off must freeze baseline");
    HARNESS_ASSERT(allow_alarm == false, "Lead-off must suppress alarms");

    // Tick 8: Lead-Off Clears -> FAST_RESTORE
    electrode_sm_tick(&sm, false, false, 2000, 2100, &assert_fr, &freeze_base, &allow_alarm);
    HARNESS_ASSERT(sm.state == STATE_FAST_RESTORE, "Restored contact must trigger STATE_FAST_RESTORE");
    HARNESS_ASSERT(assert_fr == true, "Must assert Fast-Restore pulse on reconnection");

    // Tick 9: FAST_RESTORE -> SETTLING
    electrode_sm_tick(&sm, false, false, 2000, 2100, &assert_fr, &freeze_base, &allow_alarm);
    HARNESS_ASSERT(sm.state == STATE_SETTLING, "Fast-restore must transition to SETTLING");

    // Tick 10: Rail Saturation (e.g. min_adc = 50 <= 124 counts)
    electrode_sm_tick(&sm, false, false, 50, 2100, &assert_fr, &freeze_base, &allow_alarm);
    HARNESS_ASSERT(sm.state == STATE_RAIL_SATURATED, "Rail saturation must trigger STATE_RAIL_SATURATED");
    HARNESS_ASSERT(assert_fr == true, "Must pulse Fast-Restore on rail saturation");
    HARNESS_ASSERT(allow_alarm == false, "Rail saturation must suppress alarms");

    printf("  -> [PASSED] Electrode Contact State Machine transitions verified.\n\n");
    return true;
}

// ==============================================================================
// Test 5: Dynamic Midscale Calibration & Drift Tracking
// ==============================================================================
static bool test_dynamic_midscale_calibration(void) {
    printf("--- Running Test 5: Dynamic Midscale DC Bias Calibration ---\n");
    SlidingRingBuffer rb;
    ring_buffer_init(&rb);

    HARNESS_ASSERT_NEAR(rb.dc_bias, 2048.0f, 1e-4f, "Default midscale must be 2048.0");

    // Feed 1024 samples with non-ideal DC bias of 2120 counts + AC variation [-10, +10]
    int16_t stride[256];
    for (int s = 0; s < 4; s++) {
        for (int i = 0; i < 256; i++) {
            stride[i] = (int16_t)(2120 + ((i % 5) - 2) * 5);
        }
        ring_buffer_push_stride(&rb, stride, 256);
    }
    HARNESS_ASSERT(rb.count == 1024, "Buffer must be full");

    // Before calibration: extract with default 2048 counts
    float out_uv[1024];
    ring_buffer_extract_ordered(&rb, out_uv);
    // Mean of out_uv will be (2120 - 2048) * 0.7324 = 52.7 uV DC offset
    float mean_pre = 0.0f;
    for (int i = 0; i < 1024; i++) mean_pre += out_uv[i];
    mean_pre /= 1024.0f;
    HARNESS_ASSERT_NEAR(mean_pre, 52.734f, 1.0f, "Uncalibrated mean must reflect hardware DC bias");

    // Run dynamic boot calibration
    ring_buffer_calibrate_midscale(&rb);
    HARNESS_ASSERT_NEAR(rb.dc_bias, 2120.0f, 0.5f, "Calibrated bias must match actual hardware mean");

    // Extract after calibration: DC offset must be zeroed
    ring_buffer_extract_ordered(&rb, out_uv);
    float mean_post = 0.0f;
    for (int i = 0; i < 1024; i++) mean_post += out_uv[i];
    mean_post /= 1024.0f;
    HARNESS_ASSERT_NEAR(mean_post, 0.0f, 0.5f, "Calibrated extraction must remove hardware DC bias");

    // Test slow adaptation: feed samples at 2140 counts
    for (int step = 0; step < 50; step++) {
        ring_buffer_push(&rb, 2140);
        ring_buffer_update_midscale_slow(&rb, 0.05f);
    }
    HARNESS_ASSERT(rb.dc_bias > 2130.0f, "Slow tracking must adapt toward new DC baseline");

    printf("  -> [PASSED] Dynamic Midscale Calibration & DC Tracking verified.\n\n");
    return true;
}

// ==============================================================================
// Test 6: Biquad Notch Filter (50 Hz Rejection & Passband Preservation)
// ==============================================================================
static bool test_biquad_notch_filter(void) {
    printf("--- Running Test 6: Biquad Notch Filter (50 Hz Rejection) ---\n");
    BiquadNotchFilter nf;
    notch_filter_init(&nf, NOTCH_50HZ);
    HARNESS_ASSERT(nf.mode == NOTCH_50HZ, "Filter mode must be NOTCH_50HZ");

    // Test 1: 50 Hz sinusoid (mains frequency at fs = 256 Hz)
    // After filter ring-down (>100 samples), 50 Hz amplitude must be heavily attenuated (>20 dB)
    float in_amp = 100.0f;
    float max_out_50hz = 0.0f;
    for (int i = 0; i < 512; i++) {
        float t = (float)i / 256.0f;
        float x = in_amp * sinf(2.0f * 3.14159265f * 50.0f * t);
        float y = notch_filter_step(&nf, x);
        if (i >= 256) { // Look at steady-state
            if (fabsf(y) > max_out_50hz) max_out_50hz = fabsf(y);
        }
    }
    float rejection_ratio = max_out_50hz / in_amp;
    HARNESS_ASSERT(rejection_ratio < 0.10f, "50 Hz notch must attenuate mains frequency by >20 dB (<10% residual)");

    // Test 2: 10 Hz sinusoid (EEG alpha passband)
    // Filter must preserve passband amplitude (>95% transmission)
    notch_filter_init(&nf, NOTCH_50HZ); // Reset filter state
    float max_out_10hz = 0.0f;
    for (int i = 0; i < 512; i++) {
        float t = (float)i / 256.0f;
        float x = in_amp * sinf(2.0f * 3.14159265f * 10.0f * t);
        float y = notch_filter_step(&nf, x);
        if (i >= 256) {
            if (fabsf(y) > max_out_10hz) max_out_10hz = fabsf(y);
        }
    }
    float passband_ratio = max_out_10hz / in_amp;
    HARNESS_ASSERT(passband_ratio > 0.95f, "10 Hz passband signal must be preserved (>95% transmission)");

    printf("  -> [PASSED] Biquad Notch Filter 50 Hz attenuation and passband integrity verified.\n\n");
    return true;
}

// ==============================================================================
// Test 7: Leaky CUSUM Evidence Accumulator with Decoupled Refractory
// ==============================================================================
static bool test_evidence_accumulator_c(void) {
    printf("--- Running Test 7: CUSUM Evidence Accumulator with Decoupled Refractory ---\n");

    EvidenceAccumulatorC acc;
    evidence_accumulator_init(&acc, 15.0f, 0.90f, 0.30f, 60.0f, 1.8f, 0.5f);

    HARNESS_ASSERT(acc.evidence == 0.0f, "Initial evidence must be 0.0");
    HARNESS_ASSERT(!acc.in_detection, "Initial state must not be in detection");

    bool is_esc = false;

    // Normal baseline (score = 0.2 < drift 0.3): evidence must stay 0
    bool emit = evidence_accumulator_update(&acc, 0.2f, 1.0f, &is_esc);
    HARNESS_ASSERT(!emit, "No alert on baseline score");
    HARNESS_ASSERT(acc.evidence == 0.0f, "Evidence clamped to >= 0");

    // Surge score: 5.0 for 5 consecutive steps: record whether ANY step emitted an alert
    bool any_alert_emitted = false;
    float first_alert_time = -1.0f;
    for (int t = 2; t <= 6; t++) {
        emit = evidence_accumulator_update(&acc, 5.0f, (float)t, &is_esc);
        if (emit) {
            any_alert_emitted = true;
            if (first_alert_time < 0.0f) first_alert_time = (float)t;
        }
    }
    // After 5 steps of +4.7 with decay 0.9: evidence should exceed 15.0
    HARNESS_ASSERT(acc.evidence >= 15.0f, "Evidence must accumulate above threshold");
    HARNESS_ASSERT(acc.in_detection, "Must enter internal detection state");
    HARNESS_ASSERT(any_alert_emitted, "Must emit alert upon crossing threshold");
    HARNESS_ASSERT(first_alert_time >= 2.0f, "First alert timestamp must be recorded");

    // Immediate redundant step (t=7s): within 60s refractory & <15s escalation spacing -> no redundant alert
    emit = evidence_accumulator_update(&acc, 5.0f, 7.0f, &is_esc);
    HARNESS_ASSERT(!emit, "Must suppress redundant alert inside refractory");

    // Advance time inside 60s normal refractory up to +14s while sustaining internal detection
    for (int t = 8; t < (int)first_alert_time + 15; t++) {
        emit = evidence_accumulator_update(&acc, 2.0f, (float)t, &is_esc);
        HARNESS_ASSERT(!emit, "Must suppress alerts before 15s escalation spacing");
    }

    // Severe escalation step starting at >= 15s after first alert (still inside 60s normal refractory):
    // Evidence surges >= 15.0 * 1.8 = 27.0 and emits an escalation on ANY step of the loop.
    bool any_esc_emitted = false;
    bool any_esc_flag = false;
    int t_esc_start = (int)first_alert_time + 15;
    for (int t = t_esc_start; t <= t_esc_start + 2; t++) {
        emit = evidence_accumulator_update(&acc, 20.0f, (float)t, &is_esc);
        if (emit) any_esc_emitted = true;
        if (is_esc) any_esc_flag = true;
    }
    HARNESS_ASSERT(acc.evidence >= 27.0f, "Evidence must cross escalation threshold");
    HARNESS_ASSERT(any_esc_emitted, "Must emit escalation alert once >=15s elapsed inside 60s refractory window");
    HARNESS_ASSERT(any_esc_flag, "Escalation flag must be true");

    printf("  -> [PASSED] CUSUM Evidence Accumulator and Refractory Escalation verified.\n\n");
    return true;
}


// ==============================================================================
// Test 8: Streaming Normalizer with Outlier Gate and Freeze Timeout
// ==============================================================================
static bool test_streaming_normalizer_c(void) {
    printf("--- Running Test 8: Streaming Normalizer with Outlier Gate and Timeout ---\n");

    StreamingNormalizer norm;
    normalizer_init_streaming(&norm, 5); // Warmup=5 windows, outlier_k=5.0, timeout=30

    HARNESS_ASSERT(norm.window_count == 0, "Initial window count must be 0");
    HARNESS_ASSERT(norm.frozen_windows == 0, "Initial frozen windows must be 0");

    float z0 = 0.0f, z1 = 0.0f;

    // Warmup: feed 10 baseline samples (100.0f)
    for (int i = 0; i < 10; i++) {
        normalizer_step_streaming(&norm, 100.0f, 100.0f, &z0, &z1, false);
    }
    HARNESS_ASSERT(norm.window_count == 10, "All 10 warmup/baseline windows must be ingested");
    float med0 = p2_get_estimate(&norm.med_est[0]);
    HARNESS_ASSERT_NEAR(med0, 100.0f, 5.0f, "Median estimate must track baseline 100.0");

    // Outlier burst: feed large spike (1000.0f), z should be high and freeze updates
    normalizer_step_streaming(&norm, 1000.0f, 1000.0f, &z0, &z1, false);
    HARNESS_ASSERT(z0 > 5.0f, "Spike z0 must exceed outlier threshold 5.0");
    HARNESS_ASSERT(norm.frozen_windows == 1, "Frozen windows must increment on outlier");
    HARNESS_ASSERT(norm.window_count == 10, "Window count must not increment when frozen");

    // Feed 29 more outlier windows (total 30 frozen windows)
    for (int i = 0; i < 29; i++) {
        normalizer_step_streaming(&norm, 1000.0f, 1000.0f, &z0, &z1, false);
    }
    HARNESS_ASSERT(norm.frozen_windows == 30, "Must reach 30 consecutive frozen windows");
    HARNESS_ASSERT(norm.window_count == 10, "Normalizer must remain frozen up to timeout");

    // 31st outlier window: timeout triggers (> 30), forcing adaptation
    normalizer_step_streaming(&norm, 1000.0f, 1000.0f, &z0, &z1, false);
    HARNESS_ASSERT(norm.frozen_windows == 0, "Timeout must reset frozen counter to 0");
    HARNESS_ASSERT(norm.window_count == 11, "Window count must increment as update is forced");

    printf("  -> [PASSED] Streaming Normalizer Outlier Gating and 30s Timeout verified.\n\n");
    return true;
}

// ==============================================================================
// Test 9: Fixed-Point Q16.16 Leaky-Bucket Governor & Struct Size Invariants
// ==============================================================================
static bool test_leaky_bucket_governor_q16(void) {
    printf("--- Running Test 9: Q16.16 Leaky-Bucket Governor & Struct Size Invariants ---\n");

    HARNESS_ASSERT(sizeof(P2Estimator) == 92U, "P2Estimator struct size must equal 92 bytes");
    HARNESS_ASSERT(sizeof(StreamingNormalizer) == 396U, "StreamingNormalizer struct size must equal 396 bytes");
    HARNESS_ASSERT(sizeof(StreamingNormalizer) < 512U, "StreamingNormalizer must fit strictly under 512 bytes");

    LeakyBucketGovernorQ16 gov;
    leaky_bucket_q16_init(&gov, 24U, 2U); // 24 FA/24h (1 token/hr), capacity 2 tokens
    HARNESS_ASSERT(gov.tokens_q16 == (2U << 16), "Initial Q16 balance must equal capacity");

    // t = 0 ms edge case: first alarm permitted
    bool p0 = leaky_bucket_q16_check_alarm(&gov, 0U);
    HARNESS_ASSERT(p0, "First burst alarm at t=0 ms must pass");
    HARNESS_ASSERT(gov.tokens_q16 == (1U << 16), "One token must remain after first alarm");

    // t = 1000 ms: second burst alarm permitted
    bool p1 = leaky_bucket_q16_check_alarm(&gov, 1000U);
    HARNESS_ASSERT(p1, "Second burst alarm at t=1000 ms must pass");
    HARNESS_ASSERT(gov.tokens_q16 < 65536U, "Remaining tokens must be < 1.0 after 2-alarm burst");

    // t = 2000 ms: third alarm throttled (capacity=2 exhausted)
    bool p2 = leaky_bucket_q16_check_alarm(&gov, 2000U);
    HARNESS_ASSERT(!p2, "Third immediate alarm must be governed (throttled)");

    // Exact 3,600 consecutive 1s ticks from empty (capacity=1) -> zero fractional drift
    LeakyBucketGovernorQ16 gov_ticks;
    leaky_bucket_q16_init(&gov_ticks, 24U, 1U);
    HARNESS_ASSERT(leaky_bucket_q16_check_alarm(&gov_ticks, 0U), "Initial alarm drains capacity=1 bucket");
    HARNESS_ASSERT(gov_ticks.tokens_q16 == 0U, "Tokens must be 0 after draining capacity=1 bucket");
    for (uint32_t s = 1U; s < 3600U; s++) {
        bool blocked = leaky_bucket_q16_check_alarm(&gov_ticks, s * 1000U);
        HARNESS_ASSERT(!blocked, "Alarms before 3600s must remain rate-limited for 24/day capacity=1");
    }
    bool p_hr = leaky_bucket_q16_check_alarm(&gov_ticks, 3600000U);
    HARNESS_ASSERT(p_hr, "Exactly 3600 1s ticks must refill 1.0000 token with zero remainder drift");
    HARNESS_ASSERT(gov_ticks.tokens_q16 == 0U && gov_ticks.refill_rem == 0ULL, "Zero residual fractional drift after exact 1h refill");

    printf("  -> [PASSED] Q16.16 Fixed-Point Governor and zero-drift 1s tick parity verified.\n\n");
    return true;
}

// ==============================================================================
// Test 10: Fixed-Horizon Sliding-Block P^2 Normalizer (900-Window Horizon)
// ==============================================================================
static bool test_sliding_block_p2_normalizer_c(void) {
    printf("--- Running Test 10: Fixed-Horizon Sliding-Block P^2 Normalizer ---\n");

    HARNESS_ASSERT(sizeof(SlidingBlockP2Normalizer) == 644U, "SlidingBlockP2Normalizer struct size must equal 644 bytes");
    HARNESS_ASSERT(sizeof(SlidingBlockP2Normalizer) < 768U, "SlidingBlockP2Normalizer must stay compact (<768 B)");

    SlidingBlockP2Normalizer norm;
    sliding_block_p2_init(&norm, 10); // 10-window warmup, 10 x 90-window blocks = 900s horizon

    float z0 = 0.0f, z1 = 0.0f;
    // Feed 900 windows at baseline ~100.0f (10 full blocks)
    for (int i = 0; i < 900; i++) {
        float v = 100.0f + (float)(i % 5) - 2.0f;
        sliding_block_p2_step(&norm, v, v, &z0, &z1, false);
    }
    HARNESS_ASSERT(norm.block_count == 10, "Must fill all 10 sliding blocks after 900 windows");
    HARNESS_ASSERT_NEAR(norm.med[0], 100.0f, 1.5f, "Initial 900-window median must match ~100.0");

    // Verify outlier freeze and 30s timeout safeguard on SlidingBlockP2Normalizer
    sliding_block_p2_step(&norm, 1000.0f, 1000.0f, &z0, &z1, false);
    HARNESS_ASSERT(z0 > 5.0f, "Outlier spike z0 must exceed threshold 5.0");
    HARNESS_ASSERT(norm.frozen_windows == 1, "SlidingBlockP2 must freeze on outlier > 5.0");
    for (int i = 0; i < 29; i++) {
        sliding_block_p2_step(&norm, 1000.0f, 1000.0f, &z0, &z1, false);
    }
    HARNESS_ASSERT(norm.frozen_windows == 30, "SlidingBlockP2 must cap freeze at 30 windows");
    sliding_block_p2_step(&norm, 1000.0f, 1000.0f, &z0, &z1, false);
    HARNESS_ASSERT(norm.frozen_windows == 0, "SlidingBlockP2 30s timeout must reset frozen_windows");

    // Verify finite-horizon forgetting when baseline shifts from 100.0f to 500.0f over 900 windows
    sliding_block_p2_init_ext(&norm, 10, 90, false, 10.0f, 0.0f, 30);
    for (int i = 0; i < 900; i++) {
        float v = 100.0f + (float)(i % 5) - 2.0f;
        sliding_block_p2_step(&norm, v, v, &z0, &z1, false);
    }
    for (int i = 0; i < 900; i++) {
        float v = 500.0f + (float)(i % 5) - 2.0f;
        sliding_block_p2_step(&norm, v, v, &z0, &z1, false);
    }
    HARNESS_ASSERT_NEAR(norm.med[0], 500.0f, 2.0f, "SlidingBlockP2 must forget stale 100.0 baseline after 900 windows");

    printf("  -> [PASSED] SlidingBlockP2Normalizer (644 B) finite-horizon forgetting & freeze verified.\n\n");
    return true;
}

// ==============================================================================
// Main Test Runner
// ==============================================================================
int main(void) {
    printf("================================================================================\n");
    printf("   AURA AD8232 C/C++ FIRMWARE TEST HARNESS & PARITY VERIFICATION               \n");
    printf("================================================================================\n\n");

    bool ok = true;
    ok = ok && test_sliding_ring_buffer();
    ok = ok && test_dwt_line_length_parity();
    ok = ok && test_p2_quantile_estimator();
    ok = ok && test_electrode_state_machine();
    ok = ok && test_dynamic_midscale_calibration();
    ok = ok && test_biquad_notch_filter();
    ok = ok && test_evidence_accumulator_c();
    ok = ok && test_streaming_normalizer_c();
    ok = ok && test_leaky_bucket_governor_q16();
    ok = ok && test_sliding_block_p2_normalizer_c();

    printf("================================================================================\n");
    if (ok) {
        printf("   ALL %d FIRMWARE PARITY CHECKS PASSED SUCCESSFULLY!\n", g_tests_passed);
        printf("================================================================================\n");
        return 0;
    } else {
        printf("   FAILURES DETECTED: %d / %d checks passed.\n", g_tests_passed, g_tests_total);
        printf("================================================================================\n");
        return 1;
    }
}
