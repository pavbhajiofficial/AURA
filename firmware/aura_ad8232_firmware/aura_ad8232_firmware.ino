/*
  ==============================================================================
  AURA AD8232 Production Firmware
  Target Hardware: Seeed Studio XIAO nRF52840 (ARM Cortex-M4F @ 64 MHz)
  Biopotential Front End: Dual Analog Devices AD8232 Modules (Left & Right BTE)

  Engineering & Firmware Specifications:
  1. 1024-Sample Sliding Ring Buffer with 256-Sample Stride (4.0s @ 256 Hz):
     - Maintains 1024 samples (4.0 seconds @ 256 Hz) for Channel 0 & Channel 1.
     - Advances with 256 samples (1.0 second) evaluation stride.
     - 12-bit SAADC resolution configured via analogReadResolution(12).
  2. True 5-Level Daubechies-4 (db4) DWT Sub-band Line-Length Extraction:
     - Exact multiresolution filter bank matching PyWavelets wavedec(x, 'db4', level=4).
     - Sub-bands: cD1 (64-128 Hz), cD2 (32-64 Hz), cD3 (16-32 Hz), cD4 (8-16 Hz), cA4 (0-8 Hz).
     - Computes line-length sum_{i=1}^{N-1} |b[i] - b[i-1]| on each sub-band.
     - Extracts max sub-band line-length across the 5 bands for each channel.
  3. Constant-Memory Streaming Robust Normalizer (P^2 Algorithm):
     - Dynamically tracks running Median and MAD in O(1) RAM (~40 bytes/channel).
     - Eliminates 15-minute 900-window historical buffer.
  4. Electrode Contact State Machine:
     - Active monitoring of LO+ / LO- pins across both channels.
     - Freezes baseline and suppresses alarms during lead-off and saturation.
     - Optional Fast-Restore (FR) pin pulsing (when custom hardware routes LFCSP pin 15).
  5. Evaluated Dual-Channel Biophysical Classifier:
     - s = max(z0, z1), alarm on s >= threshold for consecutive evaluation strides.
  ==============================================================================
*/

#include <Arduino.h>
#include <Adafruit_TinyUSB.h>
#include "aura_ad8232_pipeline.h"
#include "aura_ad8232_saadc.h"

// System Components
static StreamingNormalizer g_normalizer;
static ElectrodeStateMachine g_sm;
static SlidingRingBuffer g_ring_ch0;
static SlidingRingBuffer g_ring_ch1;
static BiquadNotchFilter g_notch_ch0;
static BiquadNotchFilter g_notch_ch1;

// Operational Clinical Thresholds (calibrated in LOPO validation)
const float LINE_LENGTH_OPERATIONAL_THRESHOLD = 3.95f; // Operates near ~45 FA/24h
const int CONSECUTIVE_ALARMS_REQUIRED = 2;              // Temporal persistence (6s latency floor)
static int g_consecutive_detections = 0;

// Working Buffers for 1.0s Stride (256 SPS) and 4.0s Window (1024 SPS)
static int16_t s_stride_buf_ch0[DWT_STRIDE_SAMPLES];
static int16_t s_stride_buf_ch1[DWT_STRIDE_SAMPLES];
static float s_window_uv_ch0[DWT_WINDOW_SAMPLES];
static float s_window_uv_ch1[DWT_WINDOW_SAMPLES];
static float s_subband_ll_ch0[DWT_NUM_BANDS];
static float s_subband_ll_ch1[DWT_NUM_BANDS];

void initCycleCounter() {
#if defined(__arm__) || defined(ARDUINO)
    DEMCR |= (1 << 24);
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1;
#endif
}

void setup() {
    Serial.begin(115200);

    // Set 12-bit SAADC Resolution on Nordic nRF52840 (0 to 4095 range)
#if defined(ARDUINO)
    analogReadResolution(12);
#endif

    init_ad8232_gpio();
    initCycleCounter();

    ring_buffer_init(&g_ring_ch0);
    ring_buffer_init(&g_ring_ch1);
    notch_filter_init(&g_notch_ch0, NOTCH_50HZ);
    notch_filter_init(&g_notch_ch1, NOTCH_50HZ);
    normalizer_init_streaming(&g_normalizer, 60);
    electrode_sm_init(&g_sm, 60, 2);

#ifdef LED_RED
    pinMode(LED_RED, OUTPUT);
    digitalWrite(LED_RED, HIGH);
#endif
#ifdef LED_GREEN
    pinMode(LED_GREEN, OUTPUT);
    digitalWrite(LED_GREEN, HIGH);
#endif
#ifdef LED_BLUE
    pinMode(LED_BLUE, OUTPUT);
    digitalWrite(LED_BLUE, LOW); // Initial blue LED during settling
#endif

    delay(2000);
    Serial.println(F("\n================================================================================"));
    Serial.println(F("   AURA AD8232: Streaming Edge Seizure Monitor (Seeed XIAO nRF52840)          "));
    Serial.println(F("   Hardware: Dual AD8232 (G=1100) + 12-bit SAADC (256 Hz)                      "));
    Serial.println(F("   Buffer: 1024-Sample Sliding Ring Buffer with 256-Sample Stride (4s / 1s)    "));
    Serial.println(F("   Feature: True 5-Level db4 DWT Sub-band Line-Length [cD1..cD4, cA4]          "));
    Serial.println(F("   Normalization: Constant-Memory P^2 Streaming Quantiles (O(1) RAM)           "));
    Serial.println(F("   Artifact Defense: Dual-Channel Rail Checking + Lead-Off State Machine       "));
    Serial.println(F("   Classifier: Evaluated Calibrated Dual-Ch Line-Length + Temporal Persistence  "));
    Serial.println(F("================================================================================\n"));
}

// Ingest a 1.0-second biopotential stride (256 samples), update 1024-sample ring buffer, and evaluate detector
bool process_biopotential_stride(
    const int16_t* ch0_stride,
    const int16_t* ch1_stride,
    int n_stride_samples,
    bool lo_p0, bool lo_m0,
    bool lo_p1, bool lo_m1,
    float* out_z_screener,
    uint32_t* out_cycles_spent
) {
    uint32_t t_start = DWT_CYCCNT;

    bool any_lead_off = (lo_p0 || lo_m0 || lo_p1 || lo_m1);

    // 1. Ingest new 256 samples into Channel 0 and Channel 1 sliding ring buffers
    ring_buffer_push_stride(&g_ring_ch0, ch0_stride, n_stride_samples);
    ring_buffer_push_stride(&g_ring_ch1, ch1_stride, n_stride_samples);

    // Check min/max ADC values across current stride for rail saturation
    uint16_t min_adc = 4095;
    uint16_t max_adc = 0;
    for (int i = 0; i < n_stride_samples; i++) {
        uint16_t v0 = (uint16_t)ch0_stride[i];
        uint16_t v1 = (uint16_t)ch1_stride[i];
        if (v0 < min_adc) min_adc = v0;
        if (v0 > max_adc) max_adc = v0;
        if (v1 < min_adc) min_adc = v1;
        if (v1 > max_adc) max_adc = v1;
    }

    // 2. Electrode Contact State Machine
    bool assert_fr = false;
    bool freeze_base = false;
    bool allow_alarm = false;
    electrode_sm_tick(
        &g_sm, any_lead_off, false, min_adc, max_adc,
        &assert_fr, &freeze_base, &allow_alarm
    );

#if defined(PIN_AD8232_FR)
    if (assert_fr) {
        pulse_fast_restore(15);
    }
#endif

    // Wait until full 1024-sample window is primed
    if (g_ring_ch0.count < DWT_WINDOW_SAMPLES) {
        *out_z_screener = 0.0f;
        *out_cycles_spent = DWT_CYCCNT - t_start;
        return false;
    }

    // Auto-calibrate midscale DC bias on initial priming (replaces fixed 2048 count assumption)
    if (g_ring_ch0.dc_bias == 2048.0f) {
        ring_buffer_calibrate_midscale(&g_ring_ch0);
        ring_buffer_calibrate_midscale(&g_ring_ch1);
    } else if (allow_alarm) {
        // Slow diurnal DC tracking during active artifact-free monitoring (alpha = 0.0005)
        ring_buffer_update_midscale_slow(&g_ring_ch0, 0.0005f);
        ring_buffer_update_midscale_slow(&g_ring_ch1, 0.0005f);
    }

    // 3. Extract Ordered 1024-sample input-referred uV Windows (calibrated midscale)
    ring_buffer_extract_ordered(&g_ring_ch0, s_window_uv_ch0);
    ring_buffer_extract_ordered(&g_ring_ch1, s_window_uv_ch1);

    // Apply configurable 50 Hz mains notch filter
    notch_filter_process_window(&g_notch_ch0, s_window_uv_ch0, DWT_WINDOW_SAMPLES);
    notch_filter_process_window(&g_notch_ch1, s_window_uv_ch1, DWT_WINDOW_SAMPLES);

    // 4. Compute True 5-Level Daubechies-4 (db4) DWT Sub-band Line-Length
    float raw_ll_ch0 = 0.0f;
    float raw_ll_ch1 = 0.0f;
    compute_window_dwt_line_length(s_window_uv_ch0, s_subband_ll_ch0, &raw_ll_ch0);
    compute_window_dwt_line_length(s_window_uv_ch1, s_subband_ll_ch1, &raw_ll_ch1);

    // 5. Constant-Memory Streaming Robust Normalizer (P^2 Algorithm)
    float z0 = 0.0f, z1 = 0.0f;
    normalizer_step_streaming(&g_normalizer, raw_ll_ch0, raw_ll_ch1, &z0, &z1, freeze_base);

    // Evaluated detector: s = max(z0, z1)
    float s_screener = fmaxf(z0, z1);
    *out_z_screener = s_screener;

    // 6. Temporal Persistence Decision Rule
    bool alarm_triggered = false;
    if (allow_alarm && (s_screener >= LINE_LENGTH_OPERATIONAL_THRESHOLD)) {
        g_consecutive_detections++;
        if (g_consecutive_detections >= CONSECUTIVE_ALARMS_REQUIRED) {
            alarm_triggered = true;
        }
    } else {
        g_consecutive_detections = 0;
    }

    *out_cycles_spent = DWT_CYCCNT - t_start;
    return alarm_triggered;
}

void loop() {
    // 1. Read AD8232 Lead-Off Status from GPIOs
    bool lo_p0 = digitalRead(PIN_AD8232_CH0_LOP);
    bool lo_m0 = digitalRead(PIN_AD8232_CH0_LOM);
    bool lo_p1 = digitalRead(PIN_AD8232_CH1_LOP);
    bool lo_m1 = digitalRead(PIN_AD8232_CH1_LOM);

    // 2. Ingest 256 samples (1.0s stride) from SAADC
    // In production firmware, samples are filled via EasyDMA ping-pong buffer
    for (int i = 0; i < DWT_STRIDE_SAMPLES; i++) {
        s_stride_buf_ch0[i] = (int16_t)analogRead(PIN_AD8232_CH0_OUT);
        s_stride_buf_ch1[i] = (int16_t)analogRead(PIN_AD8232_CH1_OUT);
    }

    // 3. Execute Evaluated Pipeline
    float z_screener = 0.0f;
    uint32_t cycles_spent = 0;
    bool alarm_triggered = process_biopotential_stride(
        s_stride_buf_ch0, s_stride_buf_ch1, DWT_STRIDE_SAMPLES,
        lo_p0, lo_m0, lo_p1, lo_m1,
        &z_screener, &cycles_spent
    );

    // 4. Update LED Indicators
#if defined(LED_RED) && defined(LED_GREEN) && defined(LED_BLUE)
    if (alarm_triggered) {
        digitalWrite(LED_RED, LOW);   // RED ON: Confirmed Seizure Alarm
        digitalWrite(LED_GREEN, HIGH);
        digitalWrite(LED_BLUE, HIGH);
    } else if (g_sm.state == STATE_ACTIVE_MONITORING) {
        digitalWrite(LED_RED, HIGH);
        digitalWrite(LED_GREEN, LOW); // GREEN ON: Normal Monitoring
        digitalWrite(LED_BLUE, HIGH);
    } else {
        digitalWrite(LED_RED, HIGH);
        digitalWrite(LED_GREEN, HIGH);
        digitalWrite(LED_BLUE, LOW);  // BLUE ON: Settling / Lead-Off
    }
#endif

    // 5. Diagnostic Serial Output
    Serial.print(F("[AURA-AD8232] State: "));
    Serial.print(g_sm.state);
    Serial.print(F(" | Z_LL: "));
    Serial.print(z_screener, 2);
    Serial.print(F(" | Alarm: "));
    Serial.print(alarm_triggered ? 1 : 0);
    Serial.print(F(" | Cycles: "));
    Serial.println(cycles_spent);

    delay(1000);
}
