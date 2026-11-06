/*
  ==============================================================================
  AURA: Self-Calibrating Streaming Edge Seizure Detection & Inference System
  Target Hardware: Seeed Studio XIAO nRF52840 (ARM Cortex-M4F @ 64 MHz)
  
  Architectural Mechanisms Implemented:
    [Tier 1] Always-On Micro-Energy Wake-Gate (energy bypass on quiescent baseline)
    [Tier 2] Mechanism 1: Self-Calibrating Online Normalizer (running mean/std)
    [Tier 3] Mechanism 2: Streaming Wavelet-Recurrent Inference with Early Exit
             - Subbands ordered finest-first (Level 1: 64-128 Hz evaluated first)
             - Exits early at Step 0/1 on confident normal windows (saves 40-50% compute)
             - Never exits early to declare seizure, protecting clinical sensitivity
    [Tier 4] Temporal Hysteresis Filter (eliminates single-window false alarms)
  
  Hardware Indicator:
    - BLUE   LED : System Initializing / Booting
    - GREEN  LED : Background Quiescent EEG (Tier 1 Gate or Tier 3 Normal)
    - YELLOW LED : Anomalous Energy detected, FastGRNN evaluating
    - RED    LED : Confirmed Seizure Alarm (Latency <= 1.0s)
  ==============================================================================
*/

#include <Arduino.h>
#include <Adafruit_TinyUSB.h>
#include <math.h>

#include "fastgrnn_weights.h"
#include "benchmark_windows.h"
#include "aura_pipeline.h"
#include "aura_ble.h"

// --- Tier 1 Calibrated Energy Threshold ---
const float WAKE_GATE_ENERGY_THRESHOLD = 269.18f;

// --- Tier 4 Temporal Hysteresis Filter Configuration ---
const int CONSECUTIVE_REQUIRED = 2;
int consecutive_seizure_count = 0;

// Device-side Online Normalizer State (Mechanism 1)
OnlineNormalizer device_normalizer;

// Enable ARM Cortex-M4 Cycle Counter for microsecond timing
void initCycleCounter() {
  DEMCR |= (1 << 24);   // Enable TRCENA
  DWT_CYCCNT = 0;
  DWT_CTRL |= 1;        // Enable CYCCNT
}

// LED Status Helper (Active LOW on Seeed XIAO nRF52840)
void setStatusLED(bool red, bool green, bool blue) {
#ifdef LED_RED
  digitalWrite(LED_RED, red ? LOW : HIGH);
#endif
#ifdef LED_GREEN
  digitalWrite(LED_GREEN, green ? LOW : HIGH);
#endif
#ifdef LED_BLUE
  digitalWrite(LED_BLUE, blue ? LOW : HIGH);
#endif
}

void setup() {
  Serial.begin(115200);

#ifdef LED_RED
  pinMode(LED_RED, OUTPUT);
#endif
#ifdef LED_GREEN
  pinMode(LED_GREEN, OUTPUT);
#endif
#ifdef LED_BLUE
  pinMode(LED_BLUE, OUTPUT);
#endif

  // Boot sequence: Blue LED on
  setStatusLED(false, false, true);
  initCycleCounter();

  // Initialize Mechanism 1: Online Normalizer with population prior
  normalizer_init(&device_normalizer, DEFAULT_ALPHA, DEFAULT_WARMUP_WINDOWS);

  aura_ble::begin("AURA-Demo");

  delay(2000); // Allow Serial Monitor time to open
  Serial.println(F("\n================================================================================"));
  Serial.println(F("   AURA: Self-Calibrating Streaming Seizure Detector (Seeed XIAO nRF52840)      "));
  Serial.println(F("   Target: ARM Cortex-M4F @ 64 MHz | RAM: 256KB | 1MB Flash                     "));
  Serial.println(F("   Architecture: Multi-Head FastGRNN + Streaming Early Exit (Mechanism 2)       "));
  Serial.println(F("   Self-Calibration: Device-side Online Log-Feature Normalizer (Mechanism 1)   "));
  Serial.println(F("================================================================================\n"));
}

int sample_index = 0;

void loop() {
  const BenchmarkWindow &sample = BENCHMARK_SAMPLES[sample_index];

  Serial.println(F("--------------------------------------------------------------------------------"));
  Serial.print(F(">>> Ingesting EEG Window: "));
  Serial.println(sample.label);
  Serial.print(F("    Window Energy: "));
  Serial.print(sample.energy);
  Serial.print(F(" | Wake-Gate Threshold: "));
  Serial.println(WAKE_GATE_ENERGY_THRESHOLD);

  // --- TIER 1: Micro-Energy Wake Gate ---
  if (sample.energy < WAKE_GATE_ENERGY_THRESHOLD) {
    // Quiescent background EEG: update normalizer and sleep
    normalizer_update(&device_normalizer, true);
    consecutive_seizure_count = 0;
    setStatusLED(false, true, false); // GREEN LED (Normal / Sleep)

    Serial.println(F("  [TIER 1 WAKE-GATE]: Energy below threshold."));
    Serial.println(F("  [POWER SAVING]    : FastGRNN Bypassed (Cortex-M4 Sleeps)."));
    Serial.println(F("  [STATUS]          : NORMAL BACKGROUND EEG"));

    aura_ble::telemetry(sample_index, sample.energy, 0, 0, 1.0f, 0.0f, 0, 0, millis());
  } 
  else {
    // Anomalous Energy detected: Invoke Tier 3 Streaming FastGRNN with Early Exit
    Serial.println(F("  [TIER 1 WAKE-GATE]: Anomaly Detected -> WAKING FastGRNN!"));
    setStatusLED(true, true, false); // YELLOW (Red + Green): Anomaly Evaluation

    float prob_norm = 0.0f;
    float prob_seiz = 0.0f;
    StageCycleBreakdown breakdown = {0};

    // Run On-Chip Streaming DWT & FastGRNN Pipeline directly on raw EEG biopotentials (1024 samples @ 256 Hz in uV)
    int raw_prediction = run_streaming_pipeline_raw(
        &device_normalizer,
        sample.raw_samples,
        1024,
        EXIT_THRESHOLDS[0],
        prob_norm,
        prob_seiz,
        breakdown
    );

    int exit_step = breakdown.exit_step;
    uint32_t cycles = breakdown.total_cycles;
    float latency_us = (float)cycles / (SystemCoreClock / 1000000.0f);
    // Measured compute energy savings relative to full-pass 5-level DWT + FastGRNN baseline
    const uint32_t FULL_PASS_BASELINE_CYCLES = 48924;
    float energy_saved_pct = (cycles < FULL_PASS_BASELINE_CYCLES) ?
        ((1.0f - ((float)cycles / (float)FULL_PASS_BASELINE_CYCLES)) * 100.0f) : 0.0f;

    Serial.print(F("  [TIER 3 FastGRNN] : Streamed to Step "));
    Serial.print(exit_step);
    if (exit_step < 4) {
      Serial.print(F(" (EARLY EXIT - Wavelet compute saved: "));
      Serial.print(energy_saved_pct, 1);
      Serial.println(F("%)"));
    } else {
      Serial.println(F(" (Full-pass evaluated across all 5 bands)"));
    }

    Serial.print(F("  [TOTAL CYCLES]    : "));
    Serial.print(cycles);
    Serial.print(F(" cycles ("));
    Serial.print(latency_us, 1);
    Serial.println(F(" us @ 64MHz)"));

    // Per-stage measured cycle breakdown from ARM DWT_CYCCNT
    Serial.println(F("  [STAGE BREAKDOWN] :"));
    for (int s = 0; s <= exit_step; s++) {
      Serial.print(F("    - Step "));
      Serial.print(s);
      Serial.print(F(": DWT="));
      Serial.print(breakdown.dwt_cycles[s]);
      Serial.print(F(" cyc, Norm="));
      Serial.print(breakdown.norm_cycles[s]);
      Serial.print(F(" cyc, FastGRNN="));
      Serial.print(breakdown.grnn_cycles[s]);
      Serial.print(F(" cyc, Head="));
      Serial.print(breakdown.head_cycles[s]);
      Serial.print(F(" cyc | Total="));
      Serial.print(breakdown.step_total_cycles[s]);
      Serial.println(F(" cyc"));
    }

    Serial.print(F("  [CONFIDENCE]      : Normal: "));
    Serial.print(prob_norm * 100.0f, 1);
    Serial.print(F("% | Seizure: "));
    Serial.print(prob_seiz * 100.0f, 1);
    Serial.println(F("%"));


    // --- TIER 4: Temporal Hysteresis Filter ---
    if (raw_prediction == 1) {
      consecutive_seizure_count++;
      if (consecutive_seizure_count >= CONSECUTIVE_REQUIRED) {
        setStatusLED(true, false, false); // RED LED (Seizure Confirmed)
        Serial.println(F("\n  🚨 [TIER 4 HYSTERESIS]: CONFIRMED SEIZURE DETECTED! 🚨"));
        Serial.println(F("  🚨 [CLINICAL ALERT]   : Latency <= 1.0s | Alarm Dispatched! 🚨\n"));
        aura_ble::alarm(exit_step, prob_seiz, cycles, millis());
      } else {
        Serial.println(F("  [TIER 4 HYSTERESIS]: Positive window 1/2 (suppressed pending confirmation)."));
      }
    } else {
      consecutive_seizure_count = 0;
      setStatusLED(false, true, false); // GREEN LED
      Serial.println(F("  [STATUS]          : FastGRNN verified normal EEG."));
    }

    aura_ble::telemetry(sample_index, sample.energy, 1, exit_step, prob_norm, prob_seiz, cycles, consecutive_seizure_count, millis());
  }

  sample_index = (sample_index + 1) % 6;
  aura_ble::wait_ms(2500, consecutive_seizure_count >= CONSECUTIVE_REQUIRED ? 2 : 0);
}
