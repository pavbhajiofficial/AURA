/*
  ==============================================================================
  firmware/aura_ad8232_firmware/aura_ad8232_saadc.h

  Hardware Peripheral Configuration for Nordic nRF52840:
  - 2-Channel Analog Biopotential Acquisition (Dual AD8232 modules)
  - Hardware TIMER triggering SAADC through PPI (Programmable Peripheral Interconnect)
  - EasyDMA double-buffering: Zero CPU intervention during sample collection
  - CPU remains in System ON Sleep (1.5 uA) between 1.0s window completions
  ==============================================================================
*/

#pragma once

#if defined(ARDUINO)
  #include <Arduino.h>
#else
  #include <stdint.h>
  #include <stdbool.h>
#endif

// --- Pin Definitions on Seeed Studio XIAO nRF52840 ---
#define PIN_AD8232_CH0_OUT    A0    // P0.02 / AIN0 (Left Behind-the-Ear)
#define PIN_AD8232_CH1_OUT    A1    // P0.03 / AIN1 (Right Behind-the-Ear)
#define PIN_AD8232_CH0_LOP    D2    // P0.28 (Lead-Off Positive Ch0)
#define PIN_AD8232_CH0_LOM    D3    // P0.29 (Lead-Off Negative Ch0)
#define PIN_AD8232_CH1_LOP    D4    // P0.04 (Lead-Off Positive Ch1)
#define PIN_AD8232_CH1_LOM    D5    // P0.05 (Lead-Off Negative Ch1)
#define PIN_AD8232_FR         D6    // P1.11 (Hardware Fast-Restore Control)
#define PIN_AD8232_SDN        D7    // P1.12 (Analog Front-End Shutdown Control)

#define SAMPLING_RATE_HZ      256
#define WINDOW_SAMPLES        (SAMPLING_RATE_HZ * 1) // 1.0-second window stride
#define NUM_CHANNELS          2

// SAADC 12-bit Double-Buffer Array (EasyDMA RAM target)
static int16_t saadc_buffer_ping[NUM_CHANNELS * WINDOW_SAMPLES];
static int16_t saadc_buffer_pong[NUM_CHANNELS * WINDOW_SAMPLES];
static volatile bool buffer_ready_flag = false;
static volatile int active_buffer_id = 0; // 0 = ping, 1 = pong

inline void init_ad8232_gpio() {
#if defined(ARDUINO)
    pinMode(PIN_AD8232_CH0_LOP, INPUT);
    pinMode(PIN_AD8232_CH0_LOM, INPUT);
    pinMode(PIN_AD8232_CH1_LOP, INPUT);
    pinMode(PIN_AD8232_CH1_LOM, INPUT);
    pinMode(PIN_AD8232_FR, OUTPUT);
    digitalWrite(PIN_AD8232_FR, LOW);
    pinMode(PIN_AD8232_SDN, OUTPUT);
    digitalWrite(PIN_AD8232_SDN, HIGH); // Enable AD8232 analog front end
#endif
}

inline void pulse_fast_restore(uint32_t duration_ms = 15) {
#if defined(ARDUINO)
    digitalWrite(PIN_AD8232_FR, HIGH);
    delay(duration_ms);
    digitalWrite(PIN_AD8232_FR, LOW);
#endif
}

inline void set_ad8232_power_mode(bool active) {
#if defined(ARDUINO)
    // Driving SDN LOW shuts down AD8232 internal bias and reduces current to <1 uA
    digitalWrite(PIN_AD8232_SDN, active ? HIGH : LOW);
#endif
}
