/*
  aura_ble.h - BLE alarm link for AURA (Seeed XIAO nRF52840)

  REQUIREMENTS
    * Arduino core: "Seeed nRF52 Boards" (the Adafruit-based core that provides <bluefruit.h>).
      The "Seeed nRF52 mbed-enabled Boards" core does NOT have Bluefruit; use ArduinoBLE there instead.
    * Put this file next to aura_edge_inference.ino.

  WIRE PROTOCOL (Nordic UART Service, newline-terminated ASCII, device -> laptop/phone)
    HB,<state>,<device_ms>                                      once per second (state 0=normal 1=eval 2=alarm)
    ALARM,<seq>,<device_ms>,<exit_step>,<p_seiz_x1000>,<cycles> confirmed alarm (hysteresis passed)
    TEST,<seq>,<device_ms>,0,0,0                                alarm sent on request, for demos
    PONG,<id>,<device_ms>                                       reply to PING,<id> (latency measurement)
  Commands (laptop/phone -> device): PING,<id>   TEST

  Integration (4 edits in aura_edge_inference.ino):
    1) after  #include "aura_pipeline.h"     add   #include "aura_ble.h"
    2) in setup(), after Serial.begin(...)  add   aura_ble::begin("AURA-Demo");
    3) inside  if (consecutive_seizure_count >= CONSECUTIVE_REQUIRED) { ... }
                                            add   aura_ble::alarm(exit_step, prob_seiz, cycles, millis());
    4) replace  delay(2500);                with  aura_ble::wait_ms(2500, consecutive_seizure_count >= CONSECUTIVE_REQUIRED ? 2 : 0);

  NOTES
    * Probabilities are sent as integers (x1000): printf("%f") is often unavailable in nano libc builds.
    * With BLE connected, SoftDevice interrupts can inflate DWT cycle counts. Benchmark cycles with BLE off.
    * One central (laptop OR phone) at a time by default.
*/
#pragma once
#include <Arduino.h>
#include <bluefruit.h>

namespace aura_ble {

static BLEUart uart;
static uint16_t seq = 0;
static uint32_t last_hb_ms = 0;
static uint32_t last_alarm_ms = 0;
static bool alarm_ever = false;
static char rx_line[40];
static uint8_t rx_len = 0;

static const uint32_t HEARTBEAT_MS = 1000;
static const uint32_t ALARM_REFRACTORY_MS = 15000;  // suppress repeat alarms for this long

inline void begin(const char *name = "AURA-Demo") {
  Bluefruit.begin();
  Bluefruit.setTxPower(0);                  // 0 dBm is plenty for a desk/room demo
  Bluefruit.setName(name);
  Bluefruit.Periph.setConnInterval(6, 12);  // 7.5-15 ms (units of 1.25 ms) -> low notify latency
  uart.begin();

  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addTxPower();
  Bluefruit.Advertising.addService(uart);
  Bluefruit.ScanResponse.addName();
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.setInterval(32, 244);  // units of 0.625 ms
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.start(0);              // 0 = advertise forever
}

// True when a central is connected AND has enabled notifications.
inline bool linked() { return Bluefruit.connected() && uart.notifyEnabled(); }

inline void sendLine(const char *s) {
  if (!linked()) return;
  uart.write((const uint8_t *)s, strlen(s));
}

inline void heartbeat(uint8_t state, uint32_t now_ms) {
  if (now_ms - last_hb_ms < HEARTBEAT_MS) return;
  last_hb_ms = now_ms;
  char m[32];
  snprintf(m, sizeof m, "HB,%u,%lu\n", state, (unsigned long)now_ms);
  sendLine(m);
}

// Returns true if an alarm message was actually sent (not suppressed by the refractory period).
inline bool alarm(uint8_t exit_step, float p_seiz, uint32_t cycles, uint32_t now_ms, bool is_test = false) {
  if (!is_test && alarm_ever && (now_ms - last_alarm_ms) < ALARM_REFRACTORY_MS) return false;
  alarm_ever = true;
  last_alarm_ms = now_ms;
  char m[64];
  snprintf(m, sizeof m, "%s,%u,%lu,%u,%d,%lu\n", is_test ? "TEST" : "ALARM", (unsigned)seq++,
           (unsigned long)now_ms, (unsigned)exit_step, (int)(p_seiz * 1000.0f), (unsigned long)cycles);
  sendLine(m);
  return true;
}

inline void handleLine(const char *line, uint32_t now_ms) {
  if (strncmp(line, "PING,", 5) == 0) {
    char m[64];
    snprintf(m, sizeof m, "PONG,%.12s,%lu\n", line + 5, (unsigned long)now_ms);
    sendLine(m);
  } else if (strcmp(line, "TEST") == 0) {
    alarm(0, 0.0f, 0, now_ms, true);
  }
}

// Call often (the wait_ms() helper below does it for you).
inline void poll(uint32_t now_ms) {
  while (uart.available()) {
    int c = uart.read();
    if (c < 0) break;
    if (c == '\n' || c == '\r') {
      if (rx_len > 0) {
        rx_line[rx_len] = 0;
        handleLine(rx_line, now_ms);
        rx_len = 0;
      }
    } else if (rx_len < sizeof(rx_line) - 1) {
      rx_line[rx_len++] = (char)c;
    }
  }
}

// Non-blocking replacement for delay(): keeps the link serviced and heartbeats flowing.
inline void wait_ms(uint32_t ms, uint8_t state) {
  uint32_t t0 = millis();
  while (millis() - t0 < ms) {
    poll(millis());
    heartbeat(state, millis());
    delay(5);
  }
}

}  // namespace aura_ble
