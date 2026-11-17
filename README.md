# AURA: Adaptive Ultra-Low-Power Recurrent Architecture for Wearable Behind-the-Ear EEG Seizure Monitoring

AURA is an edge-native biopotential inference architecture designed for continuous, ultra-low-power epileptic seizure detection on resource-constrained microcontrollers (ARM Cortex-M4F, Nordic nRF52840) paired with wearable behind-the-ear (BTE) biopotential front-ends (Analog Devices AD8232).

---

## 1. Architectural Overview & System Hierarchy

Ambulatory behind-the-ear EEG presents severe sensing challenges: low signal-to-noise ratio, gross motion artifacts, electrode impedance drift, and strict battery constraints. AURA addresses these through a cascaded hardware-firmware architecture:

```
                           [ Ambulatory 2-Ch BTE EEG ]
                                       │
                                       ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 1: Front-End Acquisition & Filtering                              │
  │ • Dual-channel AD8232 AFE with 0.5–40 Hz 2-pole analog filtering       │
  │ • Nordic SAADC 12-bit acquisition at 256 Hz via EasyDMA & PPI          │
  │ • Cortex-M4F remains in System ON sleep (1.5 µA) during sample capture │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 2: Digital Signal Conditioning & Feature Extraction               │
  │ • Continuous midscale DC tracking (α = 0.001)                          │
  │ • Direct Form I digital biquad notch filter (50/60 Hz mains rejection) │
  │ • Time-domain multiresolution line-length extraction                   │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Raw feature stream
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 3: Streaming Quantile Normalizer                                  │
  │ • Fixed-horizon sliding-block quantile normalizer (SlidingBlockP2)     │
  │ • 10 blocks × 90s = 900s adaptation horizon (644 bytes SRAM)           │
  │ • Algorithmic Safeguards:                                              │
  │   - Safe startup guard during warm-up initialization                   │
  │   - Outlier freeze gate (|z| > 5.0) with 30s timeout safeguard         │
  │   - Hardware contact/rail blanking during electrode saturation         │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Calibrated z-scores
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ Tier 4: CUSUM Evidence Accumulator & Rate Governor                     │
  │ • Leaky CUSUM integrator: S_t = max(0, λ S_{t-1} + (s_t - δ))          │
  │ • Decoupled notification refractory (60s) with 1.8× escalation         │
  │ • Hardware Q16.16 leaky-bucket governor capping alerts by construction │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ Confirmed alert
                                      ▼
                         [ Hardened BLE 5.0 Alert ]
                     (Token-authenticated notification)
```

---

## 2. Hardware Platform & Circuit Specifications

### Target Microcontroller: Nordic Semiconductor nRF52840
- **Core:** 32-bit ARM Cortex-M4F with hardware single-precision FPU @ 64 MHz.
- **Memory:** 1 MB Flash, 256 KB SRAM.
- **Peripherals:** 12-bit 200 ksps SAADC, EasyDMA, Programmable Peripheral Interconnect (PPI), RTC timers, 2.4 GHz BLE 5.0 transceiver.
- **Evaluation Board:** Seeed Studio XIAO nRF52840 / Seeed XIAO BLE Sense.

### Biopotential Front-End: Analog Devices AD8232
- **Topology:** Dual single-lead biopotential instrumentation amplifiers (Left BTE and Right BTE).
- **Gain:** Fixed nominal instrumentation gain $G = 1100\text{ V/V}$ ($A_1 \times A_2 = 100 \times 11$).
- **Filtering:** 2-pole high-pass filter (0.5 Hz cutoff, rejecting $\pm 300\text{ mV}$ electrode DC half-cell offset) and 2-pole Sallen-Key low-pass filter (40.0 Hz cutoff).
- **Sampling:** 12-bit SAADC sampling at 256 Hz with 1.65V mid-supply reference ($V_{\text{DD}} = 3.3\text{V}$), yielding $0.732\ \mu\text{V}$ input-referred resolution per count.
- **Lead-Off Detection:** Continuous monitoring of `LO+` and `LO-` pins for physical electrode detachment.

---

## 3. Firmware Architecture & Implementation

The firmware is structured in modular C99 with zero dynamic heap allocation:

- **Pipeline Header:** [`firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`](firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h) contains:
  - `SlidingRingBuffer`: Double-buffered sample windowing with circular indexing.
  - `BiquadNotchFilter`: Direct Form I 2nd-order IIR notch filter for mains powerline rejection.
  - `SlidingBlockP2Normalizer`: Fixed-horizon streaming quantile tracker (10 blocks $\times$ 90s, weighted piecewise-linear CDF bisection, 644 bytes static RAM).
  - `StreamingNormalizer`: Classical cumulative $P^2$ quantile tracker (396 bytes static RAM).
  - `EvidenceAccumulatorC`: Leaky cumulative evidence integration with decoupled notification refractory.
  - `LeakyBucketGovernorQ16`: Integer fixed-point token bucket rate limiter running on CPU registers without division.
- **Production Sketch:** [`firmware/aura_ad8232_firmware/aura_ad8232_firmware.ino`](firmware/aura_ad8232_firmware/aura_ad8232_firmware.ino) implements the complete acquisition and detection loop.
- **Reference Sketch:** [`firmware/aura_edge_inference/aura_edge_inference.ino`](firmware/aura_edge_inference/aura_edge_inference.ino) implements BLE advertising and peripheral communications.

---

## 4. Building and Flashing

### Toolchain Prerequisites
1. **Arduino CLI** (v1.5+ or Arduino IDE 2.x)
2. **Board Support Package:** `Seeeduino:nrf52` (version 1.1.13+)
   ```bash
   arduino-cli core update-index --additional-urls https://files.seeedstudio.com/arduino/package_seeeduino_boards_index.json
   arduino-cli core install Seeeduino:nrf52
   ```
3. **ARM Embedded Toolchain:** `arm-none-eabi-gcc` (bundled with Seeeduino BSP or standalone GNU Arm Embedded Toolchain)

### Compiling Firmware Sketches
Compile the production firmware sketch targeting the Seeed XIAO nRF52840:
```bash
arduino-cli compile --fqbn Seeeduino:nrf52:xiaonRF52840 firmware/aura_ad8232_firmware
```

Compile the BLE edge inference sketch:
```bash
arduino-cli compile --fqbn Seeeduino:nrf52:xiaonRF52840 firmware/aura_edge_inference
```

### Flashing to Target Hardware
1. Connect the Seeed XIAO nRF52840 board to your host machine via USB-C.
2. Double-tap the hardware reset button to enter bootloader mode. The device mounts as a mass-storage drive (`XIAO-SENSE` or `NRF52BOOT`).
3. Upload via the Arduino CLI:
   ```bash
   arduino-cli upload -p <PORT> --fqbn Seeeduino:nrf52:xiaonRF52840 firmware/aura_ad8232_firmware
   ```
   Or convert the compiled binary to UF2 format using `tools/uf2conv.py` and drag the `.uf2` file into the mounted drive:
   ```bash
   python tools/uf2conv.py --base 0x26000 --family 0xada52840 --convert build/aura_ad8232_firmware.hex --output firmware.uf2
   ```

---

## 5. Repository Structure

```
AURA/
├── configs/                     # Pre-registration configuration manifests
├── docs/
│   ├── verification/            # Hardware size verification artifacts (.map, nm, size outputs)
│   └── EVALUATION_NOTES.md      # Detailed technical and evaluation documentation
├── firmware/
│   ├── aura_ad8232_firmware/    # Production C99/Arduino pipeline and detection sketch
│   ├── aura_edge_inference/     # BLE service and inference sketch
│   └── BUILD_NOTES.md           # UF2 packaging and toolchain build notes
├── tests/
│   ├── test_c_firmware_harness.c # Standalone C unit test harness (zero Python dependencies)
│   └── test_c_harness_and_normalizer_parity.py # Normalizer numerical parity tests
└── tools/
    └── uf2conv.py               # UF2 binary conversion utility
```

---

## 6. Licenses & Attribution

- **Dataset:** SeizeIT2 Behind-The-Ear Wearable EEG Dataset (OpenNeuro `ds005873`), dedicated to the public domain under Creative Commons CC0 1.0 Universal.
- **Reference Algorithms:** $P^2$ quantile estimation algorithm based on Jain & Chlamtac (ACM, 1985).
- **Firmware Code:** Licensed under the project's standard open-source terms.
