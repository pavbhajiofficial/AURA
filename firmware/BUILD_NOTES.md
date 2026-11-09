# Firmware Build & UF2 Packaging Documentation

> **Status Notice:**
> This document is an **unverified build template** provided for reference and hardware reproduction. 
> The bundled binary `aura_edge_inference.uf2` is an evaluation artifact. It has not been rebuilt in this continuous integration environment. The toolchain commands below represent the template procedure for target hardware compilation.

---

## 1. Binary & Source Tree Integrity Hashes

### Packaged UF2 Binary
- **File:** `aura_edge_inference.uf2`
- **SHA-256:** `36c1aea42f33cdc7417805a82503e1bbe699eb4825717502e1fc9c2bb371da7f`
- **Target Family:** Nordic nRF52840 (family ID `0xada52840`, flash offset `0x26000` above S140 SoftDevice)

### Firmware Source Tree Hashes
- `firmware/aura_edge_inference/aura_ble.h`: `c7fa82088b6e52ef88b7050fcd2004774e9a4fa738a1fe84c4eaa0c8a4fbfc1a`
- `firmware/aura_edge_inference/aura_edge_inference.ino`: `63fd7558dd779b174b99830aa342f7e0ac8a0d7dde97bf1b11e56ff6069ab196`
- `firmware/aura_edge_inference/aura_pipeline.h`: `ba7d01f6c8dacc0e501e178604fa384d0f431f6a97ee79ec0afa29f07d7a947e`
- `firmware/aura_edge_inference/benchmark_windows.h`: `acf6bd1b3ccb7e882431e4fdec1308619aec9d66fa9b5798bbd576fa537414e7`
- `firmware/aura_edge_inference/fastgrnn_weights.h`: `7a678b5378adda72b5f8108ad2e601ffbb3f417bf717177522f6b04b8c301a16`
- `firmware/aura_ad8232_firmware/aura_ad8232_firmware.ino`: `e06215ba2be05b970fd2981221fbf9959d97b9bae210f4a7c324609ce41df8be`
- `firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h`: `ee37dc6575fb987759ef2c810408fa9fe6fccf1f37df2054c9d16a7b2547dc38`
- `firmware/aura_ad8232_firmware/aura_ad8232_saadc.h`: `9422249ab0dde0af5c20cdca21b7bf96173e2e773a4c44b8baebcf4af05832c4`

---

## 2. Target Architecture & Hardware Platform
- **Target Microcontroller:** Nordic Semiconductor nRF52840 (ARM Cortex-M4F with hardware FPU @ 64 MHz, 256 KB SRAM, 1 MB Flash)
- **Target Evaluation Board:** Seeed Studio XIAO nRF52840 / Adafruit Feather nRF52840 Express
- **Bootloader:** Adafruit / Seeed UF2 Bootloader (family ID `0xada52840`)
- **SoftDevice:** Nordic S140 ULP BLE SoftDevice (reserves flash `0x00000 - 0x25FFF`)

---

## 3. Template Build & Packaging Procedure

The following procedure outlines how to compile the edge inference sketch [`firmware/aura_edge_inference/aura_edge_inference.ino`](file:///c:/Users/kurap/OneDrive/Desktop/Semester%203/Embedded%20Systems%20Architecture/AURA/AURA/firmware/aura_edge_inference/aura_edge_inference.ino) from source using the Arduino CLI.

### Prerequisites & Board Core
1. **Arduino CLI or IDE:** Version 2.x
2. **Board Support Package (BSP):** `Seeeduino:nrf52` (version 1.1.1+) or `adafruit:nrf52` (version 1.3.0+)
3. **External Libraries:**
   - `Adafruit TinyUSB` (included with nRF52 core)
   - Standard C/C++ math and runtime libraries (`libm`)

### Compilation Command Template
```bash
arduino-cli compile \
  --fqbn Seeeduino:nrf52:xiaonRF52840 \
  --build-property "compiler.c.extra_flags=-O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard" \
  --build-property "compiler.cpp.extra_flags=-O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard" \
  firmware/aura_edge_inference \
  --output-dir firmware/build_output
```

### UF2 Binary Conversion Template
Converting the compiled ELF/HEX binary into drag-and-drop UF2 format using `uf2conv.py`:
```bash
python tools/uf2conv.py \
  --base 0x26000 \
  --family 0xada52840 \
  --convert firmware/build_output/aura_edge_inference.ino.hex \
  --output aura_edge_inference.uf2
```
- `--base 0x26000`: Base memory address for application firmware above the Nordic S140 SoftDevice.
- `--family 0xada52840`: Microcontroller family tag for Nordic nRF52840 recognized by the UF2 bootloader.

### Flashing to Target Hardware
1. Connect the Seeed XIAO nRF52840 board via USB-C.
2. Double-tap the hardware reset button to enter bootloader mode. The board mounts as a mass-storage drive named `XIAO-SENSE` or `NRF52BOOT`.
3. Drag and drop `aura_edge_inference.uf2` into the mounted drive.
4. The board automatically flashes and reboots into execution.
