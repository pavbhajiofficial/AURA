# Firmware Build & UF2 Packaging Documentation

## Target Architecture & Platform
- **Target Microcontroller:** Nordic Semiconductor nRF52840 (ARM Cortex-M4F with hardware FPU @ 64 MHz, 256 KB SRAM, 1 MB Flash)
- **Target Evaluation Board:** Seeed Studio XIAO nRF52840 / Adafruit Feather nRF52840 Express
- **Bootloader:** Adafruit / Seeed UF2 Bootloader (family ID `0xada52840`)
- **SoftDevice:** Nordic S140 ULP BLE SoftDevice (reserves flash `0x00000 - 0x25FFF`)

---

## 1. How `aura_edge_inference.uf2` Was Built

The binary `aura_edge_inference.uf2` is compiled directly from the production C++ edge inference sketch located in [`firmware/aura_edge_inference/aura_edge_inference.ino`](file:///c:/Users/kurap/OneDrive/Desktop/Semester%203/Embedded%20Systems%20Architecture/AURA/AURA/firmware/aura_edge_inference/aura_edge_inference.ino).

### Prerequisites & Board Core
1. **Arduino CLI or IDE:** Version 2.x
2. **Board Support Package (BSP):** `Seeeduino:nrf52` (version 1.1.1+) or `adafruit:nrf52` (version 1.3.0+)
3. **External Libraries:**
   - `Adafruit TinyUSB` (included with nRF52 core)
   - Standard C/C++ math and runtime libraries (`libm`)

### Compilation Command
```bash
arduino-cli compile \
  --fqbn Seeeduino:nrf52:xiaonRF52840 \
  --build-property "compiler.c.extra_flags=-O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard" \
  --build-property "compiler.cpp.extra_flags=-O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard" \
  firmware/aura_edge_inference \
  --output-dir firmware/build_output
```

### UF2 Binary Packaging
The compiled ELF/HEX binary is packaged into the drag-and-drop UF2 format using Microsoft's `uf2conv.py` utility:
```bash
python tools/uf2conv.py \
  --base 0x26000 \
  --family 0xada52840 \
  --convert firmware/build_output/aura_edge_inference.ino.hex \
  --output aura_edge_inference.uf2
```
- `--base 0x26000`: Base memory address for application firmware above the Nordic S140 SoftDevice.
- `--family 0xada52840`: Microcontroller family tag for Nordic nRF52840 recognized by the UF2 bootloader.

### Flashing to Hardware
1. Connect the Seeed XIAO nRF52840 board via USB-C.
2. Double-tap the hardware reset button to enter bootloader mode. The board mounts as a mass-storage drive named `XIAO-SENSE` or `NRF52BOOT`.
3. Drag and drop `aura_edge_inference.uf2` into the mounted drive.
4. The board automatically flashes and reboots.
