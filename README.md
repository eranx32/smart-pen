# SmartPen — Standalone Optical-Inertial Edge AI Pen (ESP32-C3)

A wireless, standalone smart pen built from scratch on a custom 2-layer PCB. It tracks natural handwriting on any flat surface using 3D optical-inertial sensor fusion, runs a pure C++ **INT8 quantized CNN** directly on an **ESP32-C3** microcontroller (zero external ML libraries), and types live into smartphones and PCs over **BLE HID Keyboard** — or streams raw coordinates over USB Serial to a Python canvas.

> **Demo Video:** [Watch Hebrew / English / Numbers Demo on YouTube](YOUR_YOUTUBE_DEMO_LINK_HERE)

---

## Key Features

* **Custom Hardware & Low-Level Drivers:** Custom 2-layer PCB (EasyEDA) combining an ESP32-C3, BNO055 9-DOF IMU (custom HID-over-I2C quaternion driver), and PMW3901 optical flow sensor with right-angle prism optics (custom SPI register driver).
* **3D Quaternion Tilt De-Projection:** Rigid camera-to-IMU calibration projects angled optical flow vectors onto the desk plane in real time, compensating for natural pen tilt and rotation.
* **Zero-Latency FreeRTOS Pipeline:** Preemptive dual-task Producer/Consumer architecture on a single-core MCU — a strict 50Hz high-priority `sensorTask` decoupled from background AI inference via FreeRTOS Queues and `-O2` optimization.
* **Pure C++ On-Chip TinyML (INT8):** Custom INT8 CNN inference engine (`tiny_pen_engine.h`) and on-chip `28×28` stroke rasterizer (`tiny_pen_rasterizer.h`) supporting **Hebrew** (all 27 letters including final forms + height router), **English**, and **Digits**.
* **Dual Firmware Modes (PlatformIO):** Switch in one click between standalone wireless **BLE HID Keyboard** (`esp32-c3-ble`) and wired **USB Serial + Python Canvas** (`esp32-c3-wired`).

---

## System Architecture

```text
[BNO055 IMU (I2C)] + [PMW3901 Optical Flow (SPI)] + [DRAW Button]
                             │
                             ▼
      ┌─────────────────────────────────────────────┐
      │   sensorTask (FreeRTOS Priority 2, 50Hz)    │
      │  • 3D Quaternion Tilt De-Projection         │
      │  • On-Chip Stroke Capture & 28x28 Raster    │
      │  • Single-Button Stationary Gesture Engine  │
      └──────────────────────┬──────────────────────┘
                             │ FreeRTOS Queue (InferJob)
                             ▼
      ┌─────────────────────────────────────────────┐
      │   AI / Comms Task (FreeRTOS Priority 1)     │
      │  • Pure C++ INT8 TinyPenCNN Inference       │
      │  • BLE HID Keycode Dispatch (main_ble.cpp)  │
      │    OR Serial Telemetry + CHAR (main.cpp)    │
      └─────────────────────────────────────────────┘
```

---

## Firmware Modes Comparison

Both firmware targets live cleanly side-by-side in `firmware/platformio.ini` and share the same `int8` inference engine, rasterizer, and model weights:

| Feature | Wired Mode (`esp32-c3-wired`) | Wireless Mode (`esp32-c3-ble`) |
| :--- | :--- | :--- |
| **Source File** | `firmware/src/main.cpp` | `firmware/src/main_ble.cpp` + `tiny_pen_ble.h` |
| **Connection** | USB Serial (115200 baud) to PC | Bluetooth Low Energy (BLE HID Keyboard) to Phone / PC |
| **Output** | 50Hz `PosX, PosY, Btn` stream + on-chip `CHAR:...` predictions | Native keyboard keystrokes directly into any app (WhatsApp, Notes, Word, etc.) |
| **Host App Required** | Optional (`smart_pen_canvas.py` for live drawing & visualization) | **None** — pairs as a standard Bluetooth keyboard named `SmartPen` |
| **Language Switch** | `L` in Python canvas, or `H` / `E` / `N` over Serial | **Triple-click** `DRAW` while stationary (`HEB` → `ENG` → `NUM`) |
| **Space Key** | `TAB` in Python canvas | **Long-press (~1s)** `DRAW` while stationary |

---

## Repository Structure

```text
.
├── firmware/
│   ├── platformio.ini                   # Dual-env build config (esp32-c3-wired & esp32-c3-ble)
│   ├── src/
│   │   ├── main.cpp                     # Wired mode: 50Hz Serial telemetry + on-chip INT8 inference
│   │   └── main_ble.cpp                 # Wireless mode: standalone BLE HID Keyboard + gestures
│   └── include/
│       ├── tiny_pen_engine.h            # Pure C++ INT8 CNN inference engine (no external ML libs)
│       ├── tiny_pen_rasterizer.h        # On-chip multi-stroke capture & 28x28 rasterizer
│       ├── tiny_pen_ble.h               # BLE HID report map & SI-1452 Hebrew/ASCII scan-code mapper
│       ├── tiny_pen_weights_en.h        # Quantized INT8 weights (English & Digits)
│       └── tiny_pen_weights_he.h        # Quantized INT8 weights (Hebrew)
├── software/
│   ├── smart_pen_canvas.py              # Host Pygame visualization & PyTorch evaluation canvas
│   └── ml/
│       └── export_int8.py               # PyTorch quantization & C++ header exporter
└── README.md
```

---

## Hardware Pinout (ESP32-C3)

| Peripheral | Signal | ESP32-C3 GPIO | Bus / Notes |
| :--- | :--- | :---: | :--- |
| **BNO055 IMU** | SDA / SCL | `GPIO 4` / `GPIO 5` | Custom HID-over-I2C (`0x40`, 100kHz) |
| **PMW3901 Flow** | MOSI / MISO / SCLK | `GPIO 0` / `GPIO 1` / `GPIO 10` | SPI Mode 3 (2MHz) |
| **PMW3901 Flow** | NCS / NRESET | `GPIO 7` / `GPIO 2` | Active-LOW chip select & reset |
| **DRAW Button** | Input | `GPIO 6` | `INPUT_PULLUP` (Active LOW) |

---

## Getting Started

### 1. Build & Flash Firmware (PlatformIO)

Open the `firmware/` folder in **VS Code + PlatformIO** (or use PlatformIO CLI):

```bash
# Flash Option A: Wireless BLE HID Keyboard (uses huge_app.csv partition)
pio run -e esp32-c3-ble -t upload

# Flash Option B: Wired USB Serial + Python Canvas mode
pio run -e esp32-c3-wired -t upload
```

### 2. Using Wireless Mode (`esp32-c3-ble`)

1. Power the ESP32-C3 (USB power bank, battery, or PC).
2. On your smartphone (Android/iOS) or PC, open **Bluetooth Settings** and pair with **`SmartPen`**.
3. Open any text app (WhatsApp, Notes, Docs) and write on the desk while holding `DRAW`.
4. **Controls (when pen is stationary):**
   * **Long-press `DRAW` (~1.0s):** Sends `Space`.
   * **Triple-click `DRAW`:** Cycles charset mode (`HEB` → `ENG` → `NUM`).
   * *Note:* Because BLE HID transmits physical scan codes (Israeli SI-1452 layout for Hebrew), keep your phone/PC keyboard language matched to the pen's active mode (`HEB` or `ENG`). Digits (`NUM`) work in any layout.

### 3. Using Wired Mode (`esp32-c3-wired`) + Python Canvas

1. Flash `esp32-c3-wired` and close the PlatformIO Serial Monitor so the COM port is free.
2. Run the host canvas:
   ```bash
   python software/smart_pen_canvas.py
   ```
3. **Canvas Shortcuts:** `M` (mode: Typewriter / Spatial / Freehand), `L` (language), `D` (direction), `R` (raw strokes vs. font), `[` / `]` (sensitivity), `TAB` (space), `ENTER` (newline), `BACKSPACE` (delete), `C` (center), `SPACE` (clear).

### 4. Re-Exporting Quantized Weights (Optional)

To regenerate `tiny_pen_weights_en.h` and `tiny_pen_weights_he.h` from trained PyTorch checkpoints:

```bash
python software/ml/export_int8.py
```

---

## Next Roadmap Steps

* Hardware miniaturization toward a standard ~10.5mm pen body (`ESP32-H2FH4` / bare QFN + chip antenna, prism-less short-range optical tracking, rear axial D1 refill pressure sensing).
* IMU tilt-flip gesture for wireless `Backspace`.
* BLE HID Combo mode (Keyboard + Mouse for freehand sketching without a host app).