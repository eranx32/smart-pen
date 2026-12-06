# Smart Pen — 3D Sensor-Fused Optical Pen with On-Chip Edge AI & BLE HID

![MCU](https://img.shields.io/badge/MCU-ESP32--C3-blue)
![Firmware](https://img.shields.io/badge/Firmware-C%2B%2B%20%2F%20FreeRTOS-00979D)
![Wireless](https://img.shields.io/badge/Wireless-BLE%20HID%20Keyboard-0082FC)
![Host](https://img.shields.io/badge/Host-Python%20%2F%20Pygame-3776AB)
![AI](https://img.shields.io/badge/AI-PyTorch%20%2B%20On--Chip%20INT8%20TinyML-EE4C2C)
![Sensors](https://img.shields.io/badge/Sensors-PMW3901%20%2B%20BNO055-orange)

A custom-PCB digital smart pen built around an **ESP32-C3**, a **PMW3901** optical flow sensor, and a **BNO055** 9-DOF IMU. Unlike fixed-angle optical mice, the pen performs **real-time 3D perspective and tilt de-projection** at 50 Hz so you can write naturally at any hand posture. Powered by a **preemptive FreeRTOS dual-task pipeline** and a **pure C++ INT8 quantized CNN** running directly on the microcontroller, it operates either **completely standalone as a wireless BLE HID Keyboard** (typing directly into smartphones and PCs with zero host software) or **wired over USB Serial** into an interactive Pygame canvas with automatic grid typesetting across **English, Digits, and Hebrew**.

## Demo & Hardware

| Finished Smart Pen | Live Handwriting Recognition |
| :---: | :---: |
| <img src="assets/smart_pen_hardware.jpg" width="380" alt="Smart Pen Hardware"/> | <img src="assets/demo.gif" width="420" alt="Smart Pen Live Demo"/> |

[![Watch Full Demo on YouTube](https://img.shields.io/badge/YouTube-Watch%20Full%20Demo%20(Hebrew%20%7C%20English%20%7C%20Numbers)-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/dMJ_mrxeLXE)

---

## Key Features

* **Dynamic 3D Optical-IMU Fusion (50 Hz):** Uses live unit quaternions from the BNO055 to transform raw PMW3901 optical flow `(dx, dy)` into orthogonal 1:1 desk coordinates, compensating for hand tilt, skew, and varying sensor-to-surface distance in real time.
* **Custom Low-Level Sensor Drivers:** Lightweight C++ drivers implemented directly over **HID-over-I2C** (BNO055 quaternion reports) and **SPI** (PMW3901 motion burst & `SQUAL` surface-quality gating).
* **Zero-Latency FreeRTOS Pipeline:** Preemptive Producer/Consumer architecture on the single-core ESP32-C3 — a strict 50 Hz high-priority `sensorTask` (`Priority 2`, `vTaskDelayUntil`) exclusively owns I2C, SPI, and stroke capture, offloading finished characters via FreeRTOS Queues to a background AI/BLE task (`Priority 1`, compiled with `-O2`) so continuous writing never stalls during inference.
* **Standalone Wireless BLE HID Keyboard (`esp32-c3-ble`):**
  * Pairs natively as a standard Bluetooth keyboard (`SmartPen`) with **Android, iOS, Windows, and macOS** — no companion app required.
  * Full HID scan-code mapping for **English**, **Digits**, and all **27 Hebrew letters** (Israeli SI-1452 layout, including final forms).
  * **Single-Button Stationary Gestures:** Uses optical-flow motion gating on the single `DRAW` button so gestures never collide with writing — **long-press (~1s while stationary)** sends `Space`, and **triple-click (while stationary)** cycles modes (`HEB` → `ENG` → `NUM`).
* **On-Chip & Host Handwriting-to-Font AI (`TinyPenCNN`):**
  * Compact **~49.5K-parameter** 2D-CNN (~210 KB FP32 PyTorch checkpoint, exported via `export_int8.py` to pure C++ **`int8` weight headers** running directly on the ESP32-C3 with **zero external ML libraries**).
  * **Three Character Modes:** Instant switching between **English (`ENG`)**, **Digits (`NUM`)**, and **Hebrew (`HEB`)** with automatic `LTR` / `RTL` direction handling in the host canvas.
  * **Logit Masking for `ENG` / `NUM`:** Masks out disallowed classes prior to softmax on the shared EMNIST model so `0`/`O`, `1`/`I`, and `5`/`S` never collide across modes.
  * **Hebrew Shape-vs-Height Decoupling:** Scale-invariant 2D-CNN (trained via 2-phase Transfer Learning from EMNIST) paired with a physical stroke-height router (running both on-chip and in Python) to reliably separate visually identical vertical glyphs (`י` / `ו` / `ן`) while keeping all other 24 Hebrew letters completely size-invariant.
  * **Live AI Inspector & Stroke Toggle (`[R]`):** Displays the exact `28×28` rasterized CNN input and Top-3 confidence bars in real time on the Pygame host canvas, and toggles all committed characters between crisp rendered font and original raw strokes.
* **Dual-Environment PlatformIO Firmware:** Clean separation in `firmware/platformio.ini` between `esp32-c3-wired` (`main.cpp`) and `esp32-c3-ble` (`main_ble.cpp`), sharing the exact same sensor fusion, rasterizer, and `int8` inference headers.
* **Smart Grid Typesetting Canvas (Pygame):**
  * **Typewriter Mode:** Decoupled writing pad — write anywhere comfortably on the desk while each completed character glides into the next aligned cell (with `TAB` spacing and `ENTER` line breaks).
  * **Spatial Mode:** Snaps characters into the exact `50×50 px` cell where they were written, with automatic collision nudging.
  * **Freehand Mode:** Raw drawing mode for sketches and diagrams on the same canvas.
* **Multi-Stroke Character Grouping:** Combines a configurable pen-up grace timer with a spatial bounding-box merge zone (implemented both on-chip in `tiny_pen_rasterizer.h` and in Python) so multi-stroke letters (e.g. Hebrew **ה**, **ק**, **א**) stay grouped as a single character.
* **Built-in Mouse Simulator:** Test the full canvas and pre-trained AI models without hardware using `--sim`.

---

## How the 3D Sensor Fusion Works

When an optical flow sensor is mounted on a tilted pen, raw `(dx, dy)` readings suffer from perspective foreshortening, non-orthogonal axis skew, and scale changes as the sensor height varies with hand tilt.

Because the PMW3901 and BNO055 are rigidly mounted on the same custom PCB, a multi-pose 3D calibration (36 controlled directional strokes across varied roll, pitch, and yaw postures) recovers:
1. The orthonormal camera basis $(\mathbf{c}_x, \mathbf{c}_y, \mathbf{c}_z)$ expressed in the IMU body frame.
2. The sensor-height model $h(q) = h_0 + \mathbf{r}_B \cdot \mathbf{u}_B$ and optical ray distance $d(q) = h(q) / \cos\alpha$.

On every 20 ms cycle, the ESP32-C3 rotates the camera basis into the world frame via the live quaternion $q$, builds the instantaneous $2 \times 2$ desk projection matrix $M(q)$, and inverts it analytically to output scale-consistent, pose-invariant `(PosX, PosY)` motion.

---

## AI Recognition Architecture (`TinyPenCNN`)

### Model Design (TinyML-Ready)
`software/ml/model.py` defines a compact 4-block 2D-CNN using only embedded-friendly layers (`Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `Linear`):

```text
Input (1×28×28)
  → Conv 3×3 (16) + BN + ReLU + MaxPool 2×2   [14×14]
  → Conv 3×3 (32) + BN + ReLU + MaxPool 2×2   [7×7]
  → Conv 3×3 (48) + BN + ReLU + MaxPool 2×2   [3×3]
  → Conv 3×3 (64, valid) + BN + ReLU          [1×1 spatially-aware feature vector]
  → Dropout(0.2) + Linear(64 → num_classes)   [~49.5K params total]
```

Raw vector strokes are supersampled on a `112×112` canvas and two-stage downsampled (`112 → 56 → 28`) with peak-intensity normalization so live pen strokes match the anti-aliased stroke profile of EMNIST/MNIST.

### On-Chip INT8 Deployment & FreeRTOS Pipeline (ESP32-C3)
To run real-time recognition directly on the microcontroller without heavy frameworks (no TFLite Micro overhead):
* **Quantization Exporter (`software/ml/export_int8.py`):** Fuses `Conv2d + BatchNorm2d` layers from both trained PyTorch checkpoints (`tiny_pen_cnn.pt` and `tiny_pen_hebrew_cnn.pt`) and exports symmetric `int8` weights and biases directly into C++ headers (`tiny_pen_weights_en.h` and `tiny_pen_weights_he.h`).
* **Pure C++ Engine & Rasterizer:** `tiny_pen_rasterizer.h` captures multi-stroke characters and rasterizes them to `28×28` on-chip, while `tiny_pen_engine.h` executes the full `int8` forward pass, mode logit masking, and Hebrew height routing natively on the ESP32-C3 (compiled with `-O2`).
* **Non-Blocking Dual-Task Scheduling:** `sensorTask` (`Priority 2`, 50 Hz) pushes completed `28×28` glyphs into `inferQueue` without blocking. Arduino's `loop()` (`Priority 1`) wakes on the queue to run `tiny_pen_predict()` in the ~17 ms idle windows between sensor ticks, then either dispatches a BLE HID keystroke (`main_ble.cpp`) or returns the prediction via `resultQueue` for clean Serial output (`main.cpp`).

### Language Modes & Hebrew Shape-Height Decoupling
* **`ENG` & `NUM` (`tiny_pen_cnn.pt`):** Trained on **EMNIST Balanced** (47 classes: `0–9`, `A–Z`, and distinct lowercase letters) with affine augmentations. At inference time, `ENG` and `NUM` apply **logit masking** before softmax so predictions are strictly constrained to letters or digits.
* **`HEB` (`tiny_pen_hebrew_cnn.pt`):** Trained on custom pen samples covering all **27 Hebrew letters** (22 standard + 5 final forms) using **2-phase Transfer Learning** from the EMNIST convolutional backbone (frozen head warmup followed by differential-LR full fine-tuning).
  * **Solving the `י` / `ו` / `ן` scale paradox:** Stretching every glyph to fill `28×28` makes all 24 multi-feature Hebrew letters completely **size-invariant**, while collapsing `י` (Yod), `ו` (Vav), and `ן` (Nun Sofit) into the same vertical stroke. To solve both simultaneously, the CNN merges `י`, `ו`, and `ן` into a single vertical-stroke shape class (`|`), and a lightweight **Height Router** disambiguates them using the glyph's raw physical height relative to the `50 px` grid cell:
    * `height < 22 px` (~1/3 cell) → **`י`**
    * `22 px ≤ height < 38 px` (~1/2–2/3 cell) → **`ו`**
    * `height ≥ 38 px` (~full cell) → **`ן`**

---

## Firmware Modes Comparison

Both firmware builds live side-by-side in `firmware/platformio.ini` so you can flash either mode in one click without modifying source code:

| Feature | Wired Mode (`esp32-c3-wired`) | Wireless Mode (`esp32-c3-ble`) |
| :--- | :--- | :--- |
| **Source File** | `firmware/src/main.cpp` | `firmware/src/main_ble.cpp` + `tiny_pen_ble.h` |
| **Connection & Target** | USB Serial (115200 baud) to PC | Bluetooth LE (`SmartPen` HID Keyboard) to Phone / PC |
| **Output** | 50 Hz `PosX, PosY, Btn` stream + on-chip `CHAR:...` predictions | Native keyboard keystrokes into any app (WhatsApp, Notes, Docs, etc.) + optional USB Serial debug logs |
| **Host App Required** | Optional (`smart_pen_canvas.py` for live drawing & visualization) | **None** — works natively as a standard BLE keyboard |
| **Language Switch** | `L` in Python canvas, or `E` / `N` / `H` over Serial | **Triple-click `DRAW` while stationary** (`HEB` → `ENG` → `NUM`), or `E` / `N` / `H` over Serial |
| **Space Key** | `TAB` in Python canvas | **Long-press `DRAW` (~1.0s) while stationary** |

---

## Hardware Design & Pinout

Click either preview below to open the full zoomable PDF schematic or PCB layout:

| Schematic *(Click for full PDF)* | PCB Layout *(Click for full PDF)* |
| :---: | :---: |
| [![Schematic Preview](hardware/schematic.png)](hardware/schematic.pdf) | [![PCB Layout Preview](hardware/pcb_layout.png)](hardware/pcb_layout.pdf) |

* **Full Zoomable Schematic:** [`hardware/schematic.pdf`](hardware/schematic.pdf)
* **Full Zoomable PCB Layout:** [`hardware/pcb_layout.pdf`](hardware/pcb_layout.pdf)

### ESP32-C3 Pinout

| Peripheral | Protocol / Type | Signal | ESP32-C3 Pin | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **BNO055 IMU** | HID-over-I2C (`0x40`) | `SDA` | `IO4` | 100 kHz I2C |
| **BNO055 IMU** | HID-over-I2C (`0x40`) | `SCL` | `IO5` | Quaternion report (ID 5) |
| **PMW3901 Flow** | SPI (2 MHz, Mode 3) | `MOSI` | `IO0` | |
| **PMW3901 Flow** | SPI (2 MHz, Mode 3) | `MISO` | `IO1` | |
| **PMW3901 Flow** | SPI (2 MHz, Mode 3) | `SCLK` | `IO10` | |
| **PMW3901 Flow** | SPI | `NCS` | `IO7` | Chip Select |
| **PMW3901 Flow** | GPIO | `NRESET` | `IO2` | Hardware Reset |
| **DRAW Button** | GPIO (`INPUT_PULLUP`) | `BTN` | `IO6` | Active LOW (Draw + BLE gestures) |

---

## Repository Structure

```text
smart-pen/
├── .gitignore
├── README.md
├── firmware/
│   ├── platformio.ini                    # Dual-env build config (esp32-c3-wired & esp32-c3-ble)
│   ├── include/
│   │   ├── tiny_pen_engine.h             # Pure C++ INT8 CNN inference engine (zero ML deps)
│   │   ├── tiny_pen_rasterizer.h         # On-chip multi-stroke capture & 28×28 rasterizer
│   │   ├── tiny_pen_ble.h                # BLE HID Keyboard report map & SI-1452 Hebrew/ASCII mapper
│   │   ├── tiny_pen_weights_en.h         # Exported INT8 weights (English & Digits)
│   │   └── tiny_pen_weights_he.h         # Exported INT8 weights (Hebrew)
│   └── src/
│       ├── main.cpp                      # Wired mode: 50 Hz Serial telemetry + FreeRTOS INT8 AI
│       └── main_ble.cpp                  # Wireless mode: Standalone BLE HID Keyboard + gestures
├── software/
│   ├── requirements.txt                  # Python & PyTorch dependencies
│   ├── smart_pen_canvas.py               # Pygame Smart Grid Canvas + Live AI inference
│   ├── ml/
│   │   ├── model.py                      # Shared TinyPenCNN (~49.5K params)
│   │   ├── train_cnn.py                  # EMNIST / MNIST training script (ENG & NUM)
│   │   ├── collect_hebrew.py             # Interactive 27-letter Hebrew data collector
│   │   ├── train_hebrew.py               # Hebrew Transfer Learning + Height Router calibration
│   │   └── export_int8.py                # PyTorch-to-INT8 C++ header quantization exporter
│   └── models/
│       ├── tiny_pen_cnn.pt               # Pre-trained EMNIST weights (~210 KB)
│       └── tiny_pen_hebrew_cnn.pt        # Pre-trained Hebrew weights (~205 KB)
└── hardware/
    ├── schematic.pdf                     # Full zoomable schematic
    ├── schematic.png                     # Schematic preview thumbnail
    ├── pcb_layout.pdf                    # Full zoomable PCB layout
    └── pcb_layout.png                    # PCB layout preview thumbnail
```

---

## Getting Started

### 1. Flash the ESP32-C3 Firmware (PlatformIO)
Open the `firmware/` folder in **VS Code + PlatformIO** and upload your desired environment (both compile with `-O2` for fast `int8` inference; `esp32-c3-ble` uses `huge_app.csv` for the BLE stack):

```bash
# Option A — Standalone Wireless BLE HID Keyboard:
pio run -e esp32-c3-ble -t upload

# Option B — Wired USB Serial Telemetry + On-Chip AI (for smart_pen_canvas.py):
pio run -e esp32-c3-wired -t upload
```

### 2. Using Wireless Mode (`esp32-c3-ble`)
1. Power the ESP32-C3 (battery, USB power bank, or PC).
2. Open Bluetooth Settings on your phone (Android/iOS) or PC and pair with **`SmartPen`**.
3. Open any app (WhatsApp, Notes, Word, etc.) and write on the desk while holding `DRAW`.
4. **Single-Button Wireless Controls** *(triggered only when the pen is stationary, `< 4 px` travel)*:
   * **Long-press `DRAW` (~1.0 s):** Sends `Space`.
   * **Triple-click `DRAW` (within 1.1 s):** Cycles charset mode (`HEB` → `ENG` → `NUM`). Default mode on boot is `HEB`.
   * *Tip:* Because BLE HID sends physical keyboard scan codes (SI-1452 layout for Hebrew), keep your phone/PC keyboard language matched to the pen's active mode (`HEB` or `ENG`). Digits (`NUM`) work regardless of OS language.

### 3. Using Wired Mode (`esp32-c3-wired`) + Python Canvas
1. Flash `esp32-c3-wired`, optionally verify output at **115200 baud**, then close the Serial Monitor to free the COM port.
2. Install Python dependencies:
```bash
pip install -r software/requirements.txt
```
3. Run the Smart Pen AI Canvas (pre-trained weights in `software/models/` are loaded automatically on startup):
```bash
# Run with your ESP32 Smart Pen (replace COM11 with your port):
python software/smart_pen_canvas.py --port COM11 --baud 115200

# Or try live handwriting-to-font immediately with your mouse (no hardware required):
python software/smart_pen_canvas.py --sim
```

---

## Training, Custom Hebrew Collection & INT8 Export

### Train English & Digits (`EMNIST` / `MNIST`)
Downloads the dataset automatically into `software/ml/data/` (git-ignored) and saves the best checkpoint to `software/models/tiny_pen_cnn.pt`:

```bash
# Full 47-class English + Digits model (EMNIST balanced):
python software/ml/train_cnn.py --dataset emnist --epochs 15

# Fast 10-class Digits-only model (MNIST):
python software/ml/train_cnn.py --dataset mnist --epochs 8
```

### Collect Personal Hebrew Handwriting Data
`collect_hebrew.py` saves both `28×28` grayscale PNGs and normalized vector stroke JSONs into `software/ml/hebrew_dataset/`:

```bash
# Collect 15 samples for all 27 Hebrew letters with the Smart Pen (add --sim for mouse):
python software/ml/collect_hebrew.py --port COM11 --target 15

# Add +5 extra samples ONLY for specific confused letters (never overwrites existing files):
python software/ml/collect_hebrew.py --port COM11 --letters he,het,dalet,tsadi --add 5

# Reset and re-collect ONLY specific letters:
python software/ml/collect_hebrew.py --port COM11 --letters yod,vav,nun_sofit --reset --target 15
```

### Train the Hebrew Model (Transfer Learning)
Re-rasterizes vector JSONs at full scale-invariant sharpness, transfers backbone weights from `tiny_pen_cnn.pt`, configures the `י`/`ו`/`ן` height router (`22 px` / `38 px` defaults for a `50 px` cell), and prints a validation confusion report:

```bash
# Standard training (uses 22px / 38px cell thresholds by default):
python software/ml/train_hebrew.py

# Optional: override height thresholds manually, or auto-calibrate from collected medians:
python software/ml/train_hebrew.py --t-yod-vav 20 --t-vav-nun 36
python software/ml/train_hebrew.py --auto-thresholds
```

### Export Quantized `int8` Weights to ESP32-C3 Firmware
After training or updating either `.pt` checkpoint, regenerate `firmware/include/tiny_pen_weights_en.h` and `firmware/include/tiny_pen_weights_he.h`:

```bash
python software/ml/export_int8.py
```

---

## Canvas Keyboard Controls

| Key | Action |
| :--- | :--- |
| **`L`** | Cycle character recognition set: `ENG` → `NUM` → `HEB` (auto-adjusts `LTR`/`RTL`) |
| **`R`** | Toggle committed characters between **AI Font (`FONT`)** and **Raw Strokes (`STROKE`)** |
| **`M`** | Cycle writing modes: `TYPEWRITER` → `SPATIAL` → `FREEHAND` |
| **`D`** | Manually toggle writing direction (`LTR` / `RTL`) |
| **`TAB`** | Insert space (Typewriter mode) |
| **`ENTER`** | Move target cell to the start of the next line (Typewriter mode) |
| **`BACKSPACE`** | Cancel active strokes or undo the last committed character |
| **`+` / `-`** | Adjust multi-stroke grouping delay (`0.20s` – `1.50s`) |
| **`C`** | Recenter the live pen cursor without moving the grid target cell |
| **`SPACE`** | Clear the entire board |

---

## Serial Telemetry & Debug Protocol

Both firmware builds communicate over USB Serial at **115200 baud** and accept live mode-switch commands (`E` = `ENG`, `N` = `NUM`, `H` = `HEB`):

```text
# Wired mode (esp32-c3-wired) — 50 Hz telemetry + asynchronous on-chip AI output:
PosX:1.2450,PosY:-0.8312,Btn:1
CHAR:א,CONF:98.4,MS:54,H:42
MODE:HEB

# Wireless mode (esp32-c3-ble) — optional USB debug logging:
BLE: Connected!
CHAR:א,CONF:98.4,MS:54,H:42,BLE:1
BLE_KEY:SPACE
```

* `PosX`, `PosY`: Cumulative desk-frame position in normalized units (`smart_pen_canvas.py` parses these lines and safely ignores `CHAR:` / `MODE:` lines).
* `Btn`: `1` while the `DRAW` button (`IO6`) is pressed, `0` while hovering.
* `CHAR`, `CONF`, `MS`, `H`: On-chip `int8` prediction label, confidence (%), wall-clock inference time (ms), and raw stroke height (px).

---

## Roadmap

* [x] Compact PyTorch 2D-CNN (`TinyPenCNN`) for live English, Digits, and Hebrew handwriting-to-font recognition.
* [x] Pure C++ `int8`-quantized `TinyPenCNN` engine and on-chip `28×28` rasterizer running on ESP32-C3 with a zero-latency FreeRTOS Producer/Consumer pipeline.
* [x] Standalone wireless **BLE HID Keyboard** mode (`esp32-c3-ble`) with Hebrew/English/Digits mapping and single-button gestures.
* [ ] Hardware miniaturization toward a standard ~10.5 mm pen body (bare QFN BLE MCU + chip antenna, prism-less short-range optical tracking, rear axial D1 ink-refill pressure sensing).
* [ ] Onboard angled IR/LED illumination for consistent `SQUAL` on low-texture surfaces and in the dark.