# Smart Pen — 3D Sensor-Fused Optical Pen with Live AI Handwriting Recognition

![MCU](https://img.shields.io/badge/MCU-ESP32--C3-blue)
![Firmware](https://img.shields.io/badge/Firmware-C%2B%2B%20%2F%20Arduino-00979D)
![Host](https://img.shields.io/badge/Host-Python%20%2F%20Pygame-3776AB)
![AI](https://img.shields.io/badge/AI-PyTorch%20TinyCNN-EE4C2C)
![Sensors](https://img.shields.io/badge/Sensors-PMW3901%20%2B%20BNO055-orange)

A custom-PCB digital smart pen built around an **ESP32-C3**, a **PMW3901** optical flow sensor, and a **BNO055** 9-DOF IMU. Unlike fixed-angle optical mice, the pen performs **real-time 3D perspective and tilt de-projection** at 50 Hz so you can write naturally at any hand posture, streaming telemetry to an interactive Pygame canvas with automatic grid typesetting and **live PyTorch handwriting-to-font recognition** across **English, Digits, and Hebrew**.

<!-- Optional: uncomment once assets/demo.gif and YouTube video are ready
## Demo

![Smart Pen Demo](assets/demo.gif)

[![Watch Full Demo on YouTube](assets/video_thumb.png)](https://youtu.be/YOUR_VIDEO_ID)
-->

---

## Key Features

* **Dynamic 3D Optical-IMU Fusion (50 Hz):** Uses live unit quaternions from the BNO055 to transform raw PMW3901 optical flow `(dx, dy)` into orthogonal 1:1 desk coordinates, compensating for hand tilt, skew, and varying sensor-to-surface distance in real time.
* **Custom Low-Level Sensor Drivers:** Lightweight C++ drivers implemented directly over **HID-over-I2C** (BNO055 quaternion reports) and **SPI** (PMW3901 motion burst & `SQUAL` surface-quality gating).
* **Live Handwriting-to-Font AI (`TinyPenCNN`):**
  * Compact **~49.5K-parameter** PyTorch 2D-CNN (~210 KB FP32 checkpoint, ~50 KB when quantized to `int8` for future TinyML deployment on ESP32-C3).
  * **Three Character Modes (`[L]`):** Instant switching between **English (`ENG`)**, **Digits (`NUM`)**, and **Hebrew (`HEB`)** with automatic `LTR` / `RTL` direction handling.
  * **Logit Masking for `ENG` / `NUM`:** Masks out disallowed classes prior to softmax on the shared EMNIST model so `0`/`O`, `1`/`I`, and `5`/`S` never collide across modes.
  * **Hebrew Shape-vs-Height Decoupling:** Scale-invariant 2D-CNN (trained via 2-phase Transfer Learning from EMNIST) paired with a physical stroke-height router to reliably separate visually identical vertical glyphs (`י` / `ו` / `ן`) while keeping all other 24 Hebrew letters completely size-invariant.
  * **Live AI Inspector & Stroke Toggle (`[R]`):** Displays the exact `28×28` rasterized CNN input and Top-3 confidence bars in real time, and toggles all committed characters between crisp rendered font and original raw strokes.
* **Smart Grid Typesetting Canvas (Pygame):**
  * **Typewriter Mode:** Decoupled writing pad — write anywhere comfortably on the desk while each completed character glides into the next aligned cell (with `TAB` spacing and `ENTER` line breaks).
  * **Spatial Mode:** Snaps characters into the exact `50×50 px` cell where they were written, with automatic collision nudging.
  * **Freehand Mode:** Raw drawing mode for sketches and diagrams on the same canvas.
* **Multi-Stroke Character Grouping:** Combines a configurable pen-up grace timer with a spatial bounding-box merge zone so multi-stroke letters (e.g. Hebrew **ה**, **ק**, **א**) stay grouped as a single character.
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
`software/ml/model.py` defines a compact 4-block 2D-CNN using only TFLite-Micro-friendly layers (`Conv2d`, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `Linear`):

```text
Input (1×28×28)
  → Conv 3×3 (16) + BN + ReLU + MaxPool 2×2   [14×14]
  → Conv 3×3 (32) + BN + ReLU + MaxPool 2×2   [7×7]
  → Conv 3×3 (48) + BN + ReLU + MaxPool 2×2   [3×3]
  → Conv 3×3 (64, valid) + BN + ReLU          [1×1 spatially-aware feature vector]
  → Dropout(0.2) + Linear(64 → num_classes)   [~49.5K params total]
```

Raw vector strokes are supersampled on a `112×112` canvas and two-stage downsampled (`112 → 56 → 28`) with peak-intensity normalization so live pen strokes match the anti-aliased stroke profile of EMNIST/MNIST.

### Language Modes & Hebrew Shape-Height Decoupling
* **`ENG` & `NUM` (`tiny_pen_cnn.pt`):** Trained on **EMNIST Balanced** (47 classes: `0–9`, `A–Z`, and distinct lowercase letters) with affine augmentations. At inference time, `ENG` and `NUM` apply **logit masking** before softmax so predictions are strictly constrained to letters or digits.
* **`HEB` (`tiny_pen_hebrew_cnn.pt`):** Trained on custom pen samples covering all **27 Hebrew letters** (22 standard + 5 final forms) using **2-phase Transfer Learning** from the EMNIST convolutional backbone (frozen head warmup followed by differential-LR full fine-tuning).
  * **Solving the `י` / `ו` / `ן` scale paradox:** Stretching every glyph to fill `28×28` makes all 24 multi-feature Hebrew letters completely **size-invariant**, while collapsing `י` (Yod), `ו` (Vav), and `ן` (Nun Sofit) into the same vertical stroke. To solve both simultaneously, the CNN merges `י`, `ו`, and `ן` into a single vertical-stroke shape class (`|`), and a lightweight **Height Router** disambiguates them using the glyph's raw physical height relative to the `50 px` grid cell:
    * `height < 22 px` (~1/3 cell) → **`י`**
    * `22 px ≤ height < 38 px` (~1/2–2/3 cell) → **`ו`**
    * `height ≥ 38 px` (~full cell) → **`ן`**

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
| **DRAW Button** | GPIO (`INPUT_PULLUP`) | `BTN` | `IO6` | Active LOW |

---

## Repository Structure

```text
smart-pen/
├── .gitignore
├── README.md
├── firmware/
│   └── src/
│       └── main.cpp                      # ESP32-C3 3D Sensor Fusion firmware
├── software/
│   ├── requirements.txt                  # Python & PyTorch dependencies
│   ├── smart_pen_canvas.py               # Pygame Smart Grid Canvas + Live AI inference
│   ├── ml/
│   │   ├── model.py                      # Shared TinyPenCNN (~49.5K params)
│   │   ├── train_cnn.py                  # EMNIST / MNIST training script (ENG & NUM)
│   │   ├── collect_hebrew.py             # Interactive 27-letter Hebrew data collector
│   │   └── train_hebrew.py               # Hebrew Transfer Learning + Height Router calibration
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

### 1. Flash the ESP32-C3 Firmware
1. Open `firmware/src/main.cpp` in your ESP32-C3 Arduino / PlatformIO environment.
2. Connect the board over USB and flash the firmware.
3. Verify serial output at **115200 baud** (`PosX:...,PosY:...,Btn:...`), then close the Serial Monitor to free the COM port.

### 2. Install Python Dependencies
```bash
pip install -r software/requirements.txt
```

### 3. Run the Smart Pen AI Canvas
Pre-trained weights in `software/models/` are loaded automatically on startup:

```bash
# Run with your ESP32 Smart Pen (replace COM11 with your port):
python software/smart_pen_canvas.py --port COM11 --baud 115200

# Or try live handwriting-to-font immediately with your mouse (no hardware required):
python software/smart_pen_canvas.py --sim
```

---

## Training & Custom Hebrew Data Collection

### Train English & Digits (`EMNIST` / `MNIST`)
Downloads the dataset automatically into `software/ml/data/` (git-ignored) and saves the best checkpoint to `software/models/tiny_pen_cnn.pt`:

```bash
# Full 47-class English + Digits model (EMNIST balanced):
python software/ml/train_cnn.py --dataset emnist --epochs 15

# Fast 10-class Digits-only model (MNIST):
python software/ml/train_cnn.py --dataset mnist --epochs 8
```

### Collect Personal Hebrew Handwriting Data
`collect_hebrew.py` saves both `28×28` grayscale PNGs and normalized vector stroke JSONs (ready for future 1D-CNN TinyML training) into `software/ml/hebrew_dataset/`:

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

## Serial Telemetry Protocol

The ESP32-C3 streams ASCII lines at **115200 baud** (~50 Hz):

```text
PosX:1.2450,PosY:-0.8312,Btn:1
```

* `PosX`, `PosY`: Cumulative desk-frame position in normalized units.
* `Btn`: `1` while the `DRAW` button (`IO6`) is pressed, `0` while hovering.

---

## Roadmap

* [x] Compact PyTorch 2D-CNN (`TinyPenCNN`) for live English, Digits, and Hebrew handwriting-to-font recognition.
* [ ] Export `int8`-quantized `TinyPenCNN` / 1D-CNN weights to TFLite Micro for on-chip ESP32-C3 TinyML inference.
* [ ] Wireless telemetry & BLE HID keyboard mode to type directly into any OS application.
* [ ] Onboard angled LED illumination for consistent `SQUAL` on low-texture surfaces.