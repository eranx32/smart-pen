# Smart Pen — 3D Sensor-Fused Optical Digital Pen

![MCU](https://img.shields.io/badge/MCU-ESP32--C3-blue)
![Firmware](https://img.shields.io/badge/Firmware-C%2B%2B%20%2F%20Arduino-00979D)
![Host](https://img.shields.io/badge/Host-Python%20%2F%20Pygame-3776AB)
![Sensors](https://img.shields.io/badge/Sensors-PMW3901%20%2B%20BNO055-orange)

A custom-PCB digital smart pen built around an **ESP32-C3**, a **PMW3901** optical flow sensor, and a **BNO055** 9-DOF IMU. Unlike fixed-angle optical mice, the pen performs **real-time 3D perspective and tilt de-projection** at 50 Hz so you can write naturally at any hand posture, streaming telemetry to an interactive Pygame canvas with automatic grid typesetting and multi-stroke character grouping.

<!-- Tomorrow: uncomment once assets/demo.gif and YouTube video are ready
## Demo

![Smart Pen Demo](assets/demo.gif)

[![Watch Full Demo on YouTube](assets/video_thumb.png)](https://youtu.be/YOUR_VIDEO_ID)
-->

---

## Key Features

* **Dynamic 3D Optical-IMU Fusion (50 Hz):** Uses live unit quaternions from the BNO055 to transform raw PMW3901 optical flow `(dx, dy)` into orthogonal 1:1 desk coordinates, compensating for hand tilt, skew, and varying sensor-to-surface distance in real time.
* **Custom Low-Level Sensor Drivers:** Lightweight C++ drivers implemented directly over **HID-over-I2C** (BNO055 quaternion reports) and **SPI** (PMW3901 motion burst & `SQUAL` surface-quality gating).
* **Smart Grid Typesetting Canvas (Pygame):**
  * **Typewriter Mode:** Freehand writing pad decoupled from the target grid cell — write anywhere comfortably on the desk while each completed character smoothly glides into the next aligned cell.
  * **Spatial Mode:** Snaps characters into the exact `50×50 px` cell where they were written, with automatic collision nudging to the nearest free cell.
  * **Freehand Mode:** Raw drawing mode for sketches and diagrams on the same canvas.
* **Multi-Stroke Character Grouping:** Combines a configurable pen-up grace timer with a spatial bounding-box merge zone to keep multi-stroke glyphs (such as Hebrew **ה**, **ק**, **א**) grouped as a single character, with full **RTL / LTR** support.
* **Built-in Mouse Simulator:** Test the full canvas and grid engine without hardware using `--sim`.

---

## How the 3D Sensor Fusion Works

When an optical flow sensor is mounted on a tilted pen, raw `(dx, dy)` readings suffer from perspective foreshortening, non-orthogonal axis skew, and scale changes as the sensor height varies with hand tilt.

Because the PMW3901 and BNO055 are rigidly mounted on the same custom PCB, a multi-pose 3D calibration (36 controlled directional strokes across varied roll, pitch, and yaw postures) recovers:
1. The orthonormal camera basis $(\mathbf{c}_x, \mathbf{c}_y, \mathbf{c}_z)$ expressed in the IMU body frame.
2. The sensor-height model $h(q) = h_0 + \mathbf{r}_B \cdot \mathbf{u}_B$ and optical ray distance $d(q) = h(q) / \cos\alpha$.

On every 20 ms cycle, the ESP32-C3 rotates the camera basis into the world frame via the live quaternion $q$, builds the instantaneous $2 \times 2$ desk projection matrix $M(q)$, and inverts it analytically to output scale-consistent, pose-invariant `(PosX, PosY)` motion.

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
│       └── main.cpp            # ESP32-C3 3D Sensor Fusion firmware
├── software/
│   ├── requirements.txt        # Python dependencies (pyserial, pygame)
│   └── smart_pen_canvas.py     # Pygame Smart Grid Canvas application
└── hardware/
    ├── schematic.pdf           # Full zoomable schematic
    ├── schematic.png           # Schematic preview thumbnail
    ├── pcb_layout.pdf          # Full zoomable PCB layout
    └── pcb_layout.png          # PCB layout preview thumbnail
```

---

## Getting Started

### 1. Flash the ESP32-C3 Firmware
1. Open `firmware/src/main.cpp` in your ESP32-C3 Arduino / PlatformIO environment.
2. Connect the board over USB and flash the firmware.
3. Verify serial output at **115200 baud** (`PosX:...,PosY:...,Btn:...`), then close the Serial Monitor to free the COM port.

### 2. Run the Python Canvas
Install the required packages:

```bash
pip install -r software/requirements.txt
```

Run with your ESP32 connected (replace `COM11` with your port):

```bash
python software/smart_pen_canvas.py --port COM11 --baud 115200
```

Or run in mouse simulation mode (no hardware required):

```bash
python software/smart_pen_canvas.py --sim
```

---

## Canvas Keyboard Controls

| Key | Action |
| :--- | :--- |
| **`M`** | Cycle modes: `TYPEWRITER` → `SPATIAL` → `FREEHAND` |
| **`D`** | Toggle writing direction: `RTL` (Hebrew) / `LTR` (English & Numbers) |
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