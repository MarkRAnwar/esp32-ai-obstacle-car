# 4WD ESP32 + ESP32-CAM Offline AI Obstacle-Avoiding Car

A 100% offline-capable 4WD autonomous robot car that drives forward, **stops within 25 cm of an obstacle**, triggers a **local PC AI dashboard (Ultralytics YOLO26n + Intel OpenVINO)** over a standalone ESP32-CAM Wi-Fi hotspot (`RobotCar_AI`) to identify custom 3D-printed objects (with live video, offline voice announcement, and snapshot/CSV logging), and then **reverses, pans its servo-mounted camera + ultrasonic turret left and right, pivots toward the clearer path, and resumes driving**.

![4WD ESP32 AI Car Exploded Assembly View](docs/ESP32_4WD_Car_Exploded_Assembly_View.png)

---

## System Architecture

1. **Main ESP32 DevKit V1 (`esp32_car_controller/`)**
   - Drives 4× TT DC gearmotors via an L298N dual H-bridge (`1 kHz` PWM skid-steer).
   - Reads an HC-SR04 ultrasonic sensor using **3-ping median filtering** (`5 V → 3.3 V` via `1 kΩ / 2 kΩ` voltage divider).
   - Smoothly pans an MG995 metal-gear servo in **`3°` steps** carrying both the camera and ultrasonic sensor (`150°` left / `90°` center / `30°` right).
   - Coordinates Stop-Identify-Avoid over UDP port `4210` with a **`2 s` autonomous failsafe** so the car avoids obstacles even if the PC is disconnected.

2. **AI-Thinker ESP32-CAM (`esp32_cam_hotspot/`)**
   - Hosts the standalone offline Wi-Fi SoftAP (`SSID: RobotCar_AI`, `IP: 192.168.4.1`, **Channel 11**).
   - Runs **two non-blocking HTTP servers** so live video never blocks still captures: `:81/stream` (MJPEG video) and `:80/capture` (fresh SVGA JPEG after obstacle stop).

3. **ESP32 ESP-NOW USB Ground Station (`esp32_ground_station/`)**
   - Dedicated USB-Serial (`115200` baud JSON lines) ↔ **ESP-NOW** bridge operating on **Channel 1**.
   - Zero-config MAC auto-pairing upgrades from broadcast to hardware-ACK unicast.
   - Isolates control, ultrasonic telemetry, and obstacle alerts (`Ch 1`) from the ESP32-CAM Wi-Fi video stream (`Ch 11`) so the live camera feed never stalls.

4. **100% Offline PC AI Studio (`pc_ai_dashboard/`)**
   - Trains custom **Ultralytics YOLO26n** object detectors and auto-exports them to **Intel OpenVINO** for fast CPU inference (`~10–20 ms`).
   - Features 1-click 30-frame capture with target reticle, 2-stage auto-labeling (COCO hints + GrabCut/LAB segmentation), a built-in bounding-box editor, offline voice announcements (`pyttsx3`), and annotated snapshot/CSV logging.

---

## Power & Battery Budget

Powered by a **3S 18650 Li-ion pack (`11.1 V` nominal, `12.6 V` full, `9.0 V` safe cutoff)** feeding two parallel branches with a common ground:
- **Motor branch:** Direct to L298N `12 V` input for the 4× TT gearmotors (`~1.05 A` typical / `~2.06 A` peak).
- **Logic & servo branch:** Isolated **LM2596S `5.0 V` buck converter** (`~82%` efficiency, `3 A` max) powering the ESP32 DevKit V1, ESP32-CAM, MG995 servo, and HC-SR04. Never tied to the L298N onboard `5 V` terminal.
- **Estimated mixed-driving runtime (80% usable capacity):** `~87 min` (2200 mAh) to `~99 min` (2500 mAh) at `~1.21 A` avg (`~2.82 A` peak).

See the full breakdown in [Power & Battery Capacity Analysis (PDF)](docs/ESP32_AI_Car_Power_and_Battery_Analysis.pdf).

---

## Hardware Wiring Table

| Component Pin | ESP32 DevKit V1 GPIO | Notes |
|---|---|---|
| L298N `ENA` | `GPIO 25` | Remove ENA jumper; Left PWM (`OUT1/OUT2`: FL + RL parallel) |
| L298N `IN1` | `GPIO 26` | Left motors direction 1 |
| L298N `IN2` | `GPIO 27` | Left motors direction 2 |
| L298N `IN3` | `GPIO 14` | Right motors direction 1 |
| L298N `IN4` | `GPIO 13` | Right motors direction 2 |
| L298N `ENB` | `GPIO 33` | Remove ENB jumper; Right PWM (`OUT3/OUT4`: FR + RR parallel) |
| Servo `Signal` | `GPIO 18` | MG995 panning turret (ESP32-CAM + HC-SR04) |
| HC-SR04 `TRIG` | `GPIO 5` | `3.3 V` trigger directly from ESP32 |
| HC-SR04 `ECHO` | `GPIO 19` | **Use a `1 kΩ / 2 kΩ` voltage divider** (`5 V → 3.3 V`) |

---

## Repository Structure

```text
├── esp32_car_controller/     # Main ESP32 DevKit V1 firmware (motors, sonar, servo, state machine)
├── esp32_cam_hotspot/        # AI-Thinker ESP32-CAM firmware (SoftAP + dual HTTP servers)
├── esp32_ground_station/     # ESP32 USB-Serial <-> ESP-NOW bridge (Ch 1 isolated telemetry)
├── pc_ai_dashboard/          # Offline Python AI studio (YOLO26n + OpenVINO + voice + CSV logs)
├── colab/                    # Optional Google Colab T4 training notebook & model import scripts
├── cad_solidworks/           # Custom SolidWorks parts/assembly + 3D-printable STL files
├── street_signs/             # Printable 2D/3D street sign targets (STOP, LEFT, RIGHT)
├── wokwi_project/            # Wokwi circuit schematic & custom chip definitions
├── simulation_demo/          # MuJoCo physics script & LTspice power/echo simulation files
├── 3d_circuit_viewer/        # Web-based 3D circuit viewer & physics/SPICE cinema frontend
├── docs/                     # Exploded assembly view & power/battery analysis PDF
├── run_dashboard.bat         # Windows launcher for the PC AI Dashboard
├── open_3d_circuit.bat       # Windows launcher for the 3D Circuit Studio
└── open_simulation_demo.bat  # Windows launcher for the MuJoCo + LTspice Cinema
```

*(Note: Large pre-trained/custom model weights `.pt`/`.bin`, video renders, and third-party downloaded CAD meshes are excluded via `.gitignore`. Run `pc_ai_dashboard/download_weights.py` once while online to cache `yolo26n.pt` locally.)*

---

## Flashing & Setup

### 1. Arduino IDE Flashing
- **ESP32-CAM (`esp32_cam_hotspot/esp32_cam_hotspot.ino`):**
  - Board: `AI Thinker ESP32-CAM` | Partition: `Huge APP (3MB No OTA/1MB SPIFFS)`.
- **Main ESP32 (`esp32_car_controller/esp32_car_controller.ino`):**
  - Board: `ESP32 Dev Module` (no external libraries required; supports ESP32 Core v2.x & v3.x).
- **Ground Station (`esp32_ground_station/esp32_ground_station.ino`):**
  - Board: Any standard `ESP32 Dev Module` / `S3` / `C3` connected to the PC via USB (`115200` baud).

### 2. PC AI Dashboard Setup (One-Time Online, Then Offline)
```bash
cd pc_ai_dashboard
pip install -r requirements.txt
python download_weights.py
```

Connect your PC to the **`RobotCar_AI`** Wi-Fi hotspot (password: `12345678`) — and optionally plug in the **ESP-NOW USB Ground Station** — then run:
```bash
python app.py
```
(Or launch `run_dashboard.bat` on Windows.)
