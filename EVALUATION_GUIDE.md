# End-Semester Evaluation Reference Guide
**Course:** `23RAI305` — Introduction to Drones  
**Project Title:** Adaptive-Compute Edge AI for Energy-Efficient Disaster Response and Survivor Localisation (*Two-Stage Adaptive-Compute Detection of Fire, Smoke and People on a UAV*)  
**Faculty:** Dr. Prashanth B.N  
**Team Members:**
1. Dhruthi — `BL.EN.U4RAE24059`
2. Lakshya Yarlagadda — `BL.EN.U4RAE24063`
3. Eshaan Sai — `BL.EN.U4RAE24064`
4. Sai Kiran — `BL.EN.U4RAE24069`

---

## 1. Problem Statement & Motivation

### The Real-World Problem
After natural disasters such as floods or earthquakes, rescue teams must search large, hazardous areas on foot to locate trapped survivors, active fires, and smoke plumes. Ground search is slow and dangerous, and disaster zones frequently suffer from **damaged or completely unavailable internet/cellular connectivity**.

### Why Existing Cloud-Based Drone AI Fails
- Cloud-offloaded UAV pipelines stream raw video to a remote server for inference.
- They fail precisely when needed most (zero/weak cellular link in disaster zones).
- Continuous high-bitrate video streaming introduces network latency, bandwidth bottlenecks, and high radio power consumption.

### Our Solution: Adaptive-Compute Edge AI on the UAV
- **Edge Inference (No Internet Required):** Detection runs locally on the drone's onboard companion computer.
- **Two-Stage Adaptive Gating (Battery Optimization):** Most aerial frames contain empty terrain, runway, or water. Running a deep neural network (`YOLOv8n`) continuously on every frame wastes onboard compute and shortens flight time.
  - **Stage 1** runs a lightweight, non-neural OpenCV anomaly filter on every sampled frame.
  - **Stage 2** (`YOLOv8n`) wakes up **only** when Stage 1 flags suspicious frames for consecutive frames.
- **GPS-Tagged Store-and-Forward Alerts:** Confirmed detections (`person`, `fire`, `smoke`) are tagged with live MAVLink GPS coordinates (`lat`, `lon`, `alt`), saved with a snapshot in local SQLite, prioritized (`person` before `fire`/`smoke`), and forwarded to the ground-station dashboard whenever a link is available.

---

## 2. System Architecture (Hardware Design vs. SITL Simulation)

A core engineering principle of this project is **strict fault isolation between flight safety and AI payload**:
- **Hardware Design Rule:** The companion computer (Raspberry Pi / Jetson Nano) is powered by its own dedicated `5 V, 3 A+` UBEC. Only `TX`, `RX`, and `GND` connect to Pixhawk `TELEM2`, so high AI CPU/GPU load or crashes can never interrupt Pixhawk power or flight failsafes.

### Hardware & Simulation Mapping

| Subsystem | Hardware Target | Software-in-the-Loop (SITL) Simulation |
|---|---|---|
| **Flight Controller** | Pixhawk (`fmuv3`, HW `2.4.8`) + IMU + Barometer + `NEO-M8N` GPS/Compass | ArduPilot SITL (`ArduCopter V4.8.0-dev` via `sim_vehicle.py`) |
| **Airframe & Physics** | Quad-X + 4× SimonK ESCs + FlySky `FS-iA6B` RC | Gazebo Sim (`iris_runway.sdf` with `iris_with_gimbal`) |
| **Camera Sensor** | Pi Camera Module 3 (CSI port) | Gazebo gimbal camera (`/world/iris_runway/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image`) or test video |
| **Onboard Edge Computer** | Raspberry Pi / Jetson Nano | WSL2 Ubuntu Python process (`edge_pipeline.py`) |
| **Telemetry Link** | `TELEM2` UART (`/dev/serial0` at `921600` baud, `SERIAL2_PROTOCOL = 2`, `BRD_SER2_RTSCTS = 0`) | `pymavlink` over UDP (`udpin:0.0.0.0:14551`) |
| **Ground Control Station** | Mission Planner + Flask Dashboard over Wi-Fi/4G | Mission Planner (`UDP 14550`) + `ground_station.py` (`http://127.0.0.1:5000`) |

---

## 3. End-to-End 7-Block Software Pipeline

All software modules are implemented in `C:\Users\Admin\.gemini\antigravity\scratch\disaster_edge_ai\`.

```mermaid
flowchart LR
    B1["Block 1: Camera<br/>Gazebo / Video / Cam<br/>(0.5-1.0 s interval)"] --> B2["Block 2: Stage 1 Gate<br/>OpenCV Anomaly Check<br/>(No Neural Net)"]
    B2 -- "Calm Frame (SKIP)" --> B1
    B2 -- "Consecutive Anomaly (WAKE)" --> B3["Block 3: Stage 2<br/>YOLOv8n Inference<br/>(Person / Fire / Smoke)"]
    B3 --> B4["Block 4: GPS Tag<br/>pymavlink<br/>GLOBAL_POSITION_INT"]
    B4 --> B5["Block 5: Store & Forward<br/>SQLite Queue + Snapshots<br/>(P1 Person > P2 Fire)"]
    B5 -- "Link Up (HTTP POST)" --> B6["Block 6: Ground Station<br/>Flask Dashboard<br/>Table + GPS Link + Image"]
    B1 -. "Run A vs Run B" .-> B7["Block 7: Benchmark<br/>Trigger Rate, Time &<br/>Energy Saved, Missed = 0"]
```

### Module-by-Module Implementation Details

1. **Block 1 — Camera Capture (`edge_pipeline.py`)**
   - Samples frames every `0.5`–`1.0` s (`--interval 0.5`).
   - Supports three sources via `--source`:
     - `gazebo`: Subscribes directly to Gazebo Harmonic's Protobuf image topic using `gz-transport13` and `gz-msgs10`, converting RGB buffers to OpenCV BGR.
     - `<video_path>`: Deterministic frame stepping for repeatable demos and Run A vs Run B benchmarking.
     - `0` (camera index): Live USB/Pi camera via `cv2.VideoCapture`.

2. **Block 2 — Stage 1 Cheap Anomaly Filter (`stage1_gate.py`, class `Stage1Gate`)**
   - Downscales each frame to `320×180` for minimal CPU usage and computes four lightweight cues:
     - **Fire/flame cue:** Saturated bright orange-red-yellow pixels in HSV (`fire_ratio_thresh = 0.004`).
     - **Smoke/haze cue:** Low-saturation (`S < 45`), mid-to-high brightness (`135 < V < 245`) regions (`smoke_ratio_thresh = 0.08`).
     - **Motion cue:** Frame-to-frame Gaussian-blurred grayscale `absdiff` thresholded at `22` (`motion_ratio_thresh = 0.012`).
     - **Foreground structure cue:** Canny edge density compared against an exponentially smoothed background baseline (`edge_spike_ratio = 1.6`).
   - **Temporal Hysteresis:** Stage 2 wakes only when a frame is flagged for `consecutive_required = 2` frames in a row (reducing false single-frame spikes), and stays active for `hold_frames = 2` frames to avoid dropping detections at region boundaries.

3. **Block 3 — Stage 2 Pretrained Inference (`edge_pipeline.py`, class `YoloStage2`)**
   - **No training from scratch:** Uses Ultralytics pretrained weights directly:
     - `yolov8n.pt` (COCO-pretrained, filtered to class `0` = `person`, confidence threshold `0.40`).
     - Optional open-source fire/smoke YOLOv8 weights via `--fire-weights` (confidence threshold `0.35`).
   - Why pretrained only: Training aerial fire/person detectors from scratch requires large labeled aerial datasets and GPU time, with high risk of overfitting and timeline slippage. Our contribution is the **adaptive-compute system and gating benchmark**, not training a new backbone.

4. **Block 4 — MAVLink GPS Tagging & Gimbal Control (`mavlink_gps.py`, class `MavlinkGpsReader`)**
   - Connects via `pymavlink` on `udpin:0.0.0.0:14551` (isolated from Mission Planner's `14550` port).
   - Requests `GLOBAL_POSITION_INT` at `5 Hz` (`200,000 µs` interval) and extracts:
     - `lat = msg.lat / 1e7`
     - `lon = msg.lon / 1e7`
     - `alt_m = msg.relative_alt / 1000.0`
   - Supports `--point-gimbal`, sending `MAV_CMD_DO_MOUNT_CONTROL` (`pitch = -90°`) so Gazebo's `iris_with_gimbal` points straight down (nadir) during the survey grid.
   - Includes `DemoGpsPath` fallback (defaulting to a rectangular grid over CMAC `-35.363262, 149.165237`) when running offline benchmarks without SITL.

5. **Block 5 — Priority Store-and-Forward (`alert_store.py`, class `AlertStore`)**
   - Every confirmed detection immediately writes an annotated `.jpg` snapshot (`data/snapshots/`) and inserts a row into SQLite (`data/alerts.db`) with `synced = 0`.
   - **Priority Order:** `person -> 1`, `fire -> 2`, `smoke -> 3`.
   - `flush_pending()` queries unsynced rows ordered by `ORDER BY priority ASC, id ASC` (ensuring **all survivor alerts transmit before fire/smoke alerts**).
   - If the ground station HTTP endpoint (`POST /api/alerts`) is unreachable, buffered rows remain safely in SQLite and flush automatically when connectivity returns.

6. **Block 6 — Ground Station Dashboard (`ground_station.py`)**
   - Flask web server (`http://127.0.0.1:5000`) backed by `ground_data/ground_alerts.db`.
   - Auto-refreshes every 3 seconds, displaying priority badges (`P1 PERSON`, `P2 FIRE`, `P3 SMOKE`), confidence score, clickable Google Maps GPS coordinates, UTC timestamp, and detection snapshot thumbnails.

---

## 4. Complete Simulation Workflow (Gazebo + ArduPilot SITL + Mission Planner)

### Environment Architecture in Simulation
- **WSL2 Ubuntu** runs:
  1. **Gazebo Sim Harmonic** (`iris_runway.sdf` with `iris_with_gimbal` model).
  2. **ArduPilot SITL** (`sim_vehicle.py` + MAVProxy console).
  3. **Edge AI Pipeline** (`edge_pipeline.py`).
- **Windows Host** runs:
  1. **Mission Planner** (`1.3.83`, connected over `UDP` port `14550`).
  2. **Flask Ground Station** (`ground_station.py`, port `5000`).

### Step-by-Step Flight & Demo Procedure

#### A. Avoiding Common Pitfalls (Lessons Learned During Integration)
1. **Laptop Power / CPU Throttling:** Always plug in the laptop charger. On low battery (~15%), Windows/WSL2 throttles CPU, causing Gazebo's real-time factor to drop (e.g., `14%`) and slowing Mission Planner's initial `Mavlink Connecting...` parameter fetch.
2. **Fixing Mission Planner `Bad Grid` Error:**
   - Always press **`F12`** (or right-click -> **Zoom to -> UAV**) before drawing a polygon so you are centered on the drone (`-35.363262, 149.165237`).
   - Keep map **Zoom between `17.0` and `19.0`**:
     - `Zoom 24.0` creates a ~1–2 m polygon smaller than a single camera footprint (`Area: 0.00` -> `Bad Grid`).
     - `Zoom 4.0` spans hundreds of kilometers across Australia (`Bad Grid`).
   - Ensure a valid **Camera** (e.g., `Canon SX260-SX28`) is selected (never blank), draw a simple convex 4-corner polygon, and use **`Auto WP -> Grid`** (at `20 m` altitude).
3. **Fixing `Force Arm` / Drone Not Moving in `AUTO`:**
   - Always click **`Write`** on the **PLAN** tab to upload waypoints to SITL.
   - In **DATA -> Actions**, arm in **`GUIDED`** mode -> right-click map -> **`Takeoff`** (`20 m`) -> then switch mode to **`AUTO`** (`Set Mode`). The drone climbs to `20 m` and flies all survey waypoints cleanly.
4. **Preventing UDP Port `14550` Conflict:**
   - Mission Planner already binds to `14550`. Add a second MAVProxy output for `pymavlink`:
     ```text
     output add 127.0.0.1:14551
     ```

#### B. Quick Demo Launch Checklist (For Tomorrow)
1. **Load Saved Mission:** Open Mission Planner -> **PLAN** -> **Load File** (`disaster_survey.waypoints`) -> **Write**.
2. **Follow Drone in Gazebo:** In Gazebo **Entity Tree**, **right-click** `iris_with_gimbal` -> **Follow**.
3. **Add Secondary MAVLink Output:** In the `sim_vehicle.py` MAVProxy terminal, run `output add 127.0.0.1:14551`.
4. **Start Ground Station (PowerShell):**
   ```powershell
   cd C:\Users\Admin\.gemini\antigravity\scratch\disaster_edge_ai
   python ground_station.py
   ```
5. **Start Edge Pipeline (New WSL2 Ubuntu Terminal):**
   ```bash
   cd /mnt/c/Users/Admin/.gemini/antigravity/scratch/disaster_edge_ai
   python3 edge_pipeline.py --source gazebo --mavlink udpin:0.0.0.0:14551 --point-gimbal --show
   ```
6. **Fly Mission:** In Mission Planner **DATA -> Actions**: `GUIDED` -> `Set Mode` -> `Arm/Disarm` -> Map right-click `Takeoff` (`20 m`) -> `AUTO` -> `Set Mode`.
7. **Backup Replay:** If needed, Mission Planner `.tlog` files in `Documents\Mission Planner\logs\` can replay the entire flight under **DATA -> Telemetry Logs -> Load Log -> Play**.

---

## 5. Compute-Saved Benchmark Methodology (Block 7)

To scientifically validate the adaptive-compute architecture rather than claiming unverified savings, `edge_pipeline.py --benchmark` compares two runs on the **exact same test video**:
- **Run A (Baseline):** Stage 2 (`YOLOv8n`) runs on **every** sampled frame.
- **Run B (Gated Pipeline):** Stage 1 runs on every sampled frame; Stage 2 runs **only** when `wake_stage2 == True`.

### Metrics Recorded (`data/benchmark_report.json`)

| Metric | Mathematical Definition | Project Goal |
|---|---|---|
| **Stage 2 Trigger Rate** | $\frac{\text{Frames sent to YOLO}}{\text{Total sampled frames}}$ | As low as possible on empty terrain |
| **Inference Time Saved (%)** | $\left(1 - \frac{T_B}{T_A}\right) \times 100\%$ | Quantify compute latency reduction |
| **Estimated Energy Saving (%)** | $\left(1 - \frac{P \cdot T_B}{P \cdot T_A}\right) \times 100\%$ (with configurable `--power-watts`) | Show battery-life benefit on edge hardware |
| **Missed Detections** | Count of `(frame, class)` detections present in Run A but absent in Run B | Target `0` missed detections |

Command to generate the report on your test footage:
```bash
python edge_pipeline.py --source path/to/disaster_video.mp4 --benchmark
```

---

## 6. Expected Outcomes & Future Scope

### Core Deliverables (Implemented)
- Pretrained `YOLOv8n` person detection + optional pretrained fire/smoke inference
- Lightweight non-neural Stage 1 gating (`Stage1Gate`)
- MAVLink GPS tagging (`GLOBAL_POSITION_INT`) + downward gimbal control + offline demo path
- SQLite store-and-forward alert buffer with survivor-first priority (`person > fire > smoke`)
- Live Flask ground-station dashboard + Run A vs. Run B benchmark script
- Full Gazebo Harmonic + ArduPilot SITL + Mission Planner autonomous survey grid flight

### Deliberately Scoped Future Work
- Flood/collapsed-building segmentation (e.g., FloodNet / xBD datasets)
- Long-range LoRa telemetry backup for beyond-Wi-Fi disaster zones
- Jetson TensorRT / INT8 quantization for higher frame rates
- Thermal camera sensor fusion & multi-drone coordinated search

---

## 7. Anticipated Faculty Viva Questions & Answers

**Q1. Why didn't you train a custom deep learning model from scratch?**  
> Training aerial person/fire detectors from scratch requires massive labeled aerial disaster datasets and GPU training time, and risks lower generalization than COCO-pretrained `YOLOv8n`. Our core engineering contribution is the **two-stage adaptive-compute gating system, MAVLink GPS tagging, store-and-forward resilience, and measured compute-saved benchmark**.

**Q2. How do you ensure the AI payload cannot crash the drone during flight?**  
> Flight control and AI compute are physically and electrically isolated. Pixhawk runs all stabilization, GPS/EKF state estimation, RC override, and failsafes independently. In hardware, the companion computer has its own `5 V 3 A+` UBEC and connects to Pixhawk `TELEM2` using only `TX/RX/GND` (read-only telemetry for GPS tagging).

**Q3. What happens if Stage 1 skips a frame that actually has a person?**  
> Stage 1 uses conservative thresholds across four complementary cues (color, haze, motion, and edge density) plus a `hold_frames` window so brief anomalies keep Stage 2 awake. Furthermore, Run A vs. Run B explicitly measures **Missed Detections** so any threshold tuning is verified quantitatively against an always-on baseline.

**Q4. Why did Mission Planner use port `14550` while your Python app used `14551`?**  
> UDP port `14550` can only be bound by one process at a time. Adding a second MAVProxy output (`output add 127.0.0.1:14551`) lets Mission Planner monitor/control the flight on `14550` simultaneously while `pymavlink` reads `GLOBAL_POSITION_INT` on `14551`.

**Q5. How do alerts work if there is no Wi-Fi or 4G in the disaster area?**  
> Every detection and annotated snapshot is written to local SQLite (`alerts.db` with `synced = 0`) the instant it occurs. Whenever the HTTP POST to the ground station succeeds, `flush_pending()` drains the local buffer in priority order (`person` first, then `fire`, then `smoke`).
