# Adaptive-Compute Edge AI for Energy-Efficient Disaster Response & Survivor Localisation

**Course:** `23RAI305` — Introduction to Drones  
**Faculty:** Dr. Prashanth B.N  
**Team:** Dhruthi (`BL.EN.U4RAE24059`), Lakshya Yarlagadda (`BL.EN.U4RAE24063`), Eshaan Sai (`BL.EN.U4RAE24064`), Sai Kiran (`BL.EN.U4RAE24069`)

---

## Project Overview

In disaster zones (floods, earthquakes, fires), internet/cellular coverage is often unavailable and UAV battery life is strictly limited. This project runs **two-stage adaptive-compute AI directly on the edge**:

1. **Block 1 — Camera Capture (`edge_pipeline.py`)**: Samples frames every `0.5–1.0 s` from Gazebo Harmonic (`iris_with_gimbal`), a video file, or a USB/Pi camera.
2. **Block 2 — Stage 1 Cheap Gate (`stage1_gate.py`)**: Always-on non-neural OpenCV anomaly filter (HSV fire color, smoke/haze ratio, frame-diff motion, foreground edge spike + consecutive-frame hysteresis). Skips empty terrain frames to save compute.
3. **Block 3 — Stage 2 Pretrained Inference (`edge_pipeline.py`)**: Wakes `YOLOv8n` (`yolov8n.pt` for `person`, plus optional pretrained fire/smoke weights) **only** on Stage 1-flagged frames.
4. **Block 4 — MAVLink GPS Tagging (`mavlink_gps.py`)**: Reads `GLOBAL_POSITION_INT` via `pymavlink` (with `DemoGpsPath` fallback for offline tests) and commands `iris_with_gimbal` downward (`-90°` pitch).
5. **Block 5 — Priority Store-and-Forward (`alert_store.py`)**: Saves detections + snapshots locally in SQLite (`data/alerts.db`) and flushes in priority order (`person` P1 before `fire` P2 and `smoke` P3) when the ground link is reachable.
6. **Block 6 — Ground Station Dashboard (`ground_station.py`)**: Flask server (`http://127.0.0.1:5000`) showing live priority-sorted alerts, clickable GPS links, and snapshots.
7. **Block 7 — Compute-Saved Benchmark (`edge_pipeline.py --benchmark`)**: Runs **Run A (always-on YOLO)** vs **Run B (Stage 1 gated)** on the same video and writes `data/benchmark_report.json`.

---

## Repository Files

| File | Purpose |
|---|---|
| `edge_pipeline.py` | Main 7-block pipeline + Run A vs Run B `--benchmark` runner |
| `stage1_gate.py` | Lightweight non-neural OpenCV anomaly filter (`Stage1Gate`) |
| `mavlink_gps.py` | `pymavlink` `GLOBAL_POSITION_INT` reader, gimbal nadir command, offline GPS fallback |
| `alert_store.py` | SQLite store-and-forward queue with survivor-first priority (`person > fire > smoke`) |
| `ground_station.py` | Flask ground-station server & live HTML dashboard |
| `disaster_survey.waypoints` | Saved Mission Planner autonomous survey grid around ArduPilot CMAC runway |
| `requirements.txt` | Python dependencies (`opencv-python`, `numpy`, `ultralytics`, `pymavlink`, `flask`, `requests`) |
| `EVALUATION_GUIDE.md` | Full evaluation report, architecture notes, and viva Q&A |
| `.gitignore` | Excludes weights (`*.pt`), local DBs/snapshots (`data/`, `ground_data/`), videos, and logs |

---

## Setup on a New Laptop

### 1. Install Python Dependencies
Requires Python 3.10+.
```bash
pip install -r requirements.txt
```
*(If running directly against Gazebo Harmonic camera topics inside WSL2 Ubuntu, also install `gz-transport13` and `gz-msgs10` in your WSL2 Python environment.)*

### 2. Option A — Quick Offline Demo (Webcam or Test Video, No Gazebo Needed)
**Terminal 1 — Ground Station:**
```bash
python ground_station.py
```
Open `http://127.0.0.1:5000` in your browser.

**Terminal 2 — Edge AI Pipeline (Webcam `0` or Video File):**
```bash
# Using webcam with simulated GPS flight path:
python edge_pipeline.py --source 0 --mavlink "" --show

# Or using a recorded disaster test video:
python edge_pipeline.py --source path/to/disaster_video.mp4 --mavlink "" --show
```

### 3. Option B — Full Simulation (Gazebo Harmonic + ArduPilot SITL + Mission Planner)
1. **Launch Gazebo (`iris_runway.sdf`) and ArduPilot SITL (`sim_vehicle.py`)** in WSL2.
   - In the `sim_vehicle.py` MAVProxy console, add a second UDP output for `pymavlink` (Mission Planner uses `14550`):
     ```text
     output add 127.0.0.1:14551
     ```
2. **Load & Upload Mission in Mission Planner:**
   - Connect via `UDP` port `14550`.
   - Go to **PLAN** -> **Load File** -> select `disaster_survey.waypoints` -> click **Write**.
   - *(If drawing a new polygon: press `F12` (`Zoom to > UAV`), set Zoom to `17–19`, draw a simple convex 4-corner polygon, right-click -> `Auto WP > Grid`, pick a valid Camera like `Canon SX260-SX28`, Altitude `20`, click `Accept` -> `Write`.)*
3. **Start Ground Station (Windows PowerShell):**
   ```powershell
   python ground_station.py
   ```
4. **Start Edge AI Pipeline (WSL2 Ubuntu):**
   ```bash
   gz topic -l | grep image
   python3 edge_pipeline.py --source gazebo --mavlink udpin:0.0.0.0:14551 --point-gimbal --show
   ```
5. **Fly the Mission:**
   - In Gazebo **Entity Tree**, right-click `iris_with_gimbal` -> **Follow**.
   - In Mission Planner **DATA -> Actions**: set mode to **`GUIDED`** -> **Set Mode** -> **Arm/Disarm** -> right-click map **Takeoff** (`20 m`) -> set mode to **`AUTO`** -> **Set Mode**.

### 4. Run the Compute-Saved Benchmark (Run A vs Run B)
```bash
python edge_pipeline.py --source path/to/disaster_video.mp4 --benchmark
```
Results are printed to the terminal and saved to `data/benchmark_report.json`.

---

## Pushing This Project to GitHub (From Your Friend's Laptop)

1. Copy the `disaster_edge_ai` folder from the USB drive onto the laptop (e.g. `Desktop\disaster_edge_ai`).
2. Create a **new empty repository** on GitHub (do **not** initialize with README or `.gitignore`).
3. Open **PowerShell** (or Terminal) inside the `disaster_edge_ai` folder and run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Adaptive-Compute Edge AI UAV Disaster Response"
   git branch -M main
   git remote add origin https://github.com/<username>/<repo-name>.git
   git push -u origin main
   ```
   *(If Git asks for identity first, run `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`.)*
   `.gitignore` automatically skips `yolov8n.pt`, `data/`, `ground_data/`, and `__pycache__/`, so only clean code and docs are pushed.
