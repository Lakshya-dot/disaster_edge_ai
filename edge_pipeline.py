"""7-Block Adaptive-Compute Edge AI Pipeline for UAV Disaster Response.

Blocks:
  1. Camera capture (Gazebo Harmonic topic, video file, or USB/Pi camera)
  2. Stage 1 cheap non-neural anomaly filter
  3. Stage 2 YOLOv8n inference (only on flagged frames)
  4. MAVLink GPS tagging (pymavlink GLOBAL_POSITION_INT or demo path)
  5. SQLite store-and-forward + priority ordering (person before fire/smoke)
  6. Ground station HTTP sync
  7. Compute-saved benchmark (Run A baseline vs Run B gated)
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Iterator, Optional

import cv2
import numpy as np

from alert_store import AlertStore
from mavlink_gps import DemoGpsPath, GpsFix, MavlinkGpsReader
from stage1_gate import Stage1Gate


CLASS_THRESHOLDS = {
    "person": 0.40,
    "fire": 0.35,
    "smoke": 0.35,
}


@dataclass
class Detection:
    det_class: str
    confidence: float
    bbox: tuple[int, int, int, int]


class YoloStage2:
    """Runs YOLOv8n person detection and optional pretrained fire/smoke weights."""

    def __init__(
        self,
        person_weights: str = "yolov8n.pt",
        fire_weights: Optional[str] = None,
    ) -> None:
        from ultralytics import YOLO

        self.person_model = YOLO(person_weights)
        self.fire_model = YOLO(fire_weights) if fire_weights else None

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        detections: list[Detection] = []

        # Person detection (COCO class id 0 = 'person')
        results = self.person_model.predict(frame_bgr, classes=[0], verbose=False)
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf >= CLASS_THRESHOLDS["person"]:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    detections.append(Detection("person", conf, (x1, y1, x2, y2)))

        # Optional fire/smoke pretrained model
        if self.fire_model is not None:
            fire_results = self.fire_model.predict(frame_bgr, verbose=False)
            for r in fire_results:
                names = r.names or {}
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    label = str(names.get(cls_id, "fire")).lower()
                    if "smoke" in label:
                        det_class = "smoke"
                    elif "fire" in label or "flame" in label:
                        det_class = "fire"
                    else:
                        continue
                    conf = float(box.conf[0])
                    if conf >= CLASS_THRESHOLDS[det_class]:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        detections.append(Detection(det_class, conf, (x1, y1, x2, y2)))

        return detections


def iter_gazebo_frames(topic: str, interval_s: float) -> Iterator[np.ndarray]:
    """Subscribe to Gazebo Harmonic camera Image topic via gz-transport."""
    try:
        import gz.transport13 as gz_transport
        from gz.msgs10.image_pb2 import Image as GzImage
    except ImportError as exc:
        raise RuntimeError(
            "Gazebo source requires gz-transport13 and gz-msgs10 inside your WSL2/Linux Python env. "
            "Run `gz topic -l` to check the camera topic, or test with --source <video.mp4>."
        ) from exc

    lock = threading.Lock()
    latest_frame: dict[str, Optional[np.ndarray]] = {"img": None}

    def _on_image(msg: GzImage) -> None:
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size == msg.height * msg.width * 3:
            rgb = buf.reshape((msg.height, msg.width, 3))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            with lock:
                latest_frame["img"] = bgr

    node = gz_transport.Node()
    if not node.subscribe(GzImage, topic, _on_image):
        raise RuntimeError(f"Failed to subscribe to Gazebo topic: {topic}")

    print(f"[Camera] Subscribed to Gazebo topic: {topic}")
    last_emit = 0.0
    while True:
        now = time.monotonic()
        if now - last_emit >= interval_s:
            with lock:
                frame = None if latest_frame["img"] is None else latest_frame["img"].copy()
            if frame is not None:
                last_emit = now
                yield frame
        time.sleep(0.02)


def iter_opencv_frames(source: str, interval_s: float, pace_realtime: bool) -> Iterator[np.ndarray]:
    """Read frames from a video file or USB/Pi camera index at `interval_s`."""
    cap_arg: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/camera source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps * interval_s))) if isinstance(cap_arg, str) else 1

    idx = 0
    last_emit = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if isinstance(cap_arg, str):
                if idx % frame_step == 0:
                    if pace_realtime:
                        elapsed = time.monotonic() - last_emit
                        if elapsed < interval_s:
                            time.sleep(interval_s - elapsed)
                        last_emit = time.monotonic()
                    yield frame
            else:
                now = time.monotonic()
                if now - last_emit >= interval_s:
                    last_emit = now
                    yield frame
            idx += 1
    finally:
        cap.release()


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    gps: GpsFix,
    stage2_ran: bool,
) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = (0, 255, 0) if det.det_class == "person" else (0, 80, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            f"{det.det_class} {det.confidence:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    hud = (
        f"Stage2: {'ON' if stage2_ran else 'SKIP'} | "
        f"GPS: {gps.lat:.6f}, {gps.lon:.6f} ({gps.alt_m:.1f}m) [{gps.source}]"
    )
    cv2.putText(out, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out


def run_benchmark(args: argparse.Namespace) -> None:
    """Compare Run A (always-on YOLO) vs Run B (Stage 1 gated) on a test video."""
    if args.source in ("gazebo",) or args.source.isdigit():
        raise ValueError("--benchmark requires a recorded video file path in --source")

    yolo = YoloStage2(args.person_weights, args.fire_weights)
    gate = Stage1Gate(consecutive_required=args.consecutive)

    # Run A: Baseline (YOLO on every sampled frame)
    run_a_frames = 0
    run_a_dets: list[set[str]] = []
    t0 = time.perf_counter()
    for frame in iter_opencv_frames(args.source, args.interval, pace_realtime=False):
        run_a_frames += 1
        dets = yolo.detect(frame)
        run_a_dets.append({d.det_class for d in dets})
    time_a = time.perf_counter() - t0

    # Run B: Gated Pipeline (Stage 1 on every frame, Stage 2 only when woken)
    gate.reset()
    run_b_frames = 0
    stage2_calls = 0
    run_b_dets: list[set[str]] = []
    t1 = time.perf_counter()
    for frame in iter_opencv_frames(args.source, args.interval, pace_realtime=False):
        run_b_frames += 1
        g = gate.evaluate(frame)
        if g.wake_stage2:
            stage2_calls += 1
            dets = yolo.detect(frame)
            run_b_dets.append({d.det_class for d in dets})
        else:
            run_b_dets.append(set())
    time_b = time.perf_counter() - t1

    total_frames = max(1, run_b_frames)
    trigger_rate = stage2_calls / total_frames
    time_saved_pct = (1.0 - (time_b / max(time_a, 1e-6))) * 100.0
    energy_a_j = args.power_watts * time_a
    energy_b_j = args.power_watts * time_b
    energy_saved_pct = (1.0 - (energy_b_j / max(energy_a_j, 1e-6))) * 100.0

    missed = 0
    total_a_events = 0
    for a_set, b_set in zip(run_a_dets, run_b_dets):
        total_a_events += len(a_set)
        missed += len(a_set - b_set)

    report = {
        "video_source": args.source,
        "sampled_frames": total_frames,
        "run_a_time_s": round(time_a, 3),
        "run_b_time_s": round(time_b, 3),
        "stage2_trigger_rate": round(trigger_rate, 4),
        "stage2_frames": stage2_calls,
        "inference_time_saved_pct": round(time_saved_pct, 2),
        "estimated_energy_a_joules": round(energy_a_j, 2),
        "estimated_energy_b_joules": round(energy_b_j, 2),
        "estimated_energy_saved_pct": round(energy_saved_pct, 2),
        "baseline_detection_events": total_a_events,
        "missed_detections": missed,
    }
    Path("data").mkdir(exist_ok=True)
    Path("data/benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Adaptive-Compute Benchmark (Run A vs Run B) ===")
    for k, v in report.items():
        print(f"  {k}: {v}")


def run_live(args: argparse.Namespace) -> None:
    """Run live 7-block pipeline with Gazebo/video/camera + MAVLink GPS + SQLite alerts."""
    yolo = YoloStage2(args.person_weights, args.fire_weights)
    gate = Stage1Gate(consecutive_required=args.consecutive)
    store = AlertStore(ground_url=args.ground_url)

    mav_reader: Optional[MavlinkGpsReader] = None
    demo_gps = DemoGpsPath(args.demo_path)
    if args.mavlink:
        mav_reader = MavlinkGpsReader(args.mavlink)
        print(f"[MAVLink] Waiting for heartbeat on {args.mavlink} ...")
        if mav_reader.start(timeout_s=8.0):
            print("[MAVLink] Connected! Reading GLOBAL_POSITION_INT.")
            if args.point_gimbal:
                mav_reader.point_gimbal_down(-90.0)
                print("[MAVLink] Commanded iris_with_gimbal pitch = -90 deg (nadir).")
        else:
            print("[MAVLink] No heartbeat yet; falling back to demo GPS path until fix arrives.")

    if args.source == "gazebo":
        frames = iter_gazebo_frames(args.gazebo_topic, args.interval)
    else:
        frames = iter_opencv_frames(args.source, args.interval, pace_realtime=True)

    frame_count = 0
    stage2_count = 0
    try:
        for frame in frames:
            frame_count += 1
            gps = (mav_reader.get_position() if mav_reader else None) or demo_gps.next_position()
            gate_res = gate.evaluate(frame)

            detections: list[Detection] = []
            if gate_res.wake_stage2 or args.always_on:
                stage2_count += 1
                detections = yolo.detect(frame)

            annotated = annotate_frame(frame, detections, gps, gate_res.wake_stage2 or args.always_on)
            for det in detections:
                alert_id = store.save_alert(
                    det_class=det.det_class,
                    confidence=det.confidence,
                    lat=gps.lat,
                    lon=gps.lon,
                    alt_m=gps.alt_m,
                    annotated_frame=annotated,
                )
                print(
                    f"[ALERT #{alert_id}] {det.det_class.upper()} conf={det.confidence:.2f} "
                    f"at ({gps.lat:.6f}, {gps.lon:.6f}, {gps.alt_m:.1f}m)"
                )

            if not detections:
                # Periodically flush buffered alerts when link comes back up.
                store.flush_pending()

            if frame_count % 10 == 0:
                rate = (stage2_count / frame_count) * 100.0
                print(
                    f"[Stats] frames={frame_count} stage2_runs={stage2_count} ({rate:.1f}%) "
                    f"last_gate={gate_res.reasons or 'calm'}"
                )

            if args.show:
                cv2.imshow("Edge AI UAV Feed", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if mav_reader:
            mav_reader.stop()
        if args.show:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Adaptive-Compute Edge AI UAV Pipeline")
    p.add_argument(
        "--source",
        default="gazebo",
        help="'gazebo', camera index ('0'), or path to a video file",
    )
    p.add_argument(
        "--gazebo-topic",
        default="/world/iris_runway/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image",
        help="Gazebo Harmonic camera Image topic (check with `gz topic -l`)",
    )
    p.add_argument("--interval", type=float, default=0.5, help="Seconds between sampled frames (0.5-1.0s)")
    p.add_argument("--consecutive", type=int, default=2, help="Consecutive flagged frames to wake Stage 2")
    p.add_argument("--person-weights", default="yolov8n.pt", help="Ultralytics YOLOv8n weights")
    p.add_argument("--fire-weights", default=None, help="Optional pretrained fire/smoke YOLOv8 weights")
    p.add_argument("--mavlink", default="udpin:0.0.0.0:14551", help="pymavlink endpoint (use 14551 alongside MP on 14550)")
    p.add_argument("--demo-path", default=None, help="Optional JSON flight path for offline GPS demo")
    p.add_argument("--ground-url", default="http://127.0.0.1:5000/api/alerts", help="Ground station POST endpoint")
    p.add_argument("--point-gimbal", action="store_true", help="Send -90 deg pitch command to iris_with_gimbal")
    p.add_argument("--always-on", action="store_true", help="Disable Stage 1 gating (Run A baseline live)")
    p.add_argument("--show", action="store_true", help="Display annotated OpenCV feed")
    p.add_argument("--benchmark", action="store_true", help="Run Run A vs Run B benchmark on a video file")
    p.add_argument("--power-watts", type=float, default=7.5, help="Estimated onboard compute draw (Watts) for energy metric")
    return p.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.benchmark:
        run_benchmark(arguments)
    else:
        run_live(arguments)
