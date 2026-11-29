"""MAVLink GPS telemetry reader (SITL / Pixhawk) with deterministic demo fallback."""

from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Optional


@dataclass
class GpsFix:
    lat: float
    lon: float
    alt_m: float
    source: str


class MavlinkGpsReader:
    """Reads GLOBAL_POSITION_INT from ArduPilot SITL/Pixhawk via pymavlink."""

    def __init__(self, connection_str: str = "udpin:0.0.0.0:14551") -> None:
        self.connection_str = connection_str
        self._lock = threading.Lock()
        self._latest: Optional[GpsFix] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._master = None

    def start(self, timeout_s: float = 5.0) -> bool:
        """Connect to MAVLink stream and start background position reader."""
        from pymavlink import mavutil

        self._master = mavutil.mavlink_connection(self.connection_str)
        hb = self._master.wait_heartbeat(timeout=timeout_s)
        if hb is None:
            return False

        # Request GLOBAL_POSITION_INT stream at 5 Hz so position is always fresh.
        self._master.mav.command_long_send(
            self._master.target_system,
            self._master.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            0,
            mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
            200_000,  # 200 ms -> 5 Hz
            0,
            0,
            0,
            0,
            0,
        )

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def point_gimbal_down(self, pitch_deg: float = -90.0) -> None:
        """Point iris_with_gimbal camera downward for nadir disaster survey."""
        if self._master is None:
            return
        from pymavlink import mavutil

        self._master.mav.command_long_send(
            self._master.target_system,
            self._master.target_component,
            mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL,
            0,
            pitch_deg,  # pitch (deg)
            0.0,        # roll (deg)
            0.0,        # yaw (deg)
            0,
            0,
            0,
            mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING,
        )

    def _loop(self) -> None:
        while not self._stop_event.is_set() and self._master is not None:
            msg = self._master.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=0.5)
            if msg is not None:
                with self._lock:
                    self._latest = GpsFix(
                        lat=msg.lat / 1e7,
                        lon=msg.lon / 1e7,
                        alt_m=msg.relative_alt / 1000.0,
                        source="mavlink",
                    )

    def get_position(self) -> Optional[GpsFix]:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class DemoGpsPath:
    """Deterministic simulated GPS flight path around Gazebo iris_runway (CMAC)."""

    def __init__(self, path_file: Optional[str] = None) -> None:
        if path_file and Path(path_file).exists():
            self._points = json.loads(Path(path_file).read_text(encoding="utf-8"))
        else:
            # Default rectangular grid over ArduPilot SITL CMAC runway (-35.363262, 149.165237)
            base_lat, base_lon = -35.363262, 149.165237
            self._points = [
                {"lat": base_lat + i * 0.00012, "lon": base_lon + (j * 0.00015), "alt_m": 20.0}
                for i in range(6)
                for j in (range(4) if i % 2 == 0 else reversed(range(4)))
            ]
        self._idx = 0

    def next_position(self) -> GpsFix:
        pt = self._points[self._idx % len(self._points)]
        self._idx += 1
        return GpsFix(
            lat=float(pt["lat"]),
            lon=float(pt["lon"]),
            alt_m=float(pt.get("alt_m", 20.0)),
            source="demo_path",
        )
