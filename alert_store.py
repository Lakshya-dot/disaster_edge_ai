"""SQLite store-and-forward alert buffer with priority ordering."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Optional
import cv2
import numpy as np
import requests


PRIORITY_MAP = {
    "person": 1,
    "fire": 2,
    "smoke": 3,
}


class AlertStore:
    """Persists alerts locally in SQLite and flushes to ground station when reachable."""

    def __init__(
        self,
        db_path: str = "data/alerts.db",
        snapshot_dir: str = "data/snapshots",
        ground_url: Optional[str] = "http://127.0.0.1:5000/api/alerts",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.ground_url = ground_url
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    det_class TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    alt_m REAL NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    synced INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def save_alert(
        self,
        det_class: str,
        confidence: float,
        lat: float,
        lon: float,
        alt_m: float,
        annotated_frame: np.ndarray,
    ) -> int:
        """Save snapshot + SQLite row immediately, then try flushing pending alerts."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        safe_ts = ts.replace(":", "-")
        snap_name = f"{safe_ts}_{det_class}_{confidence:.2f}.jpg"
        snap_path = self.snapshot_dir / snap_name
        cv2.imwrite(str(snap_path), annotated_frame)

        priority = PRIORITY_MAP.get(det_class.lower(), 9)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (det_class, priority, confidence, lat, lon, alt_m, timestamp_utc, snapshot_path, synced)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (det_class, priority, float(confidence), float(lat), float(lon), float(alt_m), ts, str(snap_path)),
            )
            conn.commit()
            alert_id = int(cur.lastrowid)

        self.flush_pending()
        return alert_id

    def flush_pending(self) -> int:
        """Send unsynced alerts in priority-then-time order (person before fire)."""
        if not self.ground_url:
            return 0

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM alerts
                WHERE synced = 0
                ORDER BY priority ASC, id ASC
                """
            ).fetchall()

        sent_count = 0
        for row in rows:
            payload = {
                "edge_id": row["id"],
                "det_class": row["det_class"],
                "priority": row["priority"],
                "confidence": row["confidence"],
                "lat": row["lat"],
                "lon": row["lon"],
                "alt_m": row["alt_m"],
                "timestamp_utc": row["timestamp_utc"],
            }
            try:
                snap_file = Path(row["snapshot_path"])
                if snap_file.exists():
                    with snap_file.open("rb") as f:
                        resp = requests.post(
                            self.ground_url,
                            data=payload,
                            files={"snapshot": (snap_file.name, f, "image/jpeg")},
                            timeout=1.5,
                        )
                else:
                    resp = requests.post(self.ground_url, data=payload, timeout=1.5)

                if resp.status_code in (200, 201):
                    with self._connect() as conn:
                        conn.execute("UPDATE alerts SET synced = 1 WHERE id = ?", (row["id"],))
                        conn.commit()
                    sent_count += 1
                else:
                    break
            except requests.RequestException:
                # Link is down — keep remaining alerts buffered locally.
                break

        return sent_count
