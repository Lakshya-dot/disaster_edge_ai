"""Ground-station Flask dashboard for receiving and displaying GPS-tagged UAV alerts."""

from pathlib import Path
import sqlite3

from flask import Flask, jsonify, render_template_string, request, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__)

GROUND_DIR = Path("ground_data")
GROUND_SNAPS = GROUND_DIR / "snapshots"
GROUND_DB = GROUND_DIR / "ground_alerts.db"
GROUND_SNAPS.mkdir(parents=True, exist_ok=True)


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(GROUND_DB)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ground_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                edge_id INTEGER,
                det_class TEXT NOT NULL,
                priority INTEGER NOT NULL,
                confidence REAL NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                alt_m REAL NOT NULL,
                timestamp_utc TEXT NOT NULL,
                snapshot_file TEXT
            )
            """
        )
        conn.commit()


_init_db()


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>UAV Disaster Response Ground Station</title>
  <meta http-equiv="refresh" content="3">
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    h1 { margin-bottom: 4px; }
    .sub { color: #94a3b8; margin-bottom: 20px; }
    table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }
    th { background: #0b1324; color: #cbd5e1; }
    .badge { padding: 3px 8px; border-radius: 999px; font-weight: 600; font-size: 12px; }
    .p-person { background: #16a34a; color: #fff; }
    .p-fire { background: #dc2626; color: #fff; }
    .p-smoke { background: #d97706; color: #fff; }
    img.thumb { height: 64px; border-radius: 4px; border: 1px solid #475569; }
    a { color: #38bdf8; }
  </style>
</head>
<body>
  <h1>UAV Disaster Response — Ground Station</h1>
  <div class="sub">Priority sorted: Person (P1) before Fire (P2) and Smoke (P3). Auto-refreshes every 3s.</div>
  <table>
    <thead>
      <tr>
        <th>Priority</th>
        <th>Class</th>
        <th>Confidence</th>
        <th>GPS (Lat, Lon, Alt)</th>
        <th>Timestamp (UTC)</th>
        <th>Snapshot</th>
      </tr>
    </thead>
    <tbody>
      {% for a in alerts %}
      <tr>
        <td>P{{ a.priority }}</td>
        <td><span class="badge p-{{ a.det_class }}">{{ a.det_class.upper() }}</span></td>
        <td>{{ "%.2f"|format(a.confidence) }}</td>
        <td>
          <a href="https://maps.google.com/?q={{ a.lat }},{{ a.lon }}" target="_blank">
            {{ "%.6f"|format(a.lat) }}, {{ "%.6f"|format(a.lon) }}
          </a> ({{ "%.1f"|format(a.alt_m) }} m)
        </td>
        <td>{{ a.timestamp_utc }}</td>
        <td>
          {% if a.snapshot_file %}
          <a href="/snapshots/{{ a.snapshot_file }}" target="_blank">
            <img class="thumb" src="/snapshots/{{ a.snapshot_file }}" alt="snapshot">
          </a>
          {% else %}—{% endif %}
        </td>
      </tr>
      {% else %}
      <tr><td colspan="6">No alerts received yet. Waiting for drone detections...</td></tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
"""


@app.route("/")
def index():
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM ground_alerts ORDER BY priority ASC, id DESC LIMIT 200"
        ).fetchall()
    return render_template_string(DASHBOARD_HTML, alerts=rows)


@app.route("/api/alerts", methods=["GET"])
def get_alerts():
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM ground_alerts ORDER BY priority ASC, id DESC LIMIT 200"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/alerts", methods=["POST"])
def receive_alert():
    data = request.form if request.form else (request.get_json(silent=True) or {})
    snap_name = None
    if "snapshot" in request.files:
        f = request.files["snapshot"]
        if f.filename:
            snap_name = secure_filename(f.filename)
            f.save(GROUND_SNAPS / snap_name)

    with _db() as conn:
        conn.execute(
            """
            INSERT INTO ground_alerts (edge_id, det_class, priority, confidence, lat, lon, alt_m, timestamp_utc, snapshot_file)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(data.get("edge_id", 0)),
                str(data.get("det_class", "unknown")),
                int(data.get("priority", 9)),
                float(data.get("confidence", 0.0)),
                float(data.get("lat", 0.0)),
                float(data.get("lon", 0.0)),
                float(data.get("alt_m", 0.0)),
                str(data.get("timestamp_utc", "")),
                snap_name,
            ),
        )
        conn.commit()
    return jsonify({"status": "ok"}), 201


@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename: str):
    return send_from_directory(GROUND_SNAPS, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
