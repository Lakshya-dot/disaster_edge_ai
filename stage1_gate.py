"""Stage 1: Lightweight non-neural anomaly filter for adaptive-compute gating."""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class GateResult:
    flagged: bool
    wake_stage2: bool
    reasons: list[str]
    scores: dict[str, float]


class Stage1Gate:
    """Cheap always-on OpenCV filter that wakes Stage 2 YOLO only on anomalous frames."""

    def __init__(
        self,
        consecutive_required: int = 2,
        hold_frames: int = 2,
        fire_ratio_thresh: float = 0.004,
        smoke_ratio_thresh: float = 0.08,
        motion_ratio_thresh: float = 0.012,
        edge_spike_ratio: float = 1.6,
    ) -> None:
        self.consecutive_required = max(1, consecutive_required)
        self.hold_frames = max(0, hold_frames)
        self.fire_ratio_thresh = fire_ratio_thresh
        self.smoke_ratio_thresh = smoke_ratio_thresh
        self.motion_ratio_thresh = motion_ratio_thresh
        self.edge_spike_ratio = edge_spike_ratio

        self._prev_gray: np.ndarray | None = None
        self._baseline_edge_density: float | None = None
        self._streak = 0
        self._hold_remaining = 0

    def reset(self) -> None:
        """Reset temporal state (used between Run A / Run B benchmark passes)."""
        self._prev_gray = None
        self._baseline_edge_density = None
        self._streak = 0
        self._hold_remaining = 0

    def evaluate(self, frame_bgr: np.ndarray) -> GateResult:
        """Return whether this frame looks anomalous and whether Stage 2 should run."""
        # Downscale for ultra-fast Stage 1 evaluation on Pi / Jetson / CPU.
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        total_px = float(small.shape[0] * small.shape[1])

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1) Fire / flame cue: bright, saturated orange-red-yellow pixels.
        lower_fire_1 = np.array([0, 110, 160], dtype=np.uint8)
        upper_fire_1 = np.array([30, 255, 255], dtype=np.uint8)
        lower_fire_2 = np.array([165, 110, 160], dtype=np.uint8)
        upper_fire_2 = np.array([179, 255, 255], dtype=np.uint8)
        fire_mask = cv2.inRange(hsv, lower_fire_1, upper_fire_1) | cv2.inRange(
            hsv, lower_fire_2, upper_fire_2
        )
        fire_ratio = float(np.count_nonzero(fire_mask)) / total_px

        # 2) Smoke / haze cue: low saturation, mid-to-high brightness, smooth texture.
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        smoke_mask = (sat < 45) & (val > 135) & (val < 245)
        smoke_ratio = float(np.count_nonzero(smoke_mask)) / total_px

        # 3) Motion / object appearance cue via frame differencing.
        motion_ratio = 0.0
        if self._prev_gray is not None:
            diff = cv2.absdiff(blurred, self._prev_gray)
            _, motion_mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
            motion_ratio = float(np.count_nonzero(motion_mask)) / total_px
        self._prev_gray = blurred

        # 4) Foreground structure cue: sudden edge density spike vs empty land/water baseline.
        edges = cv2.Canny(blurred, 60, 150)
        edge_density = float(np.count_nonzero(edges)) / total_px
        if self._baseline_edge_density is None:
            self._baseline_edge_density = max(edge_density, 0.01)
        else:
            # Slowly adapt baseline when scene is calm.
            self._baseline_edge_density = 0.95 * self._baseline_edge_density + 0.05 * edge_density
        edge_ratio = edge_density / max(self._baseline_edge_density, 0.01)

        reasons: list[str] = []
        if fire_ratio >= self.fire_ratio_thresh:
            reasons.append("fire_color")
        if smoke_ratio >= self.smoke_ratio_thresh:
            reasons.append("smoke_haze")
        if motion_ratio >= self.motion_ratio_thresh:
            reasons.append("motion")
        if edge_ratio >= self.edge_spike_ratio:
            reasons.append("foreground_edges")

        flagged = len(reasons) > 0
        if flagged:
            self._streak += 1
        else:
            self._streak = 0

        wake_stage2 = False
        if self._streak >= self.consecutive_required:
            wake_stage2 = True
            self._hold_remaining = self.hold_frames
        elif self._hold_remaining > 0:
            wake_stage2 = True
            self._hold_remaining -= 1

        return GateResult(
            flagged=flagged,
            wake_stage2=wake_stage2,
            reasons=reasons,
            scores={
                "fire_ratio": round(fire_ratio, 4),
                "smoke_ratio": round(smoke_ratio, 4),
                "motion_ratio": round(motion_ratio, 4),
                "edge_ratio": round(edge_ratio, 3),
            },
        )
