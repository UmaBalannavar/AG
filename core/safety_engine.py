from __future__ import annotations

import time
from dataclasses import dataclass

from vision.detector import Detection


@dataclass
class SafetyAlert:
    severity: str
    message: str


class SafetyEngine:
    def __init__(self, critical_classes: list[str], near_distance_threshold_m: float, cooldown_sec: float) -> None:
        self.critical = set(critical_classes)
        self.near_distance_threshold_m = near_distance_threshold_m
        self.cooldown_sec = cooldown_sec
        self._last_alert_time = 0.0

    def _estimate_distance_m(self, det: Detection, frame_h: int) -> float:
        # Monocular proxy: larger vertical footprint usually means closer object.
        h = max(1, det.y2 - det.y1)
        normalized = h / max(1, frame_h)
        return max(0.3, 4.5 * (1.0 - normalized))

    def evaluate(self, detections: list[Detection], frame_h: int) -> SafetyAlert | None:
        now = time.time()
        if now - self._last_alert_time < self.cooldown_sec:
            return None

        risky = []
        for d in detections:
            if d.label not in self.critical:
                continue
            dist = self._estimate_distance_m(d, frame_h)
            risky.append((dist, d))

        if not risky:
            return None

        risky.sort(key=lambda x: x[0])
        dist, det = risky[0]
        if dist <= self.near_distance_threshold_m:
            self._last_alert_time = now
            return SafetyAlert(
                severity="critical",
                message=f"Danger: {det.label} very close at about {dist:.1f} meters",
            )
        return None
