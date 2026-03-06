from __future__ import annotations

import time
from dataclasses import dataclass

from vision.detector import Detection


@dataclass
class _Track:
    tid: int
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    conf_ema: float
    hits: int
    last_seen: float


class ZeroDataBooster:
    """Post-detection booster without custom data.

    - class-specific confidence thresholds
    - temporal tracking + EMA confidence smoothing
    - jitter reduction by emitting stable track boxes
    """

    def __init__(
        self,
        class_thresholds: dict[str, float],
        default_threshold: float,
        min_track_hits: int,
        track_ttl_sec: float,
        iou_match: float,
        ema_alpha: float,
    ) -> None:
        self.class_thresholds = class_thresholds
        self.default_threshold = default_threshold
        self.min_track_hits = min_track_hits
        self.track_ttl_sec = track_ttl_sec
        self.iou_match = iou_match
        self.ema_alpha = ema_alpha
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def _threshold_for(self, label: str) -> float:
        return float(self.class_thresholds.get(label, self.default_threshold))

    @staticmethod
    def _iou(a: Detection, b: _Track) -> float:
        ix1 = max(a.x1, b.x1)
        iy1 = max(a.y1, b.y1)
        ix2 = min(a.x2, b.x2)
        iy2 = min(a.y2, b.y2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
        area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
        union = max(1, area_a + area_b - inter)
        return inter / union

    def _match_track(self, det: Detection) -> int | None:
        best_tid = None
        best_iou = 0.0
        for tid, tr in self._tracks.items():
            if tr.label != det.label:
                continue
            score = self._iou(det, tr)
            if score > best_iou:
                best_iou = score
                best_tid = tid
        if best_iou < self.iou_match:
            return None
        return best_tid

    def _prune(self, now: float) -> None:
        stale = [tid for tid, tr in self._tracks.items() if now - tr.last_seen > self.track_ttl_sec]
        for tid in stale:
            self._tracks.pop(tid, None)

    def apply(self, detections: list[Detection]) -> list[Detection]:
        now = time.time()
        self._prune(now)

        # First pass: class-wise confidence filtering.
        filtered = [d for d in detections if d.confidence >= self._threshold_for(d.label)]

        # Second pass: update/create temporal tracks.
        for d in filtered:
            tid = self._match_track(d)
            if tid is None:
                self._tracks[self._next_id] = _Track(
                    tid=self._next_id,
                    label=d.label,
                    x1=d.x1,
                    y1=d.y1,
                    x2=d.x2,
                    y2=d.y2,
                    conf_ema=d.confidence,
                    hits=1,
                    last_seen=now,
                )
                self._next_id += 1
            else:
                tr = self._tracks[tid]
                tr.conf_ema = (1.0 - self.ema_alpha) * tr.conf_ema + self.ema_alpha * d.confidence
                tr.x1 = int((tr.x1 + d.x1) / 2)
                tr.y1 = int((tr.y1 + d.y1) / 2)
                tr.x2 = int((tr.x2 + d.x2) / 2)
                tr.y2 = int((tr.y2 + d.y2) / 2)
                tr.hits += 1
                tr.last_seen = now

        # Emit stable tracks only.
        out: list[Detection] = []
        for tr in self._tracks.values():
            if tr.hits < self.min_track_hits:
                continue
            out.append(
                Detection(
                    label=tr.label,
                    confidence=tr.conf_ema,
                    x1=tr.x1,
                    y1=tr.y1,
                    x2=tr.x2,
                    y2=tr.y2,
                )
            )
        return out
