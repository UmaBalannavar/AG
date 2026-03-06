from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from vision.detector import Detection


@dataclass
class SceneContext:
    label: str
    reason: str


class ContextEngine:
    """Heuristic context for robust offline behavior without cloud models."""

    street_signals = {"car", "bus", "truck", "motorcycle", "bicycle", "traffic light", "crosswalk"}
    indoor_signals = {"chair", "table", "sofa", "bed", "tv", "laptop", "door"}
    store_signals = {"bottle", "package", "shelf", "cart", "counter"}

    def infer(self, detections: list[Detection]) -> SceneContext:
        labels = [d.label for d in detections]
        counts = Counter(labels)

        street_score = sum(counts[k] for k in self.street_signals)
        indoor_score = sum(counts[k] for k in self.indoor_signals)
        store_score = sum(counts[k] for k in self.store_signals)

        if street_score >= max(indoor_score, store_score, 1):
            return SceneContext("street", "Detected road traffic objects around you")
        if store_score > max(street_score, indoor_score):
            return SceneContext("store", "Detected shelf/product-like environment")
        return SceneContext("room", "Detected furniture and indoor objects")
