from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import numpy as np
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


@dataclass
class Detection:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


class YoloDetector:
    def __init__(
        self,
        model_path: str,
        conf: float,
        iou: float,
        imgsz: int = 960,
        device: str = "cpu",
        max_det: int = 100,
    ) -> None:
        self.enabled = YOLO is not None
        self.disabled_reason = ""
        if YOLO is None:
            self.disabled_reason = "ultralytics not installed"
            self.enabled = False
        elif (not model_path) or (not os.path.exists(model_path)):
            self.disabled_reason = f"detector model missing: {model_path}"
            self.enabled = False
        self.model = YOLO(model_path) if self.enabled else None
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.max_det = max_det

    def infer(self, frame: np.ndarray) -> List[Detection]:
        if not self.enabled:
            return []
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            imgsz=self.imgsz,
            device=self.device,
            max_det=self.max_det,
        )
        out: List[Detection] = []
        for r in results:
            names = r.names
            for box in r.boxes:
                cls = int(box.cls[0].item())
                label = names.get(cls, str(cls))
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                out.append(Detection(label, conf, x1, y1, x2, y2))
        return out
