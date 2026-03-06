from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from vision.detector import Detection
from vision.ocr import EasyOcrReader


@dataclass
class OcrSnapshot:
    text: str
    updated_at: float


class OcrScheduler:
    """Background OCR scheduler with ROI-first strategy.

    Non-blocking from main vision loop:
    - submit latest frame/detections
    - worker consumes latest job only
    - exposes most recent OCR text snapshot
    """

    text_friendly_labels = {
        "book",
        "cell phone",
        "laptop",
        "tv",
        "monitor",
        "keyboard",
        "remote",
        "stop sign",
        "traffic light",
    }

    def __init__(self, ocr: EasyOcrReader, min_interval_sec: float = 0.35) -> None:
        self.ocr = ocr
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._job: tuple[np.ndarray, list[Detection]] | None = None
        self._running = True
        self._last_run = 0.0
        self._latest = OcrSnapshot(text="", updated_at=0.0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, detections: list[Detection]) -> None:
        with self._lock:
            self._job = (frame.copy(), list(detections))

    def get_latest(self, max_age_sec: float = 5.0) -> str:
        snap = self._latest
        if not snap.text:
            return ""
        if time.time() - snap.updated_at > max_age_sec:
            return ""
        return snap.text

    def _run(self) -> None:
        while self._running:
            now = time.time()
            if now - self._last_run < self.min_interval_sec:
                time.sleep(0.02)
                continue

            with self._lock:
                job = self._job
                self._job = None

            if job is None:
                time.sleep(0.03)
                continue

            frame, detections = job
            text = self._extract_text_roi_first(frame, detections)
            self._latest = OcrSnapshot(text=text, updated_at=time.time())
            self._last_run = time.time()

    def _extract_text_roi_first(self, frame: np.ndarray, detections: list[Detection]) -> str:
        h, w = frame.shape[:2]

        # 1) ROI-first on likely text-bearing detections.
        ranked = sorted(detections, key=lambda d: d.area, reverse=True)
        rois: list[np.ndarray] = []
        for d in ranked[:8]:
            if d.label not in self.text_friendly_labels and d.area < (h * w * 0.04):
                continue
            x1 = max(0, min(w - 1, d.x1))
            y1 = max(0, min(h - 1, d.y1))
            x2 = max(x1 + 1, min(w, d.x2))
            y2 = max(y1 + 1, min(h, d.y2))
            rois.append(frame[y1:y2, x1:x2])

        # Also include center strip where signs/screens often appear.
        cx1, cx2 = int(w * 0.2), int(w * 0.8)
        cy1, cy2 = int(h * 0.25), int(h * 0.75)
        rois.append(frame[cy1:cy2, cx1:cx2])

        best_lines: list[str] = []
        for roi in rois:
            if roi.size == 0:
                continue
            lines = self.ocr.read(roi)
            if lines:
                best_lines = [l.text for l in lines[:4]]
                break

        # 2) Fallback to full frame if ROI scan failed.
        if not best_lines:
            lines = self.ocr.read(frame)
            best_lines = [l.text for l in lines[:4]] if lines else []

        return ("Detected text: " + ". ".join(best_lines)) if best_lines else ""

    def stop(self) -> None:
        self._running = False
