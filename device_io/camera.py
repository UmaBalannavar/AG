from __future__ import annotations

import cv2


class CameraStream:
    def __init__(self, source: int, width: int, height: int, fps: int) -> None:
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self._warned_unavailable = False

    @property
    def is_opened(self) -> bool:
        return bool(self.cap and self.cap.isOpened())

    def read(self):
        if not self.is_opened:
            if not self._warned_unavailable:
                print("[camera] camera device unavailable or permission denied.")
                self._warned_unavailable = True
            return None
        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame

    def release(self) -> None:
        self.cap.release()
