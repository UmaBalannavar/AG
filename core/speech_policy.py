from __future__ import annotations

import time


class SpeechPolicy:
    """Prioritize urgent speech and suppress repetitive chatter."""

    def __init__(self, repeat_suppression_sec: float = 2.5) -> None:
        self.repeat_suppression_sec = repeat_suppression_sec
        self._last_text = ""
        self._last_time = 0.0

    def pick(self, critical_alert: str | None, color_warning: str | None, narration: str | None) -> str | None:
        candidate = critical_alert or color_warning or narration
        if not candidate:
            return None
        now = time.time()
        if candidate == self._last_text and (now - self._last_time) < self.repeat_suppression_sec:
            return None
        self._last_text = candidate
        self._last_time = now
        return candidate
