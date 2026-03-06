from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

from core.booster import ZeroDataBooster
from core.context_engine import ContextEngine
from core.navigation import NavigationAssistant
from core.ocr_scheduler import OcrScheduler
from core.safety_engine import SafetyEngine
from core.speech_policy import SpeechPolicy
from core.voice_feedback import VoiceFeedback
from device_io.voice_commands import VoiceCommandListener
from vision.detector import Detection, YoloDetector
from vision.ocr import HybridOcrReader


@dataclass
class PipelineOutput:
    narration: str
    critical_alert: str | None
    mode: str
    context: str
    nav_message: str
    nav_direction: str
    nav_target_x: int
    nav_lane_left: int
    nav_lane_right: int
    nav_blocked: bool
    nav_confidence: float
    ocr_text: str
    detections: list[Detection]
    nav_waypoints: list[tuple[int, int]] = None
    nav_instruction: str = ""
    nav_turn_angle: float = 0.0


class SmartGlassesPipeline:
    def __init__(self, config: dict) -> None:
        m = config["models"]
        s = config["safety"]
        n = config["navigation"]
        v = config["voice"]
        p = config.get("performance", {})
        b = config.get("booster", {})

        self.detector = YoloDetector(
            model_path=m["detector_path"],
            conf=m["detector_confidence"],
            iou=m["detector_iou"],
            imgsz=m.get("detector_imgsz", 640),
            device=m.get("detector_device", "cpu"),
            max_det=m.get("detector_max_det", 60),
        )
        self.ocr = HybridOcrReader(m["ocr_languages"])
        self.ocr_scheduler = OcrScheduler(self.ocr, min_interval_sec=float(p.get("ocr_worker_min_interval_sec", 0.35)))
        self.context = ContextEngine()
        self.nav = NavigationAssistant(n["center_lane_ratio"], n["collision_zone_ratio"])
        self.safety = SafetyEngine(
            critical_classes=s["critical_classes"],
            near_distance_threshold_m=s["near_distance_threshold_m"],
            cooldown_sec=s["immediate_alert_cooldown_sec"],
        )

        self.voice = VoiceFeedback(v["speech_rate"], v["volume"])
        self.speech_policy = SpeechPolicy(p.get("speech_repeat_suppression_sec", 2.8))

        self.enable_listener = bool(v.get("enable_listener", True))
        self.commands = None
        if self.enable_listener:
            self.commands = VoiceCommandListener(
                model_path=m.get("asr_model_path", ""),
                sample_rate=int(v.get("sample_rate", 16000)),
                command_cooldown_sec=float(v.get("command_cooldown_sec", 0.8)),
                input_device=v.get("input_device", None),
                backend=v.get("engine", "google_online"),
                phrase_window_sec=float(v.get("phrase_window_sec", 1.2)),
                quick_window_sec=float(v.get("quick_window_sec", 0.6)),
            )
            self.commands.start()

        self.booster = ZeroDataBooster(
            class_thresholds=b.get("class_thresholds", {}),
            default_threshold=b.get("default_conf_threshold", m["detector_confidence"]),
            min_track_hits=b.get("min_track_hits", 2),
            track_ttl_sec=b.get("track_ttl_sec", 1.0),
            iou_match=b.get("track_iou_match", 0.35),
            ema_alpha=b.get("ema_alpha", 0.5),
        )
        self.booster_enabled = bool(b.get("enabled", True))

        self.wake_words = v["wake_words"]
        self.allowed_commands = v["commands"]
        self.require_wake_word = bool(v.get("require_wake_word", False))
        self.command_aliases = v.get("command_aliases", {})

        self.announce_interval = float(config["system"]["announce_interval_sec"])
        self.detection_interval_frames = int(p.get("detection_interval_frames", 4))
        self.ocr_interval_sec = float(p.get("ocr_interval_sec", 2.2))
        self.assist_ocr_interval_sec = float(p.get("assist_ocr_interval_sec", 4.0))
        self.speak_on_change_only = bool(p.get("speak_on_change_only", True))
        self.nav_change_threshold_px = int(p.get("nav_change_threshold_px", 80))

        self._mode = "assist"
        self._quiet_mode = False
        self._frame_idx = 0
        self._last_detections: list[Detection] = []
        self._external_command: str | None = None

        self._last_announce_time = 0.0
        self._last_summary = ""
        self._last_read_text = "Read mode active."
        self._last_ocr_time = 0.0
        self._last_assist_ocr_time = 0.0
        self._last_assist_ocr = ""
        self._force_ocr_once = False
        self._last_mode_spoken = self._mode
        self._last_nav_direction = "forward"
        self._last_nav_target_x = 0

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode in {"assist", "navigation", "read", "explore"}:
            self._mode = mode
            self.voice.speak(f"{mode} mode enabled")

    def trigger_read_once(self) -> None:
        self._force_ocr_once = True

    def submit_command(self, command: str) -> None:
        c = (command or "").strip().lower()
        self._external_command = c or None

    def _estimate_distance_m(self, det: Detection, frame_h: int) -> float:
        h = max(1, det.y2 - det.y1)
        normalized = h / max(1, frame_h)
        return max(0.3, 4.5 * (1.0 - normalized))

    def _dominant_color_name(self, frame: np.ndarray, det: Detection) -> str:
        if cv2 is None:
            return "unknown"
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, det.x1))
        y1 = max(0, min(h - 1, det.y1))
        x2 = max(x1 + 1, min(w, det.x2))
        y2 = max(y1 + 1, min(h, det.y2))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return "unknown"

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        if float(np.mean(sat)) < 35:
            v = float(np.mean(val))
            if v < 60:
                return "black"
            if v > 190:
                return "white"
            return "gray"

        hue = hsv[:, :, 0]
        masks = {
            "red": ((hue <= 8) | (hue >= 170)),
            "orange": ((hue > 8) & (hue <= 20)),
            "yellow": ((hue > 20) & (hue <= 34)),
            "green": ((hue > 34) & (hue <= 85)),
            "blue": ((hue > 100) & (hue <= 130)),
            "purple": ((hue > 130) & (hue < 170)),
        }
        best = max(masks.items(), key=lambda kv: int(np.count_nonzero(kv[1])))
        return best[0]

    def _objects_with_color(self, frame: np.ndarray, detections: list[Detection], k: int = 4) -> str:
        if not detections:
            return "No major objects."
        ranked = sorted(detections, key=lambda d: d.area, reverse=True)[:k]
        return "I see " + ", ".join(f"{self._dominant_color_name(frame, d)} {d.label}" for d in ranked) + "."

    def _class_summary(self, detections: list[Detection]) -> str:
        if not detections:
            return "No objects detected."
        counts = Counter(d.label for d in detections)
        return "Detected classes: " + ", ".join(f"{k} x{v}" for k, v in counts.most_common(6))

    def _color_warning(self, frame: np.ndarray, detections: list[Detection], frame_h: int) -> str | None:
        if not detections:
            return None
        closest = min(detections, key=lambda d: self._estimate_distance_m(d, frame_h))
        dist = self._estimate_distance_m(closest, frame_h)
        if dist > 2.0:
            return None
        color = self._dominant_color_name(frame, closest)
        return f"Warning: {color} {closest.label} is close at about {dist:.1f} meters."

    def _pull_command(self) -> str | None:
        listened = None
        if self.commands is not None:
            listened = self.commands.get_command(
                self.allowed_commands,
                self.wake_words,
                require_wake_word=self.require_wake_word,
            ).command
        if self._external_command:
            listened = self._external_command
            self._external_command = None
        return self.command_aliases.get(listened, listened)

    def _read_text_once(self, frame) -> str:
        # Non-blocking read path: rely on scheduler latest snapshot.
        latest = self.ocr_scheduler.get_latest(max_age_sec=6.0)
        return latest or "Scanning text..."

    def _mode_narration(self, frame, detections: list[Detection], context, nav) -> tuple[str, str]:
        if self._mode == "read":
            self.ocr_scheduler.submit(frame, detections)
            now = time.time()
            if self._force_ocr_once or (now - self._last_ocr_time >= self.ocr_interval_sec):
                self._last_read_text = self._read_text_once(frame)
                self._last_ocr_time = now
                self._force_ocr_once = False
            return self._last_read_text, self._last_read_text

        if self._mode == "explore":
            return (
                f"In {context.label}. {self._objects_with_color(frame, detections, 6)} {self._class_summary(detections)}",
                "",
            )

        if self._mode == "navigation":
            # Enhanced navigation with environmental awareness
            nav_msg = nav.message
            if hasattr(nav, 'urgency') and nav.urgency == "high":
                nav_msg = f"⚠️ {nav_msg}"
            if hasattr(nav, 'nearby_objects') and nav.nearby_objects:
                nav_msg += f" Nearby: {', '.join(nav.nearby_objects[:2])}"
            return (f"{nav_msg}. {self._objects_with_color(frame, detections, 3)}", "")

        # assist mode: no OCR for better performance
        ocr_hint = ""
        narration = f"In {context.label}. {nav.message}. {self._objects_with_color(frame, detections, 4)}{ocr_hint}"
        return (narration, "")

    def _apply_command(self, command: str | None, frame, detections: list[Detection], context, nav, narration: str, ocr_text: str) -> tuple[str, str]:
        if command is None:
            return narration, ocr_text

        routing = {
            "switch to assist mode": lambda: self.set_mode("assist"),
            "switch to navigation mode": lambda: self.set_mode("navigation"),
            "switch to read mode": lambda: self.set_mode("read"),
            "switch to explore mode": lambda: self.set_mode("explore"),
            "quiet mode": lambda: setattr(self, "_quiet_mode", True),
            "normal mode": lambda: setattr(self, "_quiet_mode", False),
        }
        if command in routing:
            routing[command]()
            if command == "quiet mode":
                return "Voice commands paused", ocr_text
            if command == "normal mode":
                return "Voice commands resumed", ocr_text
            return f"{self._mode} mode activated", ocr_text

        if command == "read text":
            self.ocr_scheduler.submit(frame, detections)
            text = self._read_text_once(frame)
            return text or "No text found", text or ""
        if command == "help":
            return "Available commands: assist mode, navigation mode, read mode, explore mode, read text, pause guidance, resume guidance, where am I, describe scene, what color, classify objects, repeat, help, or exit app.", ocr_text
        if command == "classify objects":
            return self._class_summary(detections), ocr_text
        if command == "what color":
            return self._objects_with_color(frame, detections, 5), ocr_text
        if command == "where am i":
            return f"You are likely in a {context.label}. {context.reason}. {nav.message}.", ocr_text
        if command == "describe scene":
            return f"Context: {context.label}. {context.reason}. {self._objects_with_color(frame, detections, 6)}", ocr_text
        if command == "repeat":
            return self._last_summary or narration, ocr_text

        return narration, ocr_text

    def _maybe_speak(self, alert, color_warning: str | None, narration: str, command: str | None, nav) -> None:
        now = time.time()
        should_speak = now - self._last_announce_time >= self.announce_interval

        candidate = None
        if alert:
            candidate = alert.message
        elif color_warning:
            candidate = color_warning
        elif should_speak and not self._quiet_mode:
            if self.speak_on_change_only:
                mode_changed = self._mode != self._last_mode_spoken
                nav_changed = nav.direction != self._last_nav_direction or abs(nav.target_x - self._last_nav_target_x) >= self.nav_change_threshold_px
                if mode_changed or nav_changed or command is not None or self._mode == "read":
                    candidate = narration
            else:
                candidate = narration

        spoken = self.speech_policy.pick(alert.message if alert else None, color_warning, candidate)
        if spoken:
            self.voice.speak(spoken)
            self._last_announce_time = now
            self._last_summary = spoken
            self._last_mode_spoken = self._mode
            self._last_nav_direction = nav.direction
            self._last_nav_target_x = nav.target_x

    def process_frame(self, frame) -> PipelineOutput:
        h, w = frame.shape[:2]
        self._frame_idx += 1

        if (self._frame_idx % max(1, self.detection_interval_frames)) == 0 or not self._last_detections:
            detections = self.detector.infer(frame)
            if self.booster_enabled:
                detections = self.booster.apply(detections)
            self._last_detections = detections
        else:
            detections = self._last_detections

        context = self.context.infer(detections)
        nav = self.nav.route_hint(detections, w, h)
        alert = self.safety.evaluate(detections, h)
        color_warning = self._color_warning(frame, detections, h)

        command = self._pull_command()
        narration, ocr_text = self._mode_narration(frame, detections, context, nav)
        narration, ocr_text = self._apply_command(command, frame, detections, context, nav, narration, ocr_text)
        self._maybe_speak(alert, color_warning, narration, command, nav)

        return PipelineOutput(
            narration=narration,
            critical_alert=alert.message if alert else None,
            mode=self._mode,
            context=context.label,
            nav_message=nav.message,
            nav_direction=nav.direction,
            nav_target_x=nav.target_x,
            nav_lane_left=nav.lane_left,
            nav_lane_right=nav.lane_right,
            nav_blocked=nav.blocked,
            nav_confidence=nav.confidence,
            nav_waypoints=getattr(nav, 'waypoints', []),
            nav_instruction=getattr(nav, 'instruction', nav.message),
            nav_turn_angle=getattr(nav, 'turn_angle', 0.0),
            ocr_text=ocr_text,
            detections=detections,
        )

    def shutdown(self) -> None:
        if self.commands is not None:
            self.commands.stop()
        self.ocr_scheduler.stop()
        self.voice.stop()

    def runtime_status(self) -> dict:
        return {
            "detector_enabled": bool(getattr(self.detector, "enabled", False)),
            "detector_reason": getattr(self.detector, "disabled_reason", ""),
            "ocr_enabled": bool(getattr(self.ocr, "enabled", False)),
            "voice_listener_enabled": bool(self.commands is not None and getattr(self.commands, "enabled", False)),
            "voice_reason": "" if self.commands is None else getattr(self.commands, "disabled_reason", ""),
        }
