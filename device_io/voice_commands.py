from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    from rapidfuzz import process as rapidfuzz_process
except Exception:
    rapidfuzz_process = None


@dataclass
class VoiceCommandResult:
    command: Optional[str]
    raw_text: str


class VoiceCommandListener:
    """Online voice command listener using Google ASR + sounddevice.

    This class intentionally avoids offline ASR complexity for a cleaner, share-ready flow.
    """

    def __init__(
        self,
        model_path: str = "",
        sample_rate: int = 16000,
        command_cooldown_sec: float = 0.8,
        input_device: int | None = None,
        backend: str = "google_online",
        phrase_window_sec: float = 1.2,
        quick_window_sec: float = 0.6,
    ) -> None:
        self.backend = backend
        self.sample_rate = sample_rate
        self.runtime_sample_rate = sample_rate
        self.runtime_channels = 1
        self.runtime_device: int | None = None
        self.input_device = input_device
        self.command_cooldown_sec = command_cooldown_sec
        self.phrase_window_sec = phrase_window_sec
        self.quick_window_sec = max(0.3, min(phrase_window_sec, quick_window_sec))

        self.enabled = False
        self.disabled_reason = ""
        if sr is None:
            self.disabled_reason = "speech_recognition not installed"
        elif sd is None:
            self.disabled_reason = "sounddevice not installed"
        else:
            self.enabled = True

        self.recognizer = sr.Recognizer() if self.enabled else None
        self.ready = False
        self.last_error = ""
        self.consecutive_errors = 0
        self.max_consecutive_errors = 3

        self._q: "queue.Queue[bytes]" = queue.Queue(maxsize=24)
        self._running = False
        self._latest_text = ""
        self._last_cmd = ""
        self._last_cmd_time = 0.0

    def _audio_callback(self, indata, frames, callback_time, status):
        if status:
            self.last_error = str(status)
        try:
            if self._q.full():
                _ = self._q.get_nowait()
            self._q.put_nowait(bytes(indata))
        except Exception:
            pass

    def _resolve_input_device(self) -> tuple[int | None, int, int]:
        if sd is None:
            return None, self.sample_rate, 1

        candidates: list[tuple[int, int, int]] = []
        
        # Enhanced device detection with priority scoring
        def device_score(dev_info: dict) -> float:
            name = dev_info.get('name', '').lower()
            score = 0.0
            
            # Prefer built-in microphones
            if any(keyword in name for keyword in ['built-in', 'internal', 'macbook', 'imac']):
                score += 10.0
            # Prefer external microphones
            if any(keyword in name for keyword in ['usb', 'external', 'blue', 'yeti', 'snowball']):
                score += 8.0
            # Avoid speaker devices
            if any(keyword in name for keyword in ['speaker', 'output', 'hdmi']):
                score -= 5.0
            # Prefer devices with more channels
            score += min(dev_info.get('max_input_channels', 1), 2) * 2.0
            # Prefer common sample rates
            sr = dev_info.get('default_samplerate', 0)
            if sr in [16000, 44100, 48000]:
                score += 3.0
                
            return score
        
        # Collect all input devices with scores
        device_candidates = []
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get('max_input_channels', 0)) > 0:
                    score = device_score(dev)
                    device_candidates.append((score, idx, dev))
        except Exception:
            pass
            
        # Sort by score (highest first)
        device_candidates.sort(key=lambda x: x[0], reverse=True)
        
        # Add user-specified device first if provided
        if self.input_device is not None:
            idx = int(self.input_device)
            try:
                dev = sd.query_devices(idx)
                max_ch = max(1, int(dev.get('max_input_channels', 1)))
                candidates.append((idx, int(dev.get('default_samplerate', self.sample_rate)), min(2, max_ch)))
            except Exception:
                candidates.append((idx, self.sample_rate, 1))
        
        # Add high-scoring devices
        for score, idx, dev in device_candidates[:5]:  # Top 5 devices
            max_ch = max(1, int(dev.get('max_input_channels', 1)))
            candidates.append((idx, int(dev.get('default_samplerate', self.sample_rate)), min(2, max_ch)))

        # Add default device as fallback
        try:
            default = sd.default.device
            if isinstance(default, (list, tuple)) and len(default) > 0 and default[0] is not None and int(default[0]) >= 0:
                idx = int(default[0])
                if idx not in [c[0] for c in candidates]:
                    try:
                        dev = sd.query_devices(idx)
                        max_ch = max(1, int(dev.get('max_input_channels', 1)))
                        candidates.append((idx, int(dev.get('default_samplerate', self.sample_rate)), min(2, max_ch)))
                    except Exception:
                        candidates.append((idx, self.sample_rate, 1))
        except Exception:
            pass

        seen = set()
        deduped = [c for c in candidates if not (c in seen or seen.add(c))]
        # Expanded sample rate fallbacks for better device compatibility
        sr_fallbacks = [self.sample_rate, 16000, 44100, 48000, 22050, 8000]

        for c, base_sr, ch in deduped:
            for sample_rate_candidate in [base_sr] + [x for x in sr_fallbacks if x != base_sr]:
                for channels in [1, ch]:
                    if channels < 1:
                        continue
                    try:
                        sd.check_input_settings(
                            device=c,
                            channels=channels,
                            samplerate=sample_rate_candidate,
                            dtype="int16",
                        )
                        with sd.RawInputStream(
                            samplerate=sample_rate_candidate,
                            blocksize=0,
                            dtype="int16",
                            channels=channels,
                            device=c,
                        ):
                            return c, sample_rate_candidate, channels
                    except Exception:
                        continue

        self.last_error = "no usable input audio device found"
        return None, self.sample_rate, 1

    def start(self) -> None:
        if not self.enabled:
            return
        self._running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        if not self.enabled or self.recognizer is None or sd is None:
            return

        device, selected_sample_rate, channels = self._resolve_input_device()
        if device is None:
            self.enabled = False
            self.ready = False
            return
        self.runtime_sample_rate = selected_sample_rate
        self.runtime_channels = channels
        self.runtime_device = device

        sample_width = 2
        full_target_bytes = int(self.runtime_sample_rate * self.runtime_channels * sample_width * self.phrase_window_sec)
        quick_target_bytes = int(self.runtime_sample_rate * self.runtime_channels * sample_width * self.quick_window_sec)
        last_quick_attempt = 0.0
        try:
            with sd.RawInputStream(
                samplerate=self.runtime_sample_rate,
                blocksize=0,
                dtype="int16",
                channels=self.runtime_channels,
                callback=self._audio_callback,
                device=device,
            ):
                self.ready = True
                buf = b""
                while self._running:
                    try:
                        buf += self._q.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    def _mono_pcm(raw: bytes) -> bytes:
                        if self.runtime_channels <= 1:
                            return raw
                        import array

                        arr = array.array("h")
                        arr.frombytes(raw)
                        mono = array.array("h", arr[:: self.runtime_channels])
                        return mono.tobytes()

                    now = time.time()
                    # Stage 1: quick recognition for lower command latency.
                    if len(buf) >= quick_target_bytes and (now - last_quick_attempt) >= 0.35:
                        quick_raw = buf[-quick_target_bytes:]
                        quick_audio = sr.AudioData(_mono_pcm(quick_raw), self.runtime_sample_rate, sample_width)
                        last_quick_attempt = now
                        try:
                            quick_text = self.recognizer.recognize_google(quick_audio).strip().lower()
                            if quick_text and len(quick_text) > 2:  # Filter out very short results
                                self._latest_text = quick_text
                                self.consecutive_errors = 0
                        except sr.UnknownValueError:
                            pass
                        except sr.RequestError as exc:
                            self.consecutive_errors += 1
                            self.last_error = f"google request error: {exc} (attempt {self.consecutive_errors}/{self.max_consecutive_errors})"
                            # Try multiple fallback engines
                            fallback_engines = [
                                ('sphinx', lambda audio: self.recognizer.recognize_sphinx(audio)),
                                ('whisper', lambda audio: self.recognizer.recognize_whisper(audio) if hasattr(self.recognizer, 'recognize_whisper') else None),
                            ]
                            
                            for engine_name, engine_func in fallback_engines:
                                try:
                                    result = engine_func(quick_audio)
                                    if result:
                                        quick_text = str(result).strip().lower()
                                        if quick_text and len(quick_text) > 2:
                                            self._latest_text = quick_text
                                            self.consecutive_errors = 0
                                            self.last_error += f" - {engine_name} fallback successful"
                                            break
                                except Exception:
                                    continue

                    # Stage 2: full-window recognition for better accuracy.
                    if len(buf) < full_target_bytes:
                        continue
                    audio = sr.AudioData(_mono_pcm(buf), self.runtime_sample_rate, sample_width)
                    buf = b""
                    try:
                        text = self.recognizer.recognize_google(audio).strip().lower()
                        if text:
                            self._latest_text = text
                            self.consecutive_errors = 0
                    except sr.UnknownValueError:
                        continue
                    except sr.RequestError as exc:
                        self.consecutive_errors += 1
                        self.last_error = f"google request error: {exc} (attempt {self.consecutive_errors}/{self.max_consecutive_errors})"
                        # Try Sphinx as fallback
                        try:
                            text = self.recognizer.recognize_sphinx(audio).strip().lower()
                            if text:
                                self._latest_text = text
                                self.consecutive_errors = 0
                                self.last_error += " - fallback successful"
                        except Exception:
                            continue
        except Exception as exc:
            self.last_error = str(exc)
            self.ready = False
            self.enabled = False

    def wait_ready(self, timeout_sec: float = 4.0) -> bool:
        end = time.time() + timeout_sec
        while time.time() < end:
            if self.ready:
                return True
            if not self.enabled:
                return False
            if self.last_error:
                return False
            time.sleep(0.05)
        return self.ready

    def get_command(
        self,
        allowed_commands: list[str],
        wake_words: list[str],
        require_wake_word: bool = False,
    ) -> VoiceCommandResult:
        if not self.enabled:
            return VoiceCommandResult(command=None, raw_text="")

        text = self._latest_text
        self._latest_text = ""
        if not text:
            return VoiceCommandResult(command=None, raw_text="")

        has_wake = any(w in text for w in wake_words)
        if require_wake_word and not has_wake:
            return VoiceCommandResult(command=None, raw_text=text)
        if has_wake:
            for w in wake_words:
                text = text.replace(w, " ")
            text = " ".join(text.split())

        intent_rules = [
            (("assist",), "switch to assist mode"),
            (("assist", "mode"), "switch to assist mode"),
            (("navigation",), "switch to navigation mode"),
            (("navigation", "mode"), "switch to navigation mode"),
            (("read",), "switch to read mode"),
            (("read", "mode"), "switch to read mode"),
            (("explore",), "switch to explore mode"),
            (("explore", "mode"), "switch to explore mode"),
            (("start", "navigation"), "switch to navigation mode"),
            (("start", "read"), "switch to read mode"),
            (("start", "explore"), "switch to explore mode"),
            (("scan", "text"), "read text"),
            (("read", "text"), "read text"),
            (("where", "am", "i"), "where am i"),
            (("describe", "scene"), "describe scene"),
            (("what", "color"), "what color"),
            (("classify", "object"), "classify objects"),
            (("quiet",), "quiet mode"),
            (("pause", "guidance"), "quiet mode"),
            (("stop", "guidance"), "quiet mode"),
            (("normal",), "normal mode"),
            (("resume", "guidance"), "normal mode"),
            (("repeat",), "repeat"),
            (("help",), "help"),
            (("exit",), "exit app"),
            (("quit",), "exit app"),
        ]
        for tokens, mapped in intent_rules:
            if all(t in text for t in tokens) and mapped in allowed_commands:
                return self._dedupe(mapped, text)

        for candidate in allowed_commands:
            if candidate in text:
                return self._dedupe(candidate, text)

        cmd = None
        score = 0.0
        if rapidfuzz_process is not None:
            best = rapidfuzz_process.extractOne(text, allowed_commands)
            if best:
                cmd, score, _ = best
        else:
            for candidate in allowed_commands:
                s = SequenceMatcher(None, text, candidate).ratio() * 100.0
                if s > score:
                    score = s
                    cmd = candidate

        if not cmd or score < 52:
            return VoiceCommandResult(command=None, raw_text=text)
        return self._dedupe(cmd, text)

    def _dedupe(self, cmd: str, raw_text: str) -> VoiceCommandResult:
        now = time.time()
        if cmd == self._last_cmd and (now - self._last_cmd_time) < self.command_cooldown_sec:
            return VoiceCommandResult(command=None, raw_text=raw_text)
        self._last_cmd = cmd
        self._last_cmd_time = now
        return VoiceCommandResult(command=cmd, raw_text=raw_text)

    def stop(self) -> None:
        self._running = False
