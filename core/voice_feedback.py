from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import platform
import sys

try:
    import pyttsx3
except Exception:
    pyttsx3 = None


class VoiceFeedback:
    def __init__(self, speech_rate: int, volume: float) -> None:
        self._speech_rate = min(200, max(100, speech_rate))  # Ensure reasonable rate
        self._volume = max(0.5, min(1.0, volume))  # Ensure audible volume
        self._platform = platform.system().lower()
        
        # Choose TTS method based on platform
        if self._platform == "darwin":  # macOS
            self._use_say = shutil.which("say") is not None
            self.engine = None  # Will be created when needed
        elif self._platform == "windows":  # Windows
            self._use_say = False  # Use pyttsx3 on Windows
            self.engine = None
        elif self._platform == "linux":  # Linux
            self._use_say = shutil.which("espeak") is not None  # Try espeak first
            self.engine = None
        else:
            self._use_say = False  # Default to pyttsx3
            self.engine = None
            
        self.enabled = self._use_say or (pyttsx3 is not None)
        self._q: "queue.Queue[str]" = queue.Queue(maxsize=10)
        self._running = True
        self._lock = threading.Lock()
        threading.Thread(target=self._speak_loop, daemon=True).start()

    def _new_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self._speech_rate)
        engine.setProperty("volume", self._volume)
        return engine

    def _speak_loop(self) -> None:
        while self._running:
            try:
                text = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self.enabled:
                continue
            
            # Platform-specific TTS
            if self._platform == "darwin":  # macOS
                if self._use_say:
                    try:
                        subprocess.run([
                            "say", 
                            "-r", str(self._speech_rate),
                            "-v", "Alex",  # Clear voice
                            text
                        ], check=False)
                    except Exception:
                        continue
                else:
                    try:
                        with self._lock:
                            if not self.engine:
                                self.engine = self._new_engine()
                            self.engine.setProperty("rate", self._speech_rate)
                            self.engine.setProperty("volume", max(0.8, self._volume))
                            self.engine.say(text)
                            self.engine.runAndWait()
                    except Exception:
                        try:
                            with self._lock:
                                self.engine = self._new_engine()
                        except Exception:
                            continue
                            
            elif self._platform == "windows":  # Windows
                try:
                    with self._lock:
                        if not self.engine:
                            self.engine = self._new_engine()
                        self.engine.setProperty("rate", self._speech_rate)
                        self.engine.setProperty("volume", max(0.8, self._volume))
                        self.engine.say(text)
                        self.engine.runAndWait()
                except Exception:
                    try:
                        with self._lock:
                            self.engine = self._new_engine()
                    except Exception:
                        continue
                        
            elif self._platform == "linux":  # Linux
                if self._use_say and shutil.which("espeak"):
                    try:
                        subprocess.run([
                            "espeak", 
                            "-s", str(self._speech_rate),
                            "-a", "200",  # Amplitude/volume
                            text
                        ], check=False)
                    except Exception:
                        continue
                else:
                    try:
                        with self._lock:
                            if not self.engine:
                                self.engine = self._new_engine()
                            self.engine.setProperty("rate", self._speech_rate)
                            self.engine.setProperty("volume", max(0.8, self._volume))
                            self.engine.say(text)
                            self.engine.runAndWait()
                    except Exception:
                        try:
                            with self._lock:
                                self.engine = self._new_engine()
                        except Exception:
                            continue
            else:  # Other platforms - use pyttsx3
                try:
                    with self._lock:
                        if not self.engine:
                            self.engine = self._new_engine()
                        self.engine.setProperty("rate", self._speech_rate)
                        self.engine.setProperty("volume", max(0.8, self._volume))
                        self.engine.say(text)
                        self.engine.runAndWait()
                except Exception:
                    try:
                        with self._lock:
                            self.engine = self._new_engine()
                    except Exception:
                        continue

    def speak(self, text: str) -> None:
        if not text:
            return
        if self._q.full():
            return
        self._q.put(text)

    def stop(self) -> None:
        self._running = False
        if self.enabled and (not self._use_say):
            try:
                with self._lock:
                    if self.engine:
                        self.engine.stop()
            except Exception:
                pass

    def test_voice(self) -> bool:
        """Test if voice is working and audible"""
        test_message = "Voice test. Assistant is working."
        print(f"🔊 Testing voice on {self._platform}...")
        
        if self._platform == "darwin":  # macOS
            if self._use_say:
                try:
                    subprocess.run([
                        "say", 
                        "-r", str(self._speech_rate),
                        "-v", "Alex",
                        test_message
                    ], check=True)
                    print("✅ Voice test successful using macOS say")
                    return True
                except Exception as e:
                    print(f"❌ Voice test failed: {e}")
                    return False
            else:
                try:
                    with self._lock:
                        if not self.engine:
                            self.engine = self._new_engine()
                        self.engine.say(test_message)
                        self.engine.runAndWait()
                    print("✅ Voice test successful using pyttsx3")
                    return True
                except Exception as e:
                    print(f"❌ Voice test failed: {e}")
                    return False
                    
        elif self._platform == "windows":  # Windows
            try:
                with self._lock:
                    if not self.engine:
                        self.engine = self._new_engine()
                    self.engine.say(test_message)
                    self.engine.runAndWait()
                print("✅ Voice test successful using pyttsx3 on Windows")
                return True
            except Exception as e:
                print(f"❌ Voice test failed: {e}")
                return False
                
        elif self._platform == "linux":  # Linux
            if self._use_say and shutil.which("espeak"):
                try:
                    subprocess.run([
                        "espeak", 
                        "-s", str(self._speech_rate),
                        "-a", "200",
                        test_message
                    ], check=True)
                    print("✅ Voice test successful using espeak on Linux")
                    return True
                except Exception as e:
                    print(f"❌ Voice test failed: {e}")
                    return False
            else:
                try:
                    with self._lock:
                        if not self.engine:
                            self.engine = self._new_engine()
                        self.engine.say(test_message)
                        self.engine.runAndWait()
                    print("✅ Voice test successful using pyttsx3 on Linux")
                    return True
                except Exception as e:
                    print(f"❌ Voice test failed: {e}")
                    return False
        else:  # Other platforms
            try:
                with self._lock:
                    if not self.engine:
                        self.engine = self._new_engine()
                    self.engine.say(test_message)
                    self.engine.runAndWait()
                print(f"✅ Voice test successful using pyttsx3 on {self._platform}")
                return True
            except Exception as e:
                print(f"❌ Voice test failed: {e}")
                return False
