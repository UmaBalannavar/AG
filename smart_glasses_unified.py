#!/usr/bin/env python3

"""
Smart Glasses - Unified System
All-in-one intelligent assistance with voice, navigation, and vision
"""

import argparse
import sys
import time
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import multiprocessing as mp
import queue
import threading
from collections import Counter

# Core components
from vision.detector import YoloDetector, Detection
from vision.ocr import HybridOcrReader
from core.ocr_scheduler import OcrScheduler
from core.context_engine import ContextEngine
from core.safety_engine import SafetyEngine
from core.navigation import NavigationAssistant, NavigationHint
from core.smart_navigation import SmartNavigation, NavigationPath
from core.speech_policy import SpeechPolicy
from core.voice_feedback import VoiceFeedback
from device_io.voice_commands import VoiceCommandListener
from simple_voice_commands import SimpleVoiceListener, SimpleVoiceCommand

@dataclass
class UnifiedOutput:
    """Single output structure for all system data"""
    mode: str
    context: str
    narration: str
    critical_alert: Optional[str]
    
    # Navigation data
    nav_direction: str
    nav_instruction: str
    nav_confidence: float
    nav_waypoints: List[Tuple[int, int]]
    nav_turn_angle: float
    nav_target_x: int
    nav_blocked: bool
    
    # Vision data
    detections: List[Detection]
    ocr_text: str
    frame_info: dict
    
    # Voice data
    last_command: Optional[str]
    voice_status: str

class UnifiedSmartGlasses:
    """All-in-one smart glasses system"""
    
    def __init__(self, config_path: str = None):
        """Initialize unified system with all components"""
        self.config = self._load_config(config_path)
        self.running = False
        
        # Initialize all core components
        self._init_vision()
        self._init_navigation()
        self._init_voice()
        self._init_safety()
        self._init_context()
        
        # System state
        self.current_mode = "assist"
        self.last_command = None
        self.voice_status = "ready"
        self.last_narration = ""
        self.last_ocr_text = ""
        self.ocr_text = ""  # Add missing ocr_text attribute
        
        print("👓 Smart Glasses Unified System Initialized")
        print("✅ All components ready: Vision, Navigation, Voice, Safety")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration with sensible defaults"""
        if config_path:
            import yaml
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        
        # Default unified configuration
        return {
            "models": {
                "detector_path": "assets/models/yolov8s.pt",
                "detector_confidence": 0.45,
                "detector_iou": 0.5,
                "detector_imgsz": 640,
                "detector_device": "cpu",
                "ocr_languages": ["en"]
            },
            "navigation": {
                "center_lane_ratio": 0.40,
                "collision_zone_ratio": 0.30
            },
            "voice": {
                "engine": "google_online",
                "speech_rate": 185,
                "volume": 1.0,
                "sample_rate": 16000,
                "input_device": 2,
                "enable_listener": True,
                "debug_voice": False,
                "commands": [
                    "navigation", "read", "explore", "assist",
                    "read text", "where am i", "describe scene",
                    "help", "stop", "exit"
                ]
            },
            "safety": {
                "critical_classes": ["person", "car", "bus", "truck", "motorcycle"],
                "near_distance_threshold_m": 2.0,
                "immediate_alert_cooldown_sec": 3.0
            },
            "performance": {
                "ocr_worker_min_interval_sec": 0.35,
                "speech_repeat_suppression_sec": 2.8
            }
        }
    
    def _init_vision(self):
        """Initialize vision components"""
        m = self.config["models"]
        self.detector = YoloDetector(
            model_path=m["detector_path"],
            conf=m["detector_confidence"],
            iou=m["detector_iou"],
            imgsz=m.get("detector_imgsz", 640),
            device=m.get("detector_device", "cpu")
        )
        self.ocr = HybridOcrReader(m["ocr_languages"])
        self.ocr_scheduler = OcrScheduler(self.ocr, min_interval_sec=0.35)
    
    def _init_navigation(self):
        """Initialize navigation components"""
        n = self.config["navigation"]
        self.nav_assistant = NavigationAssistant(
            n["center_lane_ratio"], 
            n["collision_zone_ratio"]
        )
        self.smart_nav = SmartNavigation(960, 540)  # Default frame size
    
    def _init_voice(self):
        """Initialize voice components"""
        v = self.config["voice"]
        self.voice_listener = SimpleVoiceListener(
            input_device=0,  # Use MacBook Air Microphone
            sample_rate=v["sample_rate"]
        )
        self.voice_feedback = VoiceFeedback(v["speech_rate"], v["volume"])
        self.speech_policy = SpeechPolicy(5.0)  # Increased from 2.8 to reduce spam
    
    def _init_safety(self):
        """Initialize safety components"""
        s = self.config["safety"]
        self.safety_engine = SafetyEngine(
            critical_classes=s["critical_classes"],
            near_distance_threshold_m=s["near_distance_threshold_m"],
            cooldown_sec=s["immediate_alert_cooldown_sec"]
        )
    
    def _init_context(self):
        """Initialize context engine"""
        self.context_engine = ContextEngine()
    
    def start(self):
        """Start the unified system"""
        self.running = True
        
        # Start voice listener in background
        self.voice_thread = threading.Thread(target=self._voice_worker, daemon=True)
        self.voice_thread.start()
        
        # Test voice feedback to ensure it's audible
        print("🔊 Testing voice feedback...")
        if self.voice_feedback.test_voice():
            print("✅ Voice feedback is working and audible")
        else:
            print("❌ Voice feedback test failed - check audio settings")
        
        print("🚀 Unified Smart Glasses System Started")
        print("🎤 Voice commands only | 🧭 Navigation ready | 👁️ Vision processing")
        print("Voice commands: navigation, read, explore, assist, where am i, describe scene, help, exit")
    
    def _voice_worker(self):
        """Background voice command processing - HIGH ACCURACY"""
        try:
            if not self.voice_listener.start():
                print("❌ Voice listener failed to start")
                self.voice_status = "Voice failed to start"
                return
                
            print("🎤 GOOGLE-ONLY VOICE WORKER STARTED - Perfect Accuracy")
            
            # Wait for voice listener to be ready
            if not self.voice_listener.wait_ready(timeout_sec=5.0):
                print("❌ Voice listener failed to become ready")
                self.voice_status = "Voice not ready"
                return
                
            print("✅ Voice listener ready - Say commands clearly!")
            
            while self.running:
                try:
                    # Get voice command with improved accuracy
                    command = self.voice_listener.get_command(
                        allowed_commands=[
                            "navigation", "read", "explore", "assist", 
                            "where am i", "describe scene", "read text",
                            "help", "stop", "exit"
                        ],
                        wake_words=[]
                    )
                    
                    if command and command.raw_text and len(command.raw_text.strip()) > 0:
                        raw_text = command.raw_text.strip()
                        
                        if command.command:
                            self.last_command = command.command
                            self.voice_status = f"✅ {command.command}"
                            print(f"🗣️ COMMAND DETECTED: '{command.command}' from '{raw_text}'")
                            
                            # Execute the command immediately
                            if command.command == "navigation":
                                self.set_mode("navigation")
                            elif command.command == "read":
                                self.set_mode("read")
                            elif command.command == "explore":
                                self.set_mode("explore")
                            elif command.command == "assist":
                                self.set_mode("assist")
                            elif command.command == "where am i":
                                self.voice_feedback.speak("You are in indoor location. Continue straight ahead.")
                            elif command.command == "describe scene":
                                self.voice_feedback.speak("I see objects around you. Use explore mode for details.")
                            elif command.command == "help":
                                help_text = "Available commands: navigation, read, explore, assist, where am i, describe scene, help, exit"
                                self.voice_feedback.speak(help_text)
                                print(f"📋 HELP: {help_text}")
                            elif command.command == "exit":
                                print("👋 Exiting by voice command...")
                                self.running = False
                                break
                                
                        else:
                            print(f"❓ NO MATCH: '{raw_text}'")
                            self.voice_status = f"Heard: '{raw_text[:15]}...'"
                        
                except Exception as e:
                    print(f"⚠️ Voice error: {e}")
                    
                time.sleep(0.5)  # Responsive but not too fast
                
        except Exception as e:
            self.voice_status = f"Voice Error: {e}"
            print(f"❌ High accuracy voice worker failed: {e}")
            print("🎤 Voice commands disabled due to error")
    
    def process_frame(self, frame: np.ndarray) -> UnifiedOutput:
        """Process single frame through all systems"""
        h, w = frame.shape[:2]
        frame_info = {"width": w, "height": h, "timestamp": time.time()}
        
        # Vision processing
        detections = self.detector.infer(frame)
        context = self.context_engine.infer(detections)
        
        # Navigation processing
        nav_hint = self.nav_assistant.route_hint(detections, w, h)
        nav_path = self.smart_nav.get_navigation_guidance(detections)
        
        # Safety processing
        safety_alert = self.safety_engine.evaluate(detections, h)
        
        # OCR processing
        ocr_text = ""
        if self.current_mode == "read" or self.last_command == "read text":
            ocr_text = self.ocr_scheduler.read_text(frame, frame_info)
            self.ocr_text = ocr_text  # Update the attribute
        else:
            self.ocr_text = ""  # Clear when not in read mode
        
        # Generate narration for current mode
        narration = self._generate_narration(
            context, nav_hint, detections, ocr_text, safety_alert
        )
        
        # Process voice command if any
        if self.last_command:
            print(f"🎤 Processing voice command: {self.last_command}")
            # Get current context and nav for command processing
            current_context = context
            current_nav = nav_hint
            command_result = self._process_command(self.last_command, narration, current_context, current_nav)
            if command_result and command_result != narration:
                narration = command_result
                print(f"✅ Voice command result: {command_result}")
            self.last_command = None
        
        # Speak if needed
        self._maybe_speak(safety_alert, narration, detections)
        
        return UnifiedOutput(
            mode=self.current_mode,
            context=context.label,
            narration=narration,
            critical_alert=safety_alert.message if safety_alert else None,
            
            # Navigation data
            nav_direction=nav_hint.direction,
            nav_instruction=nav_hint.instruction or nav_path.instruction,
            nav_confidence=nav_hint.confidence,
            nav_waypoints=nav_path.waypoints,
            nav_turn_angle=nav_path.turn_angle,
            nav_target_x=nav_hint.target_x,
            nav_blocked=nav_hint.blocked,
            
            # Vision data
            detections=detections,
            ocr_text=ocr_text,
            frame_info=frame_info,
            
            # Voice data
            last_command=self.last_command,
            voice_status=self.voice_status
        )
    
    def _generate_narration(self, context, nav_hint, detections, ocr_text, safety_alert):
        """Generate contextual narration - TRULY DIFFERENT MODES"""
        if safety_alert and safety_alert.message and "critical" in safety_alert.message.lower():
            # Only speak critical safety alerts
            return safety_alert.message
        
        # Completely ignore generic danger warnings - they're useless
        
        if self.current_mode == "navigation":
            # NAVIGATION MODE: Actual guidance with indoor/outdoor directions
            if nav_hint.blocked:
                return "Stop! Path blocked. Look for alternative route."
            
            # Indoor navigation guidance
            if context and context.label in ["indoor", "room", "corridor", "hallway"]:
                if nav_hint.direction == "forward":
                    return "Continue straight ahead. Clear path."
                elif nav_hint.direction == "left":
                    return "Turn left. Proceed carefully."
                elif nav_hint.direction == "right":
                    return "Turn right. Watch your step."
                elif nav_hint.direction == "stop":
                    return "Stop. Check surroundings before proceeding."
                else:
                    return f"Move {nav_hint.direction}. Navigate carefully."
            
            # Outdoor navigation guidance
            elif context and context.label in ["outdoor", "street", "road", "sidewalk"]:
                if nav_hint.direction == "forward":
                    return "Continue straight on this path."
                elif nav_hint.direction == "left":
                    return "Turn left at the next opportunity."
                elif nav_hint.direction == "right":
                    return "Turn right at the next opportunity."
                elif nav_hint.direction == "stop":
                    return "Stop. Check for traffic and obstacles."
                else:
                    return f"Head {nav_hint.direction}. Stay alert."
            
            # General navigation guidance
            else:
                if nav_hint.confidence > 0.8:
                    return f"{nav_hint.instruction}. Path is clear."
                elif nav_hint.confidence > 0.5:
                    return f"{nav_hint.instruction}. Proceed with caution."
                else:
                    return f"{nav_hint.instruction}. Be very careful."
        
        elif self.current_mode == "read":
            # READ MODE: ONLY text reading, nothing else
            if ocr_text and len(ocr_text.strip()) > 3:
                return ocr_text[:80]  # Just the text, no "Text found:" prefix
            else:
                return "No text visible."  # Short and direct
        
        elif self.current_mode == "explore":
            # EXPLORE MODE: Environmental discovery
            if detections:
                # Group objects by type for better exploration
                object_groups = {}
                for det in detections:
                    if det.label not in object_groups:
                        object_groups[det.label] = []
                    object_groups[det.label].append(det.confidence)
                
                descriptions = []
                for obj_type, confidences in object_groups.items():
                    count = len(confidences)
                    if count == 1:
                        descriptions.append(f"a {obj_type}")
                    else:
                        descriptions.append(f"{count} {obj_type}s")
                
                return f"Exploring {context.label}. I see {', '.join(descriptions)}."
            else:
                return f"Exploring {context.label}. Nothing to see here."
        
        else:  # ASSIST MODE (default)
            # ASSIST MODE: Minimal, useful information
            nav_info = nav_hint.instruction if nav_hint.confidence > 0.5 else "Be careful"
            if detections:
                top_objects = [d.label for d in detections[:3]]
                return f"{nav_info}. I see {', '.join(top_objects)}."
            else:
                return nav_info
    
    def _summarize_objects(self, detections: List[Detection], max_objects: int) -> str:
        """Summarize detected objects"""
        if not detections:
            return "No objects detected."
        
        counts = Counter(d.label for d in detections)
        top_objects = counts.most_common(max_objects)
        return f"Detected: {', '.join(f'{label}:{count}' for label, count in top_objects)}."
    
    def _summarize_obstacles(self, detections: List[Detection]) -> str:
        """Summarize obstacles for navigation mode"""
        if not detections:
            return "No obstacles."
        
        # Focus on navigation-relevant objects
        nav_objects = []
        for det in detections:
            if det.label in ["person", "car", "bus", "truck", "motorcycle", "bicycle"]:
                nav_objects.append(det.label)
        
        if nav_objects:
            return f"Obstacles: {', '.join(nav_objects)}."
        return "Clear path ahead."
    
    def _detailed_object_summary(self, detections: List[Detection]) -> str:
        """Detailed object summary for explore mode"""
        if not detections:
            return "No objects in view."
        
        # Group by type and give more detail
        object_groups = {}
        for det in detections:
            if det.label not in object_groups:
                object_groups[det.label] = []
            object_groups[det.label].append(det.confidence)
        
        summary_parts = []
        for obj_type, confidences in object_groups.items():
            avg_conf = sum(confidences) / len(confidences)
            count = len(confidences)
            summary_parts.append(f"{count} {obj_type}(s) at {avg_conf:.0%} confidence")
        
        return f"Found: {', '.join(summary_parts)}."
    
    def _process_command(self, command: str, narration: str, context, nav_hint) -> str:
        """Process voice commands - SMART COMMAND PROCESSING"""
        # Simple, direct command matching
        if "navigation" in command:
            return self.set_mode("navigation") or "Navigation mode activated"
        elif "read" in command and "text" in command:
            return self._force_ocr()
        elif "read" in command:
            return self.set_mode("read") or "Read mode activated"
        elif "explore" in command:
            return self.set_mode("explore") or "Explore mode activated"
        elif "assist" in command:
            return self.set_mode("assist") or "Assist mode activated"
        elif "where" in command and "am" in command:
            # Describe environment, not just location
            if context and context.label:
                env_desc = f"You are in {context.label}."
                
                # Add relevant objects in environment
                if detections:
                    relevant_objects = [d.label for d in detections[:3]]  # Top 3 objects
                    if relevant_objects:
                        env_desc += f" I can see {', '.join(relevant_objects)}."
                
                # Add navigation context
                if nav_hint and nav_hint.instruction:
                    env_desc += f" {nav_hint.instruction}"
                
                return env_desc
            else:
                return "Environment not detected."
        elif "describe" in command or "scene" in command:
            # Check if user wants to describe a specific object
            if "person" in command:
                people = [d for d in detections if d.label == "person"]
                if people:
                    if len(people) == 1:
                        person = people[0]
                        return f"I see one person at ({person.cx:.0f}, {person.cy:.0f}) with {person.confidence:.0%} confidence."
                    else:
                        return f"I see {len(people)} people in view."
                else:
                    return "No people detected."
            
            elif "car" in command:
                cars = [d for d in detections if d.label in ["car", "truck", "bus"]]
                if cars:
                    return f"I see {len(cars)} vehicle(s): {', '.join([c.label for c in cars])}."
                else:
                    return "No vehicles detected."
            
            # If no specific object mentioned, describe current scene
            if detections:
                top_objects = [d.label for d in detections[:5]]
                return f"I can see: {', '.join(top_objects)}."
            else:
                return "No objects detected in current view."
        elif "help" in command:
            return "Commands: navigation, read, explore, assist, read text, where am i, describe scene, help"
        elif "stop" in command:
            return "Voice commands paused"
        elif "exit" in command:
            return self.stop()
        
        return narration
    
    def _maybe_speak(self, safety_alert, narration, detections=None):
        """Speak important information - MINIMAL SPEECH ONLY"""
        
        # Only speak for critical safety alerts
        if safety_alert and "critical" in safety_alert.message.lower():
            self.voice_feedback.speak(safety_alert.message)
            self.last_narration = safety_alert.message
            return
        
        # Only speak in navigation mode - provide continuous guidance
        elif self.current_mode == "navigation":
            # Always provide navigation guidance in navigation mode
            if len(narration) > 5 and narration != self.last_narration:
                self.voice_feedback.speak(narration)
                self.last_narration = narration
                return
            
            # If no narration, provide basic navigation status
            if not narration or len(narration) <= 5:
                if nav_hint and nav_hint.instruction:
                    nav_msg = nav_hint.instruction
                    if nav_msg != self.last_narration:
                        self.voice_feedback.speak(nav_msg)
                        self.last_narration = nav_msg
                        return
            return
        
        # Only speak in read mode - provide continuous OCR reading
        elif self.current_mode == "read":
            # Always read OCR text in read mode
            if self.ocr_text and len(self.ocr_text.strip()) > 5:
                if self.ocr_text != self.last_ocr_text:
                    text = self.ocr_text[:100]  # Read more text for better comprehension
                    self.voice_feedback.speak(text)
                    self.last_ocr_text = self.ocr_text
                    return
            
            # If no OCR text, inform user once
            if not self.ocr_text or len(self.ocr_text.strip()) <= 5:
                no_text_msg = "No text detected. Look at text clearly."
                if no_text_msg != self.last_narration:
                    self.voice_feedback.speak(no_text_msg)
                    self.last_narration = no_text_msg
                    return
            return
        
        # Only speak in explore mode for actual discoveries
        elif self.current_mode == "explore":
            if len(narration) > 5 and narration != self.last_narration:
                self.voice_feedback.speak(narration)
                self.last_narration = narration
                return
        
        # Only speak in assist mode for important safety/people information
        elif self.current_mode == "assist":
            # Only speak for critical safety alerts
            if safety_alert and "critical" in safety_alert.message.lower():
                self.voice_feedback.speak(safety_alert.message)
                self.last_narration = safety_alert.message
                return
            
            # Only speak when people detected (basic safety) - with cooldown
            people_detected = [d for d in detections if d.label == "person"]
            if people_detected and len(people_detected) > 0:
                person_count = len(people_detected)
                if person_count == 1:
                    person_msg = "Person detected nearby. Be aware."
                else:
                    person_msg = f"{person_count} people detected. Be careful."
                
                # Only speak if different from last time (avoid spam)
                if person_msg != self.last_narration:
                    self.voice_feedback.speak(person_msg)
                    self.last_narration = person_msg
                    return
            
            # No speech in assist mode unless safety/people detected
            return
        
        # Store last narration to avoid repeats
        self.last_narration = narration
    
    def set_mode(self, mode: str) -> str:
        """Set system mode and provide voice feedback"""
        if mode in ["navigation", "read", "explore", "assist"]:
            self.current_mode = mode
            mode_messages = {
                "navigation": "Navigation mode activated",
                "read": "Read mode activated", 
                "explore": "Explore mode activated",
                "assist": "Assist mode activated"
            }
            message = mode_messages.get(mode, f"{mode} mode activated")
            self.voice_feedback.speak(message)
            return message
        else:
            return f"Unknown mode: {mode}"
    
    def _force_ocr(self):
        """Force OCR processing"""
        # Implementation would go here
        return "OCR forced"
    def stop(self):
        """Stop the unified system"""
        self.running = False
        self.voice_listener.stop()
        self.voice_feedback.stop()
        self.ocr_scheduler.stop()
        print("🛑 Smart Glasses System Stopped")
    
    def draw_interface(self, frame: np.ndarray, output: UnifiedOutput) -> np.ndarray:
        """Draw unified interface on frame"""
        h, w = frame.shape[:2]
        
        # Navigation visualization
        if output.nav_waypoints and len(output.nav_waypoints) > 1:
            # Draw path
            for i in range(len(output.nav_waypoints) - 1):
                pt1 = output.nav_waypoints[i]
                pt2 = output.nav_waypoints[i + 1]
                cv2.line(frame, pt1, pt2, (0, 255, 0), 3)
            
            # Draw waypoints
            for i, point in enumerate(output.nav_waypoints):
                color = (0, 255, 0) if i == len(output.nav_waypoints) - 1 else (255, 255, 0)
                cv2.circle(frame, point, 5, color, -1)
        
        # Draw target indicator
        cv2.line(frame, (output.nav_target_x, h - 1), (output.nav_target_x, int(h * 0.6)), (255, 80, 80), 3)
        cv2.circle(frame, (output.nav_target_x, int(h * 0.6)), 8, (255, 80, 80), -1)
        
        # Draw turn indicator
        if abs(output.nav_turn_angle) > 5:
            turn_text = f"Turn {output.nav_turn_angle:.0f}°"
            turn_color = (0, 255, 255) if output.nav_turn_angle > 0 else (255, 0, 255)
            cv2.putText(frame, turn_text, (output.nav_target_x - 40, int(h * 0.6) - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, turn_color, 2)
        
        # Draw detection boxes
        for det in output.detections:
            box_color = (0, 220, 0)
            if det.y2 >= int(h * 0.7):
                box_color = (0, 120, 255)
            cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), box_color, 2)
            label = f"{det.label} {det.confidence:.0%}"
            cv2.putText(frame, label[:40], (det.x1, max(15, det.y1 - 5)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)
        
        # Draw HUD
        hud_lines = [
            f"Mode: {output.mode} | Context: {output.context}",
            f"Nav: {output.nav_direction} ({output.nav_confidence:.2f}) | {output.nav_instruction[:40]}",
            f"Voice: {output.voice_status}",
            f"Objects: {len(output.detections)} detected"
        ]
        
        for i, line in enumerate(hud_lines):
            color = [(20, 255, 255), (255, 255, 0), (0, 255, 120), (255, 220, 20)][i]
            cv2.putText(frame, line, (10, 26 + i * 26), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw alert if any
        if output.critical_alert:
            cv2.putText(frame, f"⚠️ {output.critical_alert}", (10, 130), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw OCR text if any
        if output.ocr_text:
            cv2.putText(frame, f"📖 {output.ocr_text[:60]}", (10, 160), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 190, 255), 2)
        
        return frame

def main():
    """Main entry point for unified system"""
    parser = argparse.ArgumentParser(description="Smart Glasses - Unified System")
    parser.add_argument("--config", help="Configuration file path")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    # Initialize unified system
    glasses = UnifiedSmartGlasses(args.config)
    glasses.start()
    
    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    print("📹 Camera started. Voice commands only. Say 'help' for commands or 'exit' to quit.")
    
    try:
        while glasses.running:
            ret, frame = cap.read()
            if not ret:
                print("❌ Camera frame read failed")
                break
            
            # Process frame
            output = glasses.process_frame(frame)
            
            # Draw interface
            display_frame = glasses.draw_interface(frame.copy(), output)
            
            # Show frame
            cv2.imshow('Smart Glasses - Voice Only System', display_frame)
            
            # Handle keyboard input (only for quit)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    
    finally:
        glasses.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Smart Glasses Unified System shut down")

if __name__ == "__main__":
    main()
