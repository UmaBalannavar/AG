from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from vision.detector import Detection
from core.smart_navigation import SmartNavigation, NavigationPath


@dataclass
class NavigationHint:
    direction: str
    message: str
    target_x: int
    lane_left: int
    lane_right: int
    blocked: bool
    confidence: float
    nearby_objects: List[str] = None
    path_clearance: float = 0.0
    urgency: str = "normal"
    waypoints: List[Tuple[int, int]] = None
    instruction: str = ""
    turn_angle: float = 0.0


class NavigationAssistant:
    def __init__(self, center_lane_ratio: float, collision_zone_ratio: float, frame_w: int = 960, frame_h: int = 540) -> None:
        self.center_lane_ratio = center_lane_ratio
        self.collision_zone_ratio = collision_zone_ratio
        self.frame_w = frame_w
        self.frame_h = frame_h
        
        # Initialize smart navigation
        self.smart_nav = SmartNavigation(frame_w, frame_h)
        
        # Enhanced navigation parameters
        self.critical_classes = {
            'person', 'car', 'bus', 'truck', 'motorcycle', 'bicycle', 
            'stairs', 'pothole', 'dog', 'cat', 'chair', 'table'
        }
        self.safety_distance = {
            'person': 2.0, 'car': 3.0, 'bus': 3.5, 'truck': 4.0,
            'motorcycle': 2.5, 'bicycle': 2.0, 'stairs': 1.5,
            'pothole': 1.0, 'dog': 1.5, 'cat': 1.0, 'chair': 1.2,
            'table': 1.5
        }
        self.path_history = []  # Track recent path suggestions
        self.max_history = 5

    def route_hint(self, detections: List[Detection], frame_w: int, frame_h: int) -> NavigationHint:
        """Get navigation hint with enhanced indoor/outdoor guidance"""
        # Update frame dimensions if changed
        if frame_w != self.frame_w or frame_h != self.frame_h:
            self.frame_w = frame_w
            self.frame_h = frame_h
            self.smart_nav = SmartNavigation(frame_w, frame_h)
        
        center_left = int(frame_w * (0.5 - self.center_lane_ratio / 2))
        center_right = int(frame_w * (0.5 + self.center_lane_ratio / 2))
        
        if not detections:
            target_x = frame_w // 2
            return NavigationHint(
                direction="forward",
                message="Path clear. Continue straight ahead.",
                target_x=target_x,
                lane_left=center_left,
                lane_right=center_right,
                blocked=False,
                confidence=0.9,
                nearby_objects=[],
                path_clearance=1.0,
                urgency="normal",
                waypoints=[(target_x, frame_h//2)],
                instruction="Continue straight ahead",
                turn_angle=0.0
            )
        
        # Get smart navigation guidance
        nav_path = self.smart_nav.get_navigation_guidance(detections)
        
        # Determine if center is blocked
        collision_top = frame_h * (1 - self.collision_zone_ratio)
        blocked_center = any(
            d.cx >= center_left and d.cx <= center_right and d.y2 >= collision_top 
            for d in detections
        )
        
        # Detect environment type (indoor/outdoor)
        indoor_objects = {'chair', 'table', 'door', 'window', 'stairs', 'person'}
        outdoor_objects = {'car', 'bus', 'truck', 'motorcycle', 'bicycle', 'traffic light', 'stop sign'}
        
        indoor_count = sum(1 for d in detections if d.label in indoor_objects)
        outdoor_count = sum(1 for d in detections if d.label in outdoor_objects)
        
        # Determine environment and provide specific guidance
        if indoor_count > outdoor_count:
            # Indoor navigation
            if blocked_center:
                instruction = "Stop! Path blocked. Look for alternative route."
            elif nav_path.direction == "left":
                instruction = "Turn left. Watch for furniture and obstacles."
            elif nav_path.direction == "right":
                instruction = "Turn right. Proceed carefully indoors."
            elif nav_path.direction == "forward":
                instruction = "Continue straight. Clear path ahead."
            else:
                instruction = f"Move {nav_path.direction}. Navigate carefully indoors."
        else:
            # Outdoor navigation
            if blocked_center:
                instruction = "Stop! Check for traffic and find safe path."
            elif nav_path.direction == "left":
                instruction = "Turn left at the next safe opportunity."
            elif nav_path.direction == "right":
                instruction = "Turn right when it's safe to do so."
            elif nav_path.direction == "forward":
                instruction = "Continue straight. Stay on the path."
            else:
                instruction = f"Head {nav_path.direction}. Stay alert outdoors."
        
        # Determine urgency based on critical objects
        critical_nearby = any(
            obj in self.critical_classes for obj in [d.label for d in detections if d.y2 >= collision_top]
        )
        urgency = "high" if critical_nearby else "normal"
        
        # Create enhanced message with environment context
        message = instruction
        if nav_path.obstacle_info:
            message += f" ⚠️ {', '.join(nav_path.obstacle_info[:2])}"
        
        return NavigationHint(
            direction=nav_path.direction,
            message=message,
            target_x=nav_path.waypoints[-1][0] if nav_path.waypoints else frame_w // 2,
            lane_left=center_left,
            lane_right=center_right,
            blocked=blocked_center,
            confidence=nav_path.confidence,
            nearby_objects=nav_path.obstacle_info,
            path_clearance=nav_path.confidence,
            urgency=urgency,
            waypoints=nav_path.waypoints,
            instruction=instruction,
            turn_angle=nav_path.turn_angle
        )
