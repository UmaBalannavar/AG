#!/usr/bin/env python3

import numpy as np
import cv2
from dataclasses import dataclass
from typing import List, Tuple, Optional
from vision.detector import Detection

@dataclass
class NavigationPath:
    waypoints: List[Tuple[int, int]]
    direction: str
    confidence: float
    instruction: str
    distance: float
    turn_angle: float = 0.0
    obstacle_info: List[str] = None

class SmartNavigation:
    def __init__(self, frame_width: int, frame_height: int):
        self.frame_w = frame_width
        self.frame_h = frame_height
        
        # Navigation zones
        self.near_zone = self.frame_h * 0.6  # Bottom 60% is near
        self.collision_zone = self.frame_h * 0.8  # Bottom 80% is collision zone
        
        # Path planning parameters
        self.path_resolution = 20  # Grid resolution for path planning
        self.safety_margin = 50  # Pixels to keep from obstacles
        self.max_turn_angle = 45  # Maximum turn angle in degrees
        
        # Object importance weights
        self.danger_weights = {
            'person': 3.0, 'car': 4.0, 'bus': 4.0, 'truck': 4.0,
            'motorcycle': 3.5, 'bicycle': 2.5, 'dog': 2.0, 'cat': 1.5,
            'stairs': 3.0, 'pothole': 2.5, 'chair': 1.5, 'table': 1.5
        }
        
        # Path history for smoothing
        self.recent_paths = []
        self.max_history = 3
    
    def _create_occupancy_grid(self, detections: List[Detection]) -> np.ndarray:
        """Create occupancy grid for path planning"""
        grid_h = self.frame_h // self.path_resolution
        grid_w = self.frame_w // self.path_resolution
        grid = np.zeros((grid_h, grid_w), dtype=np.float32)
        
        for detection in detections:
            # Convert detection to grid coordinates
            x1 = detection.x1 // self.path_resolution
            y1 = detection.y1 // self.path_resolution
            x2 = detection.x2 // self.path_resolution
            y2 = detection.y2 // self.path_resolution
            
            # Clamp to grid bounds
            x1 = max(0, min(grid_w - 1, x1))
            y1 = max(0, min(grid_h - 1, y1))
            x2 = max(0, min(grid_w - 1, x2))
            y2 = max(0, min(grid_h - 1, y2))
            
            # Get danger weight for this object
            weight = self.danger_weights.get(detection.label, 1.0)
            
            # Add distance-based weighting
            distance_factor = 1.0
            if detection.y2 > self.near_zone:
                distance_factor = 2.0  # Higher weight for near objects
            if detection.y2 > self.collision_zone:
                distance_factor = 3.0  # Even higher for collision zone
            
            # Mark occupied cells with weight
            grid[y1:y2+1, x1:x2+1] = weight * distance_factor
        
        # Add safety margin around obstacles
        from scipy.ndimage import binary_dilation
        obstacle_mask = grid > 0
        dilated = binary_dilation(obstacle_mask, iterations=2)
        grid[dilated & ~obstacle_mask] = 0.5  # Safety margin
        
        return grid
    
    def _find_safe_path(self, occupancy_grid: np.ndarray) -> List[Tuple[int, int]]:
        """Find safest path through the occupancy grid"""
        grid_h, grid_w = occupancy_grid.shape
        
        # Start from bottom center
        start_y = grid_h - 1
        start_x = grid_w // 2
        
        # Goal is to move upward (decrease y)
        goal_y = 0
        
        # A* pathfinding with cost = danger_weight + distance
        path = []
        current_x, current_y = start_x, start_y
        
        for _ in range(grid_h):  # Maximum steps to reach top
            if current_y <= goal_y:
                break
            
            # Check possible moves (up, up-left, up-right)
            moves = [
                (0, -1, "forward"),
                (-1, -1, "left"), 
                (1, -1, "right")
            ]
            
            best_move = None
            best_cost = float('inf')
            
            for dx, dy, direction in moves:
                new_x = current_x + dx
                new_y = current_y + dy
                
                # Check bounds
                if 0 <= new_x < grid_w and 0 <= new_y < grid_h:
                    # Cost is occupancy value + preference for center
                    cost = occupancy_grid[new_y, new_x]
                    
                    # Add small penalty for moving away from center
                    center_distance = abs(new_x - grid_w // 2) / (grid_w // 2)
                    cost += center_distance * 0.3
                    
                    if cost < best_cost:
                        best_cost = cost
                        best_move = (new_x, new_y, direction)
            
            if best_move:
                current_x, current_y, direction = best_move
                # Convert back to pixel coordinates
                pixel_x = current_x * self.path_resolution + self.path_resolution // 2
                pixel_y = current_y * self.path_resolution + self.path_resolution // 2
                path.append((pixel_x, pixel_y))
            else:
                break
        
        return path
    
    def _analyze_path(self, path: List[Tuple[int, int]], detections: List[Detection]) -> Tuple[str, float, List[str]]:
        """Analyze path and generate navigation instruction"""
        if not path:
            return "Stop and reassess. No safe path found.", 0.0, ["Blocked path"]
        
        if len(path) < 2:
            return "Path unclear. Proceed with caution.", 0.3, []
        
        # Calculate overall direction
        start = path[0]
        end = path[-1]
        
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        
        # Calculate turn angle
        if abs(dx) < 20:  # Centered
            direction = "forward"
            instruction = "Continue straight ahead"
            turn_angle = 0.0
        elif dx < 0:  # Turn left
            direction = "left"
            strength = "slightly" if abs(dx) < 100 else "significantly"
            instruction = f"Turn {strength} left"
            turn_angle = -min(45, abs(dx) / 5)
        else:  # Turn right
            direction = "right"
            strength = "slightly" if abs(dx) < 100 else "significantly"
            instruction = f"Turn {strength} right"
            turn_angle = min(45, abs(dx) / 5)
        
        # Check for nearby obstacles
        nearby_obstacles = []
        collision_zone_objects = [d for d in detections if d.y2 > self.collision_zone]
        
        for obj in collision_zone_objects:
            distance = self._estimate_distance(obj)
            if distance < 2.0:  # Within 2 meters
                nearby_obstacles.append(f"{obj.label} ({distance:.1f}m)")
        
        # Adjust instruction based on obstacles
        if nearby_obstacles:
            instruction += f". Watch for: {', '.join(nearby_obstacles[:2])}"
        
        # Calculate confidence based on path length and obstacles
        path_quality = len(path) / (self.frame_h / self.path_resolution)
        obstacle_penalty = len(collision_zone_objects) * 0.1
        confidence = max(0.2, min(0.95, path_quality - obstacle_penalty))
        
        return instruction, confidence, nearby_obstacles
    
    def _estimate_distance(self, detection: Detection) -> float:
        """Estimate distance to object"""
        height_ratio = (detection.y2 - detection.y1) / self.frame_h
        if height_ratio > 0.6:
            return 1.0  # Very close
        elif height_ratio > 0.4:
            return 2.0  # Close
        elif height_ratio > 0.2:
            return 3.5  # Medium
        else:
            return 6.0  # Far
    
    def get_navigation_guidance(self, detections: List[Detection]) -> NavigationPath:
        """Get complete navigation guidance"""
        # Create occupancy grid
        grid = self._create_occupancy_grid(detections)
        
        # Find safe path
        path = self._find_safe_path(grid)
        
        # Analyze path and generate instruction
        instruction, confidence, obstacles = self._analyze_path(path, detections)
        
        # Determine direction
        if not path:
            direction = "stop"
        elif len(path) > 1:
            dx = path[-1][0] - path[0][0]
            if abs(dx) < 20:
                direction = "forward"
            elif dx < 0:
                direction = "left"
            else:
                direction = "right"
        else:
            direction = "forward"
        
        # Calculate estimated distance
        distance = len(path) * self.path_resolution / 100  # Convert to meters (approximate)
        
        # Calculate turn angle
        turn_angle = 0.0
        if len(path) > 1:
            dx = path[-1][0] - path[0][0]
            turn_angle = max(-45, min(45, dx / 5))
        
        # Store in history for smoothing
        self.recent_paths.append((direction, confidence))
        if len(self.recent_paths) > self.max_history:
            self.recent_paths.pop(0)
        
        # Smooth direction based on history
        if len(self.recent_paths) >= 2:
            recent_directions = [d for d, _ in self.recent_paths]
            if recent_directions.count(recent_directions[-1]) >= 2:
                direction = recent_directions[-1]
        
        return NavigationPath(
            waypoints=path,
            direction=direction,
            confidence=confidence,
            instruction=instruction,
            distance=distance,
            turn_angle=turn_angle,
            obstacle_info=obstacles
        )
