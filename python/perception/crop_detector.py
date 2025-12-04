"""Crop and disease detection for greenhouse monitoring.

Implements computer vision algorithms for:
- Plant segmentation
- Leaf detection and localization
- Disease classification
- Tomato ripeness assessment
"""

import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class DetectedObject:
    """Container for detected object information."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    position_3d: Optional[np.ndarray] = None  # 3D position if available
    mask: Optional[np.ndarray] = None  # Segmentation mask
    attributes: Optional[Dict] = None  # Additional attributes


class CropDetector:
    """Detect and classify crops, leaves, and diseases."""
    
    def __init__(self, use_deep_learning: bool = False):
        """
        Initialize crop detector.
        
        Args:
            use_deep_learning: Whether to use deep learning models (requires weights)
        """
        self.use_deep_learning = use_deep_learning
        
        # Color ranges for simple detection (HSV)
        self.color_ranges = {
            "leaf_healthy": ([35, 40, 40], [85, 255, 255]),
            "leaf_diseased": ([20, 40, 40], [35, 255, 255]),
            "tomato_green": ([40, 50, 50], [80, 255, 255]),
            "tomato_ripe": ([0, 100, 100], [10, 255, 255]),
        }
    
    def detect_plants(
        self, 
        rgb_image: np.ndarray, 
        depth_map: Optional[np.ndarray] = None
    ) -> List[DetectedObject]:
        """
        Detect plants in the scene.
        
        Args:
            rgb_image: RGB image (H, W, 3)
            depth_map: Optional depth map (H, W)
        
        Returns:
            detections: List of detected plants
        """
        if self.use_deep_learning:
            return self._detect_plants_dl(rgb_image, depth_map)
        else:
            return self._detect_plants_traditional(rgb_image, depth_map)
    
    def _detect_plants_traditional(
        self, 
        rgb_image: np.ndarray, 
        depth_map: Optional[np.ndarray] = None
    ) -> List[DetectedObject]:
        """
        Detect plants using traditional computer vision."""
        # Convert to HSV
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        
        # Detect green regions (plants)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for i, contour in enumerate(contours):
            # Filter small contours
            area = cv2.contourArea(contour)
            if area < 500:  # Minimum area threshold
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Compute 3D position if depth available
            position_3d = None
            if depth_map is not None:
                center_x = x + w // 2
                center_y = y + h // 2
                depth = depth_map[center_y, center_x]
                position_3d = self._pixel_to_3d(center_x, center_y, depth)
            
            detection = DetectedObject(
                class_name="plant",
                confidence=0.9,
                bbox=(x, y, w, h),
                position_3d=position_3d,
                mask=mask[y:y+h, x:x+w],
            )
            detections.append(detection)
        
        return detections
    
    def detect_diseases(
        self, 
        rgb_image: np.ndarray, 
        depth_map: Optional[np.ndarray] = None
    ) -> List[DetectedObject]:
        """
        Detect diseased leaves.
        
        Args:
            rgb_image: RGB image
            depth_map: Optional depth map
        
        Returns:
            detections: List of diseased regions
        """
        # Convert to HSV
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        
        # Detect yellowish/brownish regions (diseased)
        lower_range, upper_range = self.color_ranges["leaf_diseased"]
        mask = cv2.inRange(hsv, np.array(lower_range), np.array(upper_range))
        
        # Clean up
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:  # Smaller threshold for disease spots
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            
            # Get 3D position
            position_3d = None
            if depth_map is not None:
                center_x = x + w // 2
                center_y = y + h // 2
                if 0 <= center_y < depth_map.shape[0] and 0 <= center_x < depth_map.shape[1]:
                    depth = depth_map[center_y, center_x]
                    position_3d = self._pixel_to_3d(center_x, center_y, depth)
            
            detection = DetectedObject(
                class_name="disease",
                confidence=0.8,
                bbox=(x, y, w, h),
                position_3d=position_3d,
                attributes={"severity": self._estimate_severity(area)},
            )
            detections.append(detection)
        
        return detections
    
    def detect_tomatoes(
        self, 
        rgb_image: np.ndarray, 
        depth_map: Optional[np.ndarray] = None
    ) -> List[DetectedObject]:
        """
        Detect tomatoes and assess ripeness.
        
        Args:
            rgb_image: RGB image
            depth_map: Optional depth map
        
        Returns:
            detections: List of detected tomatoes
        """
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        
        detections = []
        
        # Detect ripe tomatoes (red)
        for tomato_type in ["tomato_ripe", "tomato_green"]:
            lower_range, upper_range = self.color_ranges[tomato_type]
            mask = cv2.inRange(hsv, np.array(lower_range), np.array(upper_range))
            
            # Clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 200:  # Minimum tomato size
                    continue
                
                # Check circularity (tomatoes are round)
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                circularity = 4 * np.pi * area / (perimeter ** 2)
                if circularity < 0.6:  # Not round enough
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # Get 3D position
                position_3d = None
                if depth_map is not None:
                    center_x = x + w // 2
                    center_y = y + h // 2
                    if 0 <= center_y < depth_map.shape[0] and 0 <= center_x < depth_map.shape[1]:
                        depth = depth_map[center_y, center_x]
                        position_3d = self._pixel_to_3d(center_x, center_y, depth)
                
                detection = DetectedObject(
                    class_name=tomato_type,
                    confidence=0.85,
                    bbox=(x, y, w, h),
                    position_3d=position_3d,
                    attributes={
                        "size": area,
                        "ripeness": 1.0 if tomato_type == "tomato_ripe" else 0.3,
                    },
                )
                detections.append(detection)
        
        return detections
    
    def _pixel_to_3d(self, u: int, v: int, depth: float) -> np.ndarray:
        """
        Convert pixel coordinates to 3D position.
        
        Args:
            u: Pixel x-coordinate
            v: Pixel y-coordinate
            depth: Depth value
        
        Returns:
            position: 3D position (3,)
        """
        # Assume standard camera parameters
        fx = fy = 800.0  # focal length
        cx = 640.0  # principal point x
        cy = 360.0  # principal point y
        
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth
        
        return np.array([x, y, z])
    
    def _estimate_severity(self, area: float) -> float:
        """
        Estimate disease severity from affected area.
        
        Args:
            area: Affected area in pixels
        
        Returns:
            severity: Severity score (0-1)
        """
        # Simple heuristic: larger area = more severe
        max_area = 5000.0
        severity = min(area / max_area, 1.0)
        return severity
    
    def _detect_plants_dl(self, rgb_image: np.ndarray, depth_map: Optional[np.ndarray]) -> List[DetectedObject]:
        """Placeholder for deep learning-based detection."""
        # Would use models like Mask R-CNN, YOLO, or specialized plant detection networks
        print("Deep learning detection not implemented")
        return self._detect_plants_traditional(rgb_image, depth_map)
