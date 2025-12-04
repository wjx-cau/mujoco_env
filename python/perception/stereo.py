"""Stereo vision processing for 3D reconstruction.

Integrates RAFT-Stereo for high-precision depth estimation and disparity matching.
Supports active perception workflows for the greenhouse robot system.
"""

import numpy as np
import cv2
from typing import Tuple, Optional, Dict
import torch
import torch.nn.functional as F


class StereoVisionProcessor:
    """Process stereo image pairs for depth estimation."""
    
    def __init__(
        self,
        baseline: float = 0.12,  # 12cm stereo baseline
        focal_length: float = 800.0,  # pixels
        image_width: int = 1280,
        image_height: int = 720,
        use_raft_stereo: bool = False,
    ):
        """
        Initialize stereo vision processor.
        
        Args:
            baseline: Distance between left and right cameras (meters)
            focal_length: Camera focal length in pixels
            image_width: Image width
            image_height: Image height
            use_raft_stereo: Whether to use RAFT-Stereo (requires model weights)
        """
        self.baseline = baseline
        self.focal_length = focal_length
        self.image_width = image_width
        self.image_height = image_height
        self.use_raft_stereo = use_raft_stereo
        
        # Stereo matcher (OpenCV SGBM as fallback)
        self.stereo_matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=128,
            blockSize=5,
            P1=8 * 3 * 5 ** 2,
            P2=32 * 3 * 5 ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        
        # RAFT-Stereo model (placeholder)
        self.raft_model = None
        if use_raft_stereo:
            try:
                self.raft_model = self._load_raft_stereo()
            except Exception as e:
                print(f"Warning: Could not load RAFT-Stereo: {e}")
                print("Falling back to SGBM")
    
    def compute_disparity(
        self, 
        left_image: np.ndarray, 
        right_image: np.ndarray
    ) -> np.ndarray:
        """
        Compute disparity map from stereo pair.
        
        Args:
            left_image: Left camera image (H, W, 3)
            right_image: Right camera image (H, W, 3)
        
        Returns:
            disparity: Disparity map (H, W)
        """
        if self.use_raft_stereo and self.raft_model is not None:
            return self._compute_disparity_raft(left_image, right_image)
        else:
            return self._compute_disparity_sgbm(left_image, right_image)
    
    def _compute_disparity_sgbm(
        self, 
        left_image: np.ndarray, 
        right_image: np.ndarray
    ) -> np.ndarray:
        """Compute disparity using Semi-Global Block Matching."""
        # Convert to grayscale
        left_gray = cv2.cvtColor(left_image, cv2.COLOR_RGB2GRAY)
        right_gray = cv2.cvtColor(right_image, cv2.COLOR_RGB2GRAY)
        
        # Compute disparity
        disparity = self.stereo_matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        # Filter invalid disparities
        disparity[disparity <= 0] = 0.1
        
        return disparity
    
    def _compute_disparity_raft(
        self, 
        left_image: np.ndarray, 
        right_image: np.ndarray
    ) -> np.ndarray:
        """
        Compute disparity using RAFT-Stereo.
        
        RAFT-Stereo: High-precision stereo matching network.
        Reference: https://arxiv.org/abs/2109.07547
        """
        # Placeholder for RAFT-Stereo implementation
        # In practice, would load model weights and run inference
        
        # Convert to tensors
        left_tensor = torch.from_numpy(left_image).permute(2, 0, 1).float() / 255.0
        right_tensor = torch.from_numpy(right_image).permute(2, 0, 1).float() / 255.0
        
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        left_tensor = (left_tensor - mean) / std
        right_tensor = (right_tensor - mean) / std
        
        # Add batch dimension
        left_tensor = left_tensor.unsqueeze(0)
        right_tensor = right_tensor.unsqueeze(0)
        
        # Run RAFT-Stereo (placeholder)
        with torch.no_grad():
            # disparity_predictions = self.raft_model(left_tensor, right_tensor)
            # disparity = disparity_predictions[-1].squeeze().cpu().numpy()
            # For now, fall back to SGBM
            disparity = self._compute_disparity_sgbm(left_image, right_image)
        
        return disparity
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        """
        Convert disparity map to depth map.
        
        Args:
            disparity: Disparity map (H, W)
        
        Returns:
            depth: Depth map in meters (H, W)
        """
        # Avoid division by zero
        disparity = np.maximum(disparity, 0.1)
        
        # Depth = (baseline * focal_length) / disparity
        depth = (self.baseline * self.focal_length) / disparity
        
        # Clip to reasonable range (0.1m to 10m)
        depth = np.clip(depth, 0.1, 10.0)
        
        return depth
    
    def depth_to_pointcloud(
        self, 
        depth: np.ndarray, 
        rgb_image: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Convert depth map to 3D point cloud.
        
        Args:
            depth: Depth map (H, W)
            rgb_image: Optional RGB image for coloring (H, W, 3)
        
        Returns:
            points: 3D points (N, 3)
            colors: RGB colors (N, 3) if rgb_image provided
        """
        h, w = depth.shape
        
        # Create pixel coordinate grid
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        # Camera intrinsics
        cx = w / 2.0
        cy = h / 2.0
        fx = self.focal_length
        fy = self.focal_length
        
        # Compute 3D coordinates
        z = depth
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        
        # Stack into point cloud
        points = np.stack([x, y, z], axis=-1)
        points = points.reshape(-1, 3)
        
        # Filter invalid points
        valid_mask = (points[:, 2] > 0.1) & (points[:, 2] < 10.0)
        points = points[valid_mask]
        
        colors = None
        if rgb_image is not None:
            colors = rgb_image.reshape(-1, 3)
            colors = colors[valid_mask]
        
        return points, colors
    
    def _load_raft_stereo(self):
        """Load RAFT-Stereo model (placeholder)."""
        # In practice, would load pre-trained weights
        # from torchvision or custom implementation
        print("RAFT-Stereo model loading not implemented")
        return None
    
    def compute_confidence_map(self, disparity: np.ndarray) -> np.ndarray:
        """
        Compute confidence map for disparity estimates.
        
        Args:
            disparity: Disparity map
        
        Returns:
            confidence: Confidence map (0-1)
        """
        # Simple confidence based on disparity consistency
        # In practice, would use more sophisticated methods
        confidence = np.ones_like(disparity)
        
        # Lower confidence for low/high disparities
        confidence[disparity < 5] = 0.5
        confidence[disparity > 100] = 0.5
        
        # Lower confidence at boundaries
        confidence[:10, :] = 0.3
        confidence[-10:, :] = 0.3
        confidence[:, :10] = 0.3
        confidence[:, -10:] = 0.3
        
        return confidence
