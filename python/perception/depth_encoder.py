"""Depth encoding and feature extraction for visual policies.

Encodes depth maps and RGB-D data into compact representations
for downstream policy networks and reinforcement learning.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class DepthEncoder(nn.Module):
    """Encode depth maps into compact feature representations."""
    
    def __init__(
        self,
        input_height: int = 480,
        input_width: int = 640,
        latent_dim: int = 256,
        use_rgb: bool = True,
    ):
        """
        Initialize depth encoder.
        
        Args:
            input_height: Input image height
            input_width: Input image width
            latent_dim: Dimension of encoded features
            use_rgb: Whether to encode RGB along with depth
        """
        super().__init__()
        
        self.input_height = input_height
        self.input_width = input_width
        self.latent_dim = latent_dim
        self.use_rgb = use_rgb
        
        # Input channels: 1 (depth) or 4 (RGB + depth)
        in_channels = 4 if use_rgb else 1
        
        # Convolutional encoder
        self.encoder = nn.Sequential(
            # 480x640 -> 240x320
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            
            # 240x320 -> 120x160
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            
            # 120x160 -> 60x80
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            
            # 60x80 -> 30x40
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            
            # 30x40 -> 15x20
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
        )
        
        # Compute flattened feature size
        self.feature_size = 256 * 15 * 20
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(self.feature_size, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
        )
    
    def forward(self, depth: torch.Tensor, rgb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode depth (and optionally RGB) into latent representation.
        
        Args:
            depth: Depth map (B, 1, H, W)
            rgb: RGB image (B, 3, H, W)
        
        Returns:
            features: Encoded features (B, latent_dim)
        """
        if self.use_rgb and rgb is not None:
            # Concatenate RGB and depth
            x = torch.cat([rgb, depth], dim=1)
        else:
            x = depth
        
        # Convolutional encoding
        x = self.encoder(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected
        features = self.fc(x)
        
        return features
    
    def encode_numpy(self, depth: np.ndarray, rgb: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Encode numpy arrays (for environment integration).
        
        Args:
            depth: Depth map (H, W)
            rgb: RGB image (H, W, 3)
        
        Returns:
            features: Encoded features (latent_dim,)
        """
        # Convert to tensors
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float()
        
        if self.use_rgb and rgb is not None:
            rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        else:
            rgb_tensor = None
        
        # Encode
        with torch.no_grad():
            features = self.forward(depth_tensor, rgb_tensor)
        
        return features.squeeze().numpy()


class PointCloudEncoder(nn.Module):
    """Encode 3D point clouds using PointNet-like architecture."""
    
    def __init__(self, latent_dim: int = 256, max_points: int = 2048):
        """
        Initialize point cloud encoder.
        
        Args:
            latent_dim: Dimension of encoded features
            max_points: Maximum number of points to process
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.max_points = max_points
        
        # Shared MLP for point-wise features
        self.point_mlp = nn.Sequential(
            nn.Conv1d(3, 64, 1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, 1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 256, 1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
        )
        
        # Global features
        self.global_mlp = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
        )
    
    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Encode point cloud.
        
        Args:
            points: Point cloud (B, N, 3)
        
        Returns:
            features: Global features (B, latent_dim)
        """
        # Transpose for conv1d: (B, 3, N)
        x = points.transpose(1, 2)
        
        # Point-wise features
        x = self.point_mlp(x)
        
        # Max pooling for global features
        x = torch.max(x, dim=2)[0]
        
        # Global MLP
        features = self.global_mlp(x)
        
        return features
