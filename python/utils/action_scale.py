"""Action scaling and mapping for robot control."""

import numpy as np
import mujoco
from typing import Dict, List


class ActionScaler:
    """Scale normalized actions to actuator control ranges."""
    
    def __init__(self, model: mujoco.MjModel):
        """Initialize action scaler with model information."""
        self.model = model
        self.n_actuators = model.nu
        
        # Get control ranges for each actuator
        self.ctrl_ranges = np.zeros((self.n_actuators, 2))
        for i in range(self.n_actuators):
            if model.actuator_ctrllimited[i]:
                self.ctrl_ranges[i] = model.actuator_ctrlrange[i]
            else:
                # If not limited, use reasonable defaults
                self.ctrl_ranges[i] = [-1.0, 1.0]
        
        # Compute scaling parameters
        self.ctrl_mean = np.mean(self.ctrl_ranges, axis=1)
        self.ctrl_scale = (self.ctrl_ranges[:, 1] - self.ctrl_ranges[:, 0]) / 2.0
        
        # Store actuator names for debugging
        self.actuator_names = []
        for i in range(self.n_actuators):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            self.actuator_names.append(name if name else f"actuator_{i}")
    
    def scale(self, action: np.ndarray) -> np.ndarray:
        """
        Scale normalized action [-1, 1] to actuator control range.
        
        Args:
            action: Normalized action in [-1, 1]
        
        Returns:
            scaled_action: Action in actuator control range
        """
        if len(action) != self.n_actuators:
            raise ValueError(
                f"Action dimension mismatch. Expected {self.n_actuators}, got {len(action)}"
            )
        
        # Clip to [-1, 1]
        action = np.clip(action, -1.0, 1.0)
        
        # Scale to control range
        scaled_action = self.ctrl_mean + action * self.ctrl_scale
        
        # Final clipping to ensure within bounds
        scaled_action = np.clip(
            scaled_action,
            self.ctrl_ranges[:, 0],
            self.ctrl_ranges[:, 1]
        )
        
        return scaled_action
    
    def unscale(self, scaled_action: np.ndarray) -> np.ndarray:
        """
        Unscale action from actuator range to normalized [-1, 1].
        
        Args:
            scaled_action: Action in actuator control range
        
        Returns:
            action: Normalized action in [-1, 1]
        """
        action = (scaled_action - self.ctrl_mean) / self.ctrl_scale
        return np.clip(action, -1.0, 1.0)
    
    def get_action_dict(self, action: np.ndarray) -> Dict[str, float]:
        """
        Convert action array to named dictionary.
        
        Args:
            action: Action array
        
        Returns:
            action_dict: Dictionary mapping actuator names to values
        """
        scaled = self.scale(action)
        return {name: float(val) for name, val in zip(self.actuator_names, scaled)}
    
    def get_action_groups(self, action: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Group actions by robot component.
        
        Args:
            action: Full action array
        
        Returns:
            groups: Dictionary of action groups
        """
        groups = {
            "rail": action[0:3],      # rail, lift, rotation
            "main_arm": action[3:8],  # shoulder, elbow, 3x wrist
            "small_arm_1": action[8:13],   # 4 joints + tool
            "small_arm_2": action[13:18],  # 4 joints + tool
            "small_arm_3": action[18:23],  # 4 joints + tool
        }
        return groups
    
    def print_action_info(self, action: np.ndarray):
        """Print human-readable action information."""
        scaled = self.scale(action)
        print("\nAction breakdown:")
        print("-" * 50)
        for name, val, orig in zip(self.actuator_names, scaled, action):
            print(f"{name:20s}: {orig:+.3f} -> {val:+.3f}")
        print("-" * 50)
