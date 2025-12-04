"""Observation processing for the greenhouse environment."""

import numpy as np
import mujoco
from typing import Dict, List, Optional
import cv2


class ObservationProcessor:
    """Process and structure observations from MuJoCo simulation."""
    
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        """Initialize observation processor."""
        self.model = model
        self.data = data
        
        # Setup renderers for visual observations
        self.rgb_renderer = mujoco.Renderer(model, height=480, width=640)
        self.depth_renderer = mujoco.Renderer(model, height=480, width=640)
        
        # Cache camera IDs
        self.left_rgb_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "left_rgb")
        self.right_rgb_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "right_rgb")
        self.depth_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "depth_camera")
        
        # Cache site IDs for end effectors
        self.ee_site_ids = []
        for i in range(1, 4):
            site_name = f"small_{i}_ee"
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            self.ee_site_ids.append(site_id)
        
        # Cache camera rig body ID
        self.camera_rig_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "camera_rig")
    
    def get_observation(self, include_visual: bool = True) -> Dict[str, np.ndarray]:
        """
        Get current observation dictionary.
        
        Args:
            include_visual: Whether to include camera images
        
        Returns:
            obs: Observation dictionary
        """
        obs = {}
        
        # Proprioceptive state
        obs["qpos"] = self.data.qpos.copy().astype(np.float32)
        obs["qvel"] = self.data.qvel.copy().astype(np.float32)
        
        # End effector poses
        ee_positions = []
        ee_orientations = []
        for site_id in self.ee_site_ids:
            if site_id >= 0:
                pos = self.data.site_xpos[site_id].copy()
                # Get orientation from site's rotation matrix
                mat = self.data.site_xmat[site_id].reshape(3, 3)
                quat = self._mat_to_quat(mat)
                ee_positions.append(pos)
                ee_orientations.append(quat)
        
        obs["ee_positions"] = np.array(ee_positions, dtype=np.float32)
        obs["ee_orientations"] = np.array(ee_orientations, dtype=np.float32)
        
        # Camera pose
        if self.camera_rig_id >= 0:
            obs["camera_pos"] = self.data.xpos[self.camera_rig_id].copy().astype(np.float32)
            # Get quaternion from rotation matrix
            mat = self.data.xmat[self.camera_rig_id].reshape(3, 3)
            obs["camera_quat"] = self._mat_to_quat(mat).astype(np.float32)
        else:
            obs["camera_pos"] = np.zeros(3, dtype=np.float32)
            obs["camera_quat"] = np.array([1, 0, 0, 0], dtype=np.float32)
        
        # Visual observations
        if include_visual:
            if self.left_rgb_id >= 0:
                self.rgb_renderer.update_scene(self.data, camera=self.left_rgb_id)
                obs["rgb_left"] = self.rgb_renderer.render()
            else:
                obs["rgb_left"] = np.zeros((480, 640, 3), dtype=np.uint8)
            
            if self.right_rgb_id >= 0:
                self.rgb_renderer.update_scene(self.data, camera=self.right_rgb_id)
                obs["rgb_right"] = self.rgb_renderer.render()
            else:
                obs["rgb_right"] = np.zeros((480, 640, 3), dtype=np.uint8)
            
            if self.depth_cam_id >= 0:
                self.depth_renderer.update_scene(self.data, camera=self.depth_cam_id)
                self.depth_renderer.enable_depth_rendering()
                depth = self.depth_renderer.render()
                self.depth_renderer.disable_depth_rendering()
                obs["depth"] = depth.astype(np.float32)
            else:
                obs["depth"] = np.zeros((480, 640), dtype=np.float32)
        
        return obs
    
    def _mat_to_quat(self, mat: np.ndarray) -> np.ndarray:
        """Convert rotation matrix to quaternion."""
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, mat.flatten())
        return quat
    
    def get_joint_positions(self) -> np.ndarray:
        """Get all joint positions."""
        return self.data.qpos.copy()
    
    def get_joint_velocities(self) -> np.ndarray:
        """Get all joint velocities."""
        return self.data.qvel.copy()
    
    def get_end_effector_positions(self) -> np.ndarray:
        """Get positions of all small arm end effectors."""
        positions = []
        for site_id in self.ee_site_ids:
            if site_id >= 0:
                pos = self.data.site_xpos[site_id].copy()
                positions.append(pos)
        return np.array(positions)
    
    def get_camera_images(self) -> Dict[str, np.ndarray]:
        """Get all camera images."""
        images = {}
        
        if self.left_rgb_id >= 0:
            self.rgb_renderer.update_scene(self.data, camera=self.left_rgb_id)
            images["left_rgb"] = self.rgb_renderer.render()
        
        if self.right_rgb_id >= 0:
            self.rgb_renderer.update_scene(self.data, camera=self.right_rgb_id)
            images["right_rgb"] = self.rgb_renderer.render()
        
        if self.depth_cam_id >= 0:
            self.depth_renderer.update_scene(self.data, camera=self.depth_cam_id)
            self.depth_renderer.enable_depth_rendering()
            images["depth"] = self.depth_renderer.render()
            self.depth_renderer.disable_depth_rendering()
        
        return images
