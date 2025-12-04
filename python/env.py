"""
Gymnasium Environment Wrapper for Greenhouse Robot Simulation

This module provides a Gymnasium-compatible environment for training reinforcement
learning agents to control a multi-arm robotic system in a greenhouse setting.

Key Features:
- Multi-modal observations (joint states, RGB-D images, proprioception)
- Hierarchical action space (rail positioning + main arm + small arms)
- Configurable tasks (disease detection, pruning, spraying, harvesting)
- Support for multi-agent coordination
"""

import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import cv2
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from utils.xml_loader import load_mujoco_model
from utils.observation import ObservationProcessor
from utils.action_scale import ActionScaler
from reward import RewardCalculator


class GreenhouseEnv(gym.Env):
    """
    Greenhouse Robot Environment for RL training.
    
    Action Space:
        - Rail system: [rail_position, lift_height, base_rotation] (3D)
        - Main arm: [shoulder, elbow, wrist_roll, wrist_pitch, wrist_yaw] (5D)
        - Small arm 1: [j1, j2, j3, j4, tool_rotation] (5D)
        - Small arm 2: [j1, j2, j3, j4, tool_rotation] (5D)
        - Small arm 3: [j1, j2, j3, j4, tool_rotation] (5D)
        Total: 23D continuous action space
    
    Observation Space:
        - Proprioceptive: joint positions (26D) + joint velocities (26D)
        - Visual: RGB images from stereo cameras (2x1280x720x3)
        - Depth: Depth map (640x480)
        - End effector poses: 3 positions + 3 quaternions (3x7D)
        - Task-specific: target positions, disease labels, etc.
    """
    
    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 50}
    
    def __init__(
        self,
        xml_path: Optional[str] = None,
        task: str = "disease_detection",
        render_mode: Optional[str] = None,
        camera_id: int = 0,
        image_width: int = 640,
        image_height: int = 480,
        frame_skip: int = 5,
        reward_type: str = "sparse",
        max_episode_steps: int = 1000,
    ):
        """
        Initialize the greenhouse environment.
        
        Args:
            xml_path: Path to MuJoCo XML model file
            task: Task type ("disease_detection", "pruning", "spraying", "harvesting")
            render_mode: Rendering mode ("human", "rgb_array", "depth_array")
            camera_id: Camera ID for rendering (0: global_view, 1: left_rgb, 2: right_rgb)
            image_width: Width of rendered images
            image_height: Height of rendered images
            frame_skip: Number of simulation steps per environment step
            reward_type: Reward function type ("sparse", "dense", "shaped")
            max_episode_steps: Maximum steps per episode
        """
        super().__init__()
        
        # Configuration
        self.task = task
        self.render_mode = render_mode
        self.camera_id = camera_id
        self.image_width = image_width
        self.image_height = image_height
        self.frame_skip = frame_skip
        self.reward_type = reward_type
        self.max_episode_steps = max_episode_steps
        
        # Load MuJoCo model
        if xml_path is None:
            xml_path = Path(__file__).parent.parent / "base_environment.xml"
        
        self.model = load_mujoco_model(str(xml_path))
        self.data = mujoco.MjData(self.model)
        
        # Initialize utilities
        self.obs_processor = ObservationProcessor(self.model, self.data)
        self.action_scaler = ActionScaler(self.model)
        self.reward_calculator = RewardCalculator(task=task, reward_type=reward_type)
        
        # Define action space (use model's actual actuator count)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),  # Use actual number of actuators
            dtype=np.float32
        )
        
        # Define observation space
        self._setup_observation_space()
        
        # Episode tracking
        self.current_step = 0
        self.episode_reward = 0.0
        
        # Viewer for rendering
        self.viewer = None
        
        # Camera rendering
        self.renderer = mujoco.Renderer(self.model, self.image_height, self.image_width)
        
    def _setup_observation_space(self):
        """Setup the observation space based on task requirements."""
        obs_dict = {
            # Proprioceptive state
            "qpos": spaces.Box(-np.inf, np.inf, shape=(self.model.nq,), dtype=np.float32),
            "qvel": spaces.Box(-np.inf, np.inf, shape=(self.model.nv,), dtype=np.float32),
            
            # End effector positions (3 small arms)
            "ee_positions": spaces.Box(-np.inf, np.inf, shape=(3, 3), dtype=np.float32),
            "ee_orientations": spaces.Box(-np.inf, np.inf, shape=(3, 4), dtype=np.float32),
            
            # Camera pose
            "camera_pos": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            "camera_quat": spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32),
        }
        
        # Add visual observations if needed
        if self.task in ["disease_detection", "pruning", "harvesting"]:
            obs_dict["rgb_left"] = spaces.Box(
                0, 255, shape=(480, 640, 3), dtype=np.uint8
            )
            obs_dict["rgb_right"] = spaces.Box(
                0, 255, shape=(480, 640, 3), dtype=np.uint8
            )
            obs_dict["depth"] = spaces.Box(
                0, 10, shape=(480, 640), dtype=np.float32
            )
        
        # Add task-specific observations
        if self.task == "disease_detection":
            obs_dict["target_plant_id"] = spaces.Box(0, 10, shape=(1,), dtype=np.int32)
        elif self.task == "pruning":
            obs_dict["target_leaf_pos"] = spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32)
        elif self.task == "spraying":
            obs_dict["disease_positions"] = spaces.Box(-np.inf, np.inf, shape=(10, 3), dtype=np.float32)
        elif self.task == "harvesting":
            obs_dict["ripe_tomato_positions"] = spaces.Box(-np.inf, np.inf, shape=(10, 3), dtype=np.float32)
        
        self.observation_space = spaces.Dict(obs_dict)
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Returns:
            observation: Initial observation
            info: Additional information
        """
        super().reset(seed=seed)
        
        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        
        # Set to home or ready position
        if options and "initial_qpos" in options:
            self.data.qpos[:] = options["initial_qpos"]
        else:
            # Use "home" keyframe
            key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
            if key_id >= 0:
                self.data.qpos[:] = self.model.key_qpos[key_id]
        
        # Forward simulation to settle
        mujoco.mj_forward(self.model, self.data)
        
        # Reset episode tracking
        self.current_step = 0
        self.episode_reward = 0.0
        
        # Reset reward calculator
        self.reward_calculator.reset()
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to execute (26D continuous)
        
        Returns:
            observation: Current observation
            reward: Reward for this step
            terminated: Whether episode ended due to task completion
            truncated: Whether episode ended due to time limit
            info: Additional information
        """
        # Scale and apply action
        scaled_action = self.action_scaler.scale(action)
        self.data.ctrl[:] = scaled_action
        
        # Step simulation
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        
        # Get observation
        observation = self._get_observation()
        
        # Calculate reward
        reward = self.reward_calculator.compute_reward(self.model, self.data, action)
        self.episode_reward += reward
        
        # Check termination conditions
        terminated = self._check_terminated()
        truncated = self.current_step >= self.max_episode_steps
        
        # Update step counter
        self.current_step += 1
        
        # Get info
        info = self._get_info()
        info["episode_reward"] = self.episode_reward
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Get current observation from the environment."""
        return self.obs_processor.get_observation(
            include_visual=(self.task in ["disease_detection", "pruning", "harvesting"])
        )
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about current state."""
        info = {
            "step": self.current_step,
            "time": self.data.time,
        }
        
        # Add task-specific info
        if self.task == "disease_detection":
            info["detected_diseases"] = self.reward_calculator.detected_diseases
        elif self.task == "pruning":
            info["pruned_leaves"] = self.reward_calculator.pruned_count
        elif self.task == "spraying":
            info["sprayed_area"] = self.reward_calculator.sprayed_area
        elif self.task == "harvesting":
            info["harvested_tomatoes"] = self.reward_calculator.harvested_count
        
        return info
    
    def _check_terminated(self) -> bool:
        """Check if episode should terminate."""
        # Check for collisions with critical components
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            geom2_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            
            # Check for self-collision or collision with greenhouse structure
            if "arm" in geom1_name and "wall" in geom2_name:
                return True
            if "arm" in geom2_name and "wall" in geom1_name:
                return True
        
        # Task-specific termination
        if self.task == "disease_detection":
            return self.reward_calculator.all_diseases_detected()
        elif self.task == "pruning":
            return self.reward_calculator.all_leaves_pruned()
        elif self.task == "harvesting":
            return self.reward_calculator.all_tomatoes_harvested()
        
        return False
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()
            
        elif self.render_mode == "rgb_array":
            self.renderer.update_scene(self.data, camera=self.camera_id)
            return self.renderer.render()
            
        elif self.render_mode == "depth_array":
            self.renderer.update_scene(self.data, camera=self.camera_id)
            self.renderer.enable_depth_rendering()
            depth = self.renderer.render()
            self.renderer.disable_depth_rendering()
            return depth
    
    def close(self):
        """Clean up resources."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self.renderer.close()


# Register environment with Gymnasium
gym.register(
    id="GreenhouseRobot-v0",
    entry_point="python.env:GreenhouseEnv",
    max_episode_steps=1000,
)
