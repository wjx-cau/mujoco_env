"""
Reward calculation module for different greenhouse robot tasks.

Implements reward functions for:
- Disease detection and localization
- Precision pruning of diseased leaves
- Targeted pesticide spraying
- Tomato harvesting
"""

import numpy as np
import mujoco
from typing import Dict, List, Tuple, Optional


class RewardCalculator:
    """Calculate rewards for greenhouse robot tasks."""
    
    def __init__(self, task: str = "disease_detection", reward_type: str = "sparse"):
        """
        Initialize reward calculator.
        
        Args:
            task: Task type ("disease_detection", "pruning", "spraying", "harvesting")
            reward_type: Reward structure ("sparse", "dense", "shaped")
        """
        self.task = task
        self.reward_type = reward_type
        
        # Task-specific state tracking
        self.detected_diseases = []
        self.pruned_count = 0
        self.sprayed_area = 0.0
        self.harvested_count = 0
        
        # Previous state for shaped rewards
        self.prev_distance_to_target = None
        self.prev_ee_positions = None
        
        # Penalty weights
        self.collision_penalty = -10.0
        self.time_penalty = -0.01
        self.energy_penalty_weight = -0.001
    
    def reset(self):
        """Reset task-specific tracking."""
        self.detected_diseases = []
        self.pruned_count = 0
        self.sprayed_area = 0.0
        self.harvested_count = 0
        self.prev_distance_to_target = None
        self.prev_ee_positions = None
    
    def compute_reward(
        self, 
        model: mujoco.MjModel, 
        data: mujoco.MjData, 
        action: np.ndarray
    ) -> float:
        """
        Compute reward for current step.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            action: Action taken
        
        Returns:
            reward: Scalar reward value
        """
        reward = 0.0
        
        # Time penalty (encourages efficiency)
        reward += self.time_penalty
        
        # Energy penalty (encourages smooth motions)
        energy_cost = np.sum(np.square(action))
        reward += self.energy_penalty_weight * energy_cost
        
        # Task-specific rewards
        if self.task == "disease_detection":
            reward += self._disease_detection_reward(model, data)
        elif self.task == "pruning":
            reward += self._pruning_reward(model, data)
        elif self.task == "spraying":
            reward += self._spraying_reward(model, data)
        elif self.task == "harvesting":
            reward += self._harvesting_reward(model, data)
        
        # Collision penalty
        if self._check_collision(model, data):
            reward += self.collision_penalty
        
        # Joint limit penalty
        reward += self._joint_limit_penalty(model, data)
        
        return reward
    
    def _disease_detection_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Reward for disease detection task."""
        reward = 0.0
        
        # Get camera position
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "left_rgb")
        camera_pos = data.cam_xpos[camera_id]
        
        # Find diseased leaves in view
        diseased_leaves = self._get_diseased_leaf_positions(model, data)
        
        if self.reward_type == "sparse":
            # Sparse reward: +1 for each newly detected disease
            for leaf_pos in diseased_leaves:
                if self._is_in_camera_view(camera_pos, leaf_pos, data):
                    leaf_id = tuple(leaf_pos)
                    if leaf_id not in self.detected_diseases:
                        self.detected_diseases.append(leaf_id)
                        reward += 1.0
        
        elif self.reward_type == "dense":
            # Dense reward: based on distance to nearest diseased leaf
            if len(diseased_leaves) > 0:
                distances = [np.linalg.norm(camera_pos - leaf) for leaf in diseased_leaves]
                min_distance = min(distances)
                reward += 1.0 / (1.0 + min_distance)  # Closer is better
        
        elif self.reward_type == "shaped":
            # Shaped reward: progress towards target
            if len(diseased_leaves) > 0:
                distances = [np.linalg.norm(camera_pos - leaf) for leaf in diseased_leaves]
                min_distance = min(distances)
                
                if self.prev_distance_to_target is not None:
                    # Reward for getting closer
                    distance_delta = self.prev_distance_to_target - min_distance
                    reward += distance_delta * 10.0
                
                self.prev_distance_to_target = min_distance
        
        return reward
    
    def _pruning_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Reward for pruning diseased leaves."""
        reward = 0.0
        
        # Get end effector positions (small arms)
        ee_positions = []
        for i in range(1, 4):
            site_name = f"small_{i}_ee"
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id >= 0:
                ee_pos = data.site_xpos[site_id].copy()
                ee_positions.append(ee_pos)
        
        # Get diseased leaf positions
        diseased_leaves = self._get_diseased_leaf_positions(model, data)
        
        if self.reward_type == "sparse":
            # Check if any end effector is close to a diseased leaf
            for ee_pos in ee_positions:
                for leaf_pos in diseased_leaves:
                    distance = np.linalg.norm(ee_pos - leaf_pos)
                    if distance < 0.05:  # Within 5cm
                        # Check if clipper is active (tool rotation at correct angle)
                        self.pruned_count += 1
                        reward += 10.0
        
        elif self.reward_type == "dense":
            # Dense reward based on proximity to target leaves
            if len(diseased_leaves) > 0:
                for ee_pos in ee_positions:
                    distances = [np.linalg.norm(ee_pos - leaf) for leaf in diseased_leaves]
                    min_distance = min(distances)
                    reward += 1.0 / (1.0 + min_distance * 10.0)
        
        elif self.reward_type == "shaped":
            # Shaped reward for progress
            if len(diseased_leaves) > 0 and len(ee_positions) > 0:
                # Find closest EE to closest diseased leaf
                min_distance = float('inf')
                for ee_pos in ee_positions:
                    for leaf_pos in diseased_leaves:
                        dist = np.linalg.norm(ee_pos - leaf_pos)
                        min_distance = min(min_distance, dist)
                
                if self.prev_distance_to_target is not None:
                    distance_delta = self.prev_distance_to_target - min_distance
                    reward += distance_delta * 50.0  # High weight for precision task
                
                self.prev_distance_to_target = min_distance
        
        return reward
    
    def _spraying_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Reward for targeted spraying of diseased areas."""
        reward = 0.0
        
        # Get end effector with sprayer
        ee_positions = []
        for i in range(1, 4):
            site_name = f"small_{i}_ee"
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id >= 0:
                ee_pos = data.site_xpos[site_id].copy()
                ee_positions.append(ee_pos)
        
        # Get diseased positions
        diseased_positions = self._get_diseased_leaf_positions(model, data)
        
        # Simulate spray coverage (cone with radius based on distance)
        spray_coverage = 0.0
        for ee_pos in ee_positions:
            for disease_pos in diseased_positions:
                distance = np.linalg.norm(ee_pos - disease_pos)
                if distance < 0.3:  # Within spray range
                    coverage = max(0, 1.0 - distance / 0.3)
                    spray_coverage += coverage
        
        if self.reward_type == "sparse":
            # Binary reward if sufficient coverage achieved
            if spray_coverage > len(diseased_positions) * 0.8:
                reward += 10.0
        else:
            # Continuous reward based on coverage
            reward += spray_coverage
        
        # Penalty for excessive spraying (environmental concern)
        # Check actuator activity - negative reward if spraying unnecessarily
        
        return reward
    
    def _harvesting_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Reward for harvesting ripe tomatoes."""
        reward = 0.0
        
        # Get gripper positions
        ee_positions = []
        for i in range(1, 4):
            site_name = f"small_{i}_ee"
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id >= 0:
                ee_pos = data.site_xpos[site_id].copy()
                ee_positions.append(ee_pos)
        
        # Get ripe tomato positions
        ripe_tomatoes = self._get_ripe_tomato_positions(model, data)
        
        if self.reward_type == "sparse":
            # Reward for successful grasp and harvest
            for ee_pos in ee_positions:
                for tomato_pos in ripe_tomatoes:
                    distance = np.linalg.norm(ee_pos - tomato_pos)
                    if distance < 0.04:  # Grasping range
                        self.harvested_count += 1
                        reward += 15.0  # High reward for successful harvest
        
        elif self.reward_type == "dense":
            # Reward based on proximity to ripe tomatoes
            if len(ripe_tomatoes) > 0:
                for ee_pos in ee_positions:
                    distances = [np.linalg.norm(ee_pos - t) for t in ripe_tomatoes]
                    min_distance = min(distances)
                    reward += 2.0 / (1.0 + min_distance * 20.0)
        
        elif self.reward_type == "shaped":
            # Shaped reward for approaching tomatoes
            if len(ripe_tomatoes) > 0 and len(ee_positions) > 0:
                min_distance = float('inf')
                for ee_pos in ee_positions:
                    for tomato_pos in ripe_tomatoes:
                        dist = np.linalg.norm(ee_pos - tomato_pos)
                        min_distance = min(min_distance, dist)
                
                if self.prev_distance_to_target is not None:
                    distance_delta = self.prev_distance_to_target - min_distance
                    reward += distance_delta * 30.0
                
                self.prev_distance_to_target = min_distance
        
        # Penalty for damaging fruit (too much force)
        reward += self._check_gentle_grasp(model, data)
        
        return reward
    
    def _get_diseased_leaf_positions(self, model: mujoco.MjModel, data: mujoco.MjData) -> List[np.ndarray]:
        """Get positions of diseased leaves in the scene."""
        diseased_positions = []
        
        # Find all geoms with "diseased" in their name
        for i in range(model.ngeom):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
            if geom_name and "leaf" in geom_name.lower():
                # Check material - diseased leaves have specific material
                mat_id = model.geom_matid[i]
                if mat_id >= 0:
                    mat_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id)
                    if mat_name == "leaf_diseased":
                        # Get geom position in world coordinates
                        body_id = model.geom_bodyid[i]
                        geom_pos = data.geom_xpos[i].copy()
                        diseased_positions.append(geom_pos)
        
        return diseased_positions
    
    def _get_ripe_tomato_positions(self, model: mujoco.MjModel, data: mujoco.MjData) -> List[np.ndarray]:
        """Get positions of ripe tomatoes in the scene."""
        ripe_positions = []
        
        for i in range(model.ngeom):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
            if geom_name and "tomato" in geom_name.lower():
                mat_id = model.geom_matid[i]
                if mat_id >= 0:
                    mat_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id)
                    if mat_name == "tomato_ripe":
                        geom_pos = data.geom_xpos[i].copy()
                        ripe_positions.append(geom_pos)
        
        return ripe_positions
    
    def _is_in_camera_view(self, camera_pos: np.ndarray, target_pos: np.ndarray, data: mujoco.MjData) -> bool:
        """Check if target is in camera field of view."""
        # Simplified: check if within reasonable distance and roughly forward
        distance = np.linalg.norm(camera_pos - target_pos)
        if distance > 2.0:  # Too far
            return False
        
        # Check if in front of camera (simplified)
        direction = target_pos - camera_pos
        # Assume camera points in positive Y direction
        if direction[1] < 0:
            return False
        
        return True
    
    def _check_collision(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """Check for undesirable collisions."""
        for i in range(data.ncon):
            contact = data.contact[i]
            geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            
            # Check for arm-to-wall collision
            if (geom1_name and geom2_name):
                if ("arm" in geom1_name and "wall" in geom2_name) or \
                   ("arm" in geom2_name and "wall" in geom1_name):
                    return True
        
        return False
    
    def _joint_limit_penalty(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Penalty for approaching joint limits."""
        penalty = 0.0
        
        for i in range(model.njnt):
            if model.jnt_limited[i]:
                qpos_idx = model.jnt_qposadr[i]
                qpos = data.qpos[qpos_idx]
                limit_low = model.jnt_range[i, 0]
                limit_high = model.jnt_range[i, 1]
                
                # Penalty if within 10% of limits
                range_size = limit_high - limit_low
                threshold = 0.1 * range_size
                
                if qpos < (limit_low + threshold):
                    penalty += -0.1 * ((limit_low + threshold - qpos) / threshold)
                elif qpos > (limit_high - threshold):
                    penalty += -0.1 * ((qpos - limit_high + threshold) / threshold)
        
        return penalty
    
    def _check_gentle_grasp(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Check if grasp force is appropriate (not too strong)."""
        penalty = 0.0
        
        # Check contact forces
        for i in range(data.ncon):
            contact = data.contact[i]
            geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            
            # If gripper is in contact with tomato
            if (geom1_name and geom2_name):
                if ("pad" in geom1_name and "tomato" in geom2_name) or \
                   ("pad" in geom2_name and "tomato" in geom1_name):
                    # Check force magnitude (simplified)
                    force = np.linalg.norm(contact.frame[:3])
                    if force > 10.0:  # Too much force
                        penalty += -0.5
        
        return penalty
    
    # Task completion checks
    def all_diseases_detected(self) -> bool:
        """Check if all diseases have been detected."""
        return len(self.detected_diseases) >= 5  # Assume 5 diseased leaves in scene
    
    def all_leaves_pruned(self) -> bool:
        """Check if all diseased leaves have been pruned."""
        return self.pruned_count >= 5
    
    def all_tomatoes_harvested(self) -> bool:
        """Check if all ripe tomatoes have been harvested."""
        return self.harvested_count >= 5  # Assume 5 ripe tomatoes
