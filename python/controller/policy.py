"""Policy network architectures for TD3.

Defines actor (policy) and critic (Q-function) networks
for continuous control tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Actor(nn.Module):
    """Actor network (policy)."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        hidden_sizes: tuple = (400, 300),
    ):
        """
        Initialize actor network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_action: Maximum action value
            hidden_sizes: Hidden layer sizes
        """
        super().__init__()
        
        self.max_action = max_action
        
        # Build network layers
        layers = []
        prev_size = state_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        self.feature_extractor = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_size, action_dim)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: Input state (B, state_dim)
        
        Returns:
            action: Output action (B, action_dim)
        """
        x = self.feature_extractor(state)
        action = torch.tanh(self.output_layer(x)) * self.max_action
        return action


class Critic(nn.Module):
    """Critic network (Q-function)."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: tuple = (400, 300),
    ):
        """
        Initialize critic network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_sizes: Hidden layer sizes
        """
        super().__init__()
        
        # Build network layers
        layers = []
        prev_size = state_dim + action_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        self.feature_extractor = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_size, 1)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: Input state (B, state_dim)
            action: Input action (B, action_dim)
        
        Returns:
            q_value: Q-value (B, 1)
        """
        x = torch.cat([state, action], dim=1)
        x = self.feature_extractor(x)
        q_value = self.output_layer(x)
        return q_value


class HierarchicalActor(nn.Module):
    """Hierarchical actor with high-level and low-level policies.
    
    Designed for integration with VLM (Qwen-VL) for high-level planning.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        latent_dim: int = 64,
        use_vlm_features: bool = False,
    ):
        """
        Initialize hierarchical actor.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_action: Maximum action value
            latent_dim: Dimension of latent action representation
            use_vlm_features: Whether to incorporate VLM features
        """
        super().__init__()
        
        self.max_action = max_action
        self.latent_dim = latent_dim
        self.use_vlm_features = use_vlm_features
        
        # High-level policy (outputs latent actions/goals)
        self.high_level_net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        
        # Low-level policy (outputs motor commands conditioned on latent)
        self.low_level_net = nn.Sequential(
            nn.Linear(state_dim + latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )
    
    def forward(
        self, 
        state: torch.Tensor, 
        vlm_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: Input state
            vlm_features: Optional VLM features for high-level planning
        
        Returns:
            action: Output action
        """
        # High-level policy
        if self.use_vlm_features and vlm_features is not None:
            # Incorporate VLM features into high-level reasoning
            high_level_input = torch.cat([state, vlm_features], dim=1)
            latent = self.high_level_net(high_level_input)
        else:
            latent = self.high_level_net(state)
        
        # Low-level policy
        low_level_input = torch.cat([state, latent], dim=1)
        action = self.low_level_net(low_level_input) * self.max_action
        
        return action


class MultiArmActor(nn.Module):
    """Multi-arm actor with separate heads for different arms.
    
    Designed for the greenhouse robot with 1 main arm + 3 small arms.
    """
    
    def __init__(
        self,
        state_dim: int,
        rail_action_dim: int = 3,
        main_arm_action_dim: int = 5,
        small_arm_action_dim: int = 6,
        num_small_arms: int = 3,
        max_action: float = 1.0,
    ):
        """
        Initialize multi-arm actor.
        
        Args:
            state_dim: Dimension of state space
            rail_action_dim: Rail platform actions
            main_arm_action_dim: Main arm actions
            small_arm_action_dim: Small arm actions (per arm)
            num_small_arms: Number of small arms
            max_action: Maximum action value
        """
        super().__init__()
        
        self.max_action = max_action
        self.rail_action_dim = rail_action_dim
        self.main_arm_action_dim = main_arm_action_dim
        self.small_arm_action_dim = small_arm_action_dim
        self.num_small_arms = num_small_arms
        
        # Shared feature extractor
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        
        # Separate heads for different components
        self.rail_head = nn.Linear(256, rail_action_dim)
        self.main_arm_head = nn.Linear(256, main_arm_action_dim)
        self.small_arm_heads = nn.ModuleList([
            nn.Linear(256, small_arm_action_dim) for _ in range(num_small_arms)
        ])
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: Input state
        
        Returns:
            action: Concatenated actions for all components
        """
        # Shared features
        features = self.shared_net(state)
        
        # Component-specific actions
        rail_action = torch.tanh(self.rail_head(features))
        main_arm_action = torch.tanh(self.main_arm_head(features))
        small_arm_actions = [torch.tanh(head(features)) for head in self.small_arm_heads]
        
        # Concatenate all actions
        action = torch.cat([rail_action, main_arm_action] + small_arm_actions, dim=1)
        action = action * self.max_action
        
        return action
