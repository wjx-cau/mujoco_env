"""Twin Delayed DDPG (TD3) algorithm for continuous control.

Implements TD3: https://arxiv.org/abs/1802.09477
Key features:
- Twin Q-networks to mitigate overestimation
- Delayed policy updates
- Target policy smoothing
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import copy

from .policy import Actor, Critic
from .replay_buffer import ReplayBuffer


class TD3:
    """Twin Delayed DDPG agent."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float = 1.0,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_freq: int = 2,
        buffer_size: int = 1_000_000,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize TD3 agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_action: Maximum action value (for scaling)
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            gamma: Discount factor
            tau: Soft target update rate
            policy_noise: Noise added to target policy
            noise_clip: Noise clipping range
            policy_freq: Frequency of delayed policy updates
            buffer_size: Replay buffer capacity
            device: Device for computation
        """
        self.device = device
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        
        # Actor networks
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        # Twin critic networks
        self.critic1 = Critic(state_dim, action_dim).to(device)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=critic_lr)
        
        self.critic2 = Critic(state_dim, action_dim).to(device)
        self.critic2_target = copy.deepcopy(self.critic2)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=critic_lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, max_size=buffer_size)
        
        # Training statistics
        self.total_it = 0
    
    def select_action(self, state: np.ndarray, add_noise: bool = False) -> np.ndarray:
        """
        Select action from policy.
        
        Args:
            state: Current state
            add_noise: Whether to add exploration noise
        
        Returns:
            action: Selected action
        """
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state_tensor).cpu().data.numpy().flatten()
        
        if add_noise:
            noise = np.random.normal(0, self.max_action * 0.1, size=action.shape)
            action = np.clip(action + noise, -self.max_action, self.max_action)
        
        return action
    
    def train(self, batch_size: int = 256) -> Dict[str, float]:
        """
        Train the agent for one step.
        
        Args:
            batch_size: Batch size for training
        
        Returns:
            info: Training statistics
        """
        self.total_it += 1
        
        # Sample batch from replay buffer
        state, action, next_state, reward, not_done = self.replay_buffer.sample(batch_size)
        
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        not_done = torch.FloatTensor(not_done).to(self.device)
        
        # Compute target Q-value
        with torch.no_grad():
            # Select next action from target policy
            next_action = self.actor_target(next_state)
            
            # Add noise for target policy smoothing
            noise = (torch.randn_like(next_action) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_action = (next_action + noise).clamp(-self.max_action, self.max_action)
            
            # Compute target Q-values (take minimum to mitigate overestimation)
            target_q1 = self.critic1_target(next_state, next_action)
            target_q2 = self.critic2_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + not_done * self.gamma * target_q
        
        # Update critics
        current_q1 = self.critic1(state, action)
        current_q2 = self.critic2(state, action)
        
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Delayed policy update
        actor_loss = None
        if self.total_it % self.policy_freq == 0:
            # Compute actor loss
            actor_loss = -self.critic1(state, self.actor(state)).mean()
            
            # Update actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # Soft update target networks
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)
        
        # Return training info
        info = {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "q_value": current_q1.mean().item(),
        }
        if actor_loss is not None:
            info["actor_loss"] = actor_loss.item()
        
        return info
    
    def _soft_update(self, source: torch.nn.Module, target: torch.nn.Module):
        """
        Soft update target network.
        
        Args:
            source: Source network
            target: Target network
        """
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(self.tau * source_param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filepath: str):
        """Save agent to file."""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "total_it": self.total_it,
        }, filepath)
    
    def load(self, filepath: str):
        """Load agent from file."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic1.load_state_dict(checkpoint["critic1"])
        self.critic2.load_state_dict(checkpoint["critic2"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic1_optimizer.load_state_dict(checkpoint["critic1_optimizer"])
        self.critic2_optimizer.load_state_dict(checkpoint["critic2_optimizer"])
        self.total_it = checkpoint["total_it"]
        
        # Update target networks
        self.actor_target = copy.deepcopy(self.actor)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)
