"""Experience replay buffer for off-policy RL algorithms.

Implements:
- Standard uniform sampling replay buffer
- Prioritized experience replay (optional)
- Hindsight experience replay integration (optional)
"""

import numpy as np
from typing import Tuple, Optional


class ReplayBuffer:
    """Standard replay buffer for off-policy RL."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_size: int = 1_000_000,
    ):
        """
        Initialize replay buffer.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_size: Maximum buffer capacity
        """
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        # Pre-allocate memory
        self.state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((max_size, action_dim), dtype=np.float32)
        self.next_state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.reward = np.zeros((max_size, 1), dtype=np.float32)
        self.not_done = np.zeros((max_size, 1), dtype=np.float32)
    
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        reward: float,
        done: bool,
    ):
        """
        Add transition to buffer.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Next state
            reward: Reward received
            done: Whether episode terminated
        """
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1.0 - float(done)
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            state, action, next_state, reward, not_done
        """
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.state[ind],
            self.action[ind],
            self.next_state[ind],
            self.reward[ind],
            self.not_done[ind],
        )
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size


class PrioritizedReplayBuffer(ReplayBuffer):
    """Prioritized experience replay buffer.
    
    Reference: https://arxiv.org/abs/1511.05952
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_size: int = 1_000_000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
    ):
        """
        Initialize prioritized replay buffer.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            max_size: Maximum buffer capacity
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling correction exponent
            beta_increment: Beta increment per sampling step
        """
        super().__init__(state_dim, action_dim, max_size)
        
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.max_priority = 1.0
        
        # Priority tree (simplified: use array instead of sum tree)
        self.priorities = np.zeros(max_size, dtype=np.float32)
    
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        reward: float,
        done: bool,
    ):
        """Add transition with maximum priority."""
        super().add(state, action, next_state, reward, done)
        self.priorities[self.ptr - 1] = self.max_priority
    
    def sample(
        self, 
        batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample batch with prioritization.
        
        Returns:
            state, action, next_state, reward, not_done, indices, weights
        """
        # Compute sampling probabilities
        priorities = self.priorities[:self.size] ** self.alpha
        probabilities = priorities / priorities.sum()
        
        # Sample indices
        indices = np.random.choice(self.size, size=batch_size, p=probabilities)
        
        # Compute importance sampling weights
        weights = (self.size * probabilities[indices]) ** (-self.beta)
        weights = weights / weights.max()  # Normalize
        
        # Increment beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return (
            self.state[indices],
            self.action[indices],
            self.next_state[indices],
            self.reward[indices],
            self.not_done[indices],
            indices,
            weights.reshape(-1, 1),
        )
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities for sampled transitions.
        
        Args:
            indices: Indices of sampled transitions
            priorities: New priority values (e.g., TD errors)
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)


class HindsightReplayBuffer(ReplayBuffer):
    """Replay buffer with Hindsight Experience Replay (HER).
    
    Reference: https://arxiv.org/abs/1707.01495
    Useful for sparse reward tasks.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        goal_dim: int,
        max_size: int = 1_000_000,
        strategy: str = "future",
        k: int = 4,
    ):
        """
        Initialize HER buffer.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            goal_dim: Dimension of goal space
            max_size: Maximum buffer capacity
            strategy: HER strategy ("future", "final", "episode")
            k: Number of virtual transitions to create per real transition
        """
        super().__init__(state_dim, action_dim, max_size)
        
        self.goal_dim = goal_dim
        self.strategy = strategy
        self.k = k
        
        # Additional storage for goals and achieved goals
        self.goal = np.zeros((max_size, goal_dim), dtype=np.float32)
        self.achieved_goal = np.zeros((max_size, goal_dim), dtype=np.float32)
        self.next_achieved_goal = np.zeros((max_size, goal_dim), dtype=np.float32)
        
        # Episode tracking
        self.episode_transitions = []
    
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        reward: float,
        done: bool,
        goal: Optional[np.ndarray] = None,
        achieved_goal: Optional[np.ndarray] = None,
        next_achieved_goal: Optional[np.ndarray] = None,
    ):
        """
        Add transition and create hindsight transitions.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Next state
            reward: Reward received
            done: Whether episode terminated
            goal: Desired goal
            achieved_goal: Goal achieved in current state
            next_achieved_goal: Goal achieved in next state
        """
        # Store original transition
        super().add(state, action, next_state, reward, done)
        
        if goal is not None:
            self.goal[self.ptr - 1] = goal
            self.achieved_goal[self.ptr - 1] = achieved_goal
            self.next_achieved_goal[self.ptr - 1] = next_achieved_goal
        
        # Track episode transitions for HER
        self.episode_transitions.append(self.ptr - 1)
        
        if done:
            # Create hindsight transitions at episode end
            self._create_hindsight_transitions()
            self.episode_transitions = []
    
    def _create_hindsight_transitions(self):
        """Create hindsight experience replay transitions."""
        episode_length = len(self.episode_transitions)
        
        for t_idx in self.episode_transitions:
            # Create k virtual transitions
            for _ in range(self.k):
                # Select future achieved goal as virtual goal
                if self.strategy == "future":
                    future_idx = np.random.randint(t_idx, self.ptr)
                    virtual_goal = self.achieved_goal[future_idx]
                elif self.strategy == "final":
                    virtual_goal = self.achieved_goal[self.ptr - 1]
                else:
                    continue
                
                # Recompute reward with virtual goal
                virtual_reward = self._compute_reward(
                    self.next_achieved_goal[t_idx], virtual_goal
                )
                
                # Add virtual transition
                super().add(
                    self.state[t_idx],
                    self.action[t_idx],
                    self.next_state[t_idx],
                    virtual_reward,
                    False,  # Virtual transitions are not terminal
                )
                self.goal[self.ptr - 1] = virtual_goal
    
    def _compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> float:
        """
        Compute reward based on goal achievement.
        
        Args:
            achieved_goal: Goal achieved
            desired_goal: Desired goal
        
        Returns:
            reward: Reward value
        """
        # Simple L2 distance-based reward
        distance = np.linalg.norm(achieved_goal - desired_goal)
        return -distance if distance > 0.05 else 0.0
