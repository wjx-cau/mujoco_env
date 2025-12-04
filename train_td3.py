"""Example training script using TD3 algorithm.

Demonstrates:
- Environment setup
- Agent initialization
- Training loop with experience collection
- Model saving and evaluation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'python'))

import numpy as np
import torch
from tqdm import tqdm

from env import GreenhouseEnv
from controller.td3 import TD3


def train(
    task: str = "disease_detection",
    total_timesteps: int = 100_000,
    batch_size: int = 256,
    start_timesteps: int = 10_000,
    eval_freq: int = 5_000,
    save_freq: int = 10_000,
    model_dir: str = "./models",
):
    """
    Train TD3 agent on greenhouse task.
    
    Args:
        task: Task to train on
        total_timesteps: Total training timesteps
        batch_size: Batch size for training
        start_timesteps: Initial random exploration steps
        eval_freq: Frequency of evaluation
        save_freq: Frequency of model saving
        model_dir: Directory to save models
    """
    # Create directories
    os.makedirs(model_dir, exist_ok=True)
    
    # Initialize environment
    print(f"Initializing environment for task: {task}")
    env = GreenhouseEnv(task=task, render_mode=None)
    eval_env = GreenhouseEnv(task=task, render_mode=None)
    
    # Get dimensions
    state_dim = 26 * 2  # qpos + qvel (simplified)
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Max action: {max_action}")
    
    # Initialize agent
    agent = TD3(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
    )
    
    # Training loop
    obs, _ = env.reset()
    state = np.concatenate([obs['qpos'], obs['qvel']])
    episode_reward = 0
    episode_timesteps = 0
    episode_num = 0
    
    print(f"\nStarting training for {total_timesteps} timesteps...")
    print(f"Random exploration for first {start_timesteps} steps")
    
    pbar = tqdm(total=total_timesteps, desc="Training")
    
    for t in range(total_timesteps):
        episode_timesteps += 1
        
        # Select action
        if t < start_timesteps:
            # Random exploration
            action = env.action_space.sample()
        else:
            # Policy action with exploration noise
            action = agent.select_action(state, add_noise=True)
        
        # Execute action
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        next_state = np.concatenate([obs['qpos'], obs['qvel']])
        
        # Store transition
        agent.replay_buffer.add(state, action, next_state, reward, done)
        
        state = next_state
        episode_reward += reward
        
        # Train agent
        if t >= start_timesteps:
            train_info = agent.train(batch_size)
            
            # Log training info
            if t % 1000 == 0:
                pbar.set_postfix({
                    'ep_reward': f'{episode_reward:.2f}',
                    'critic_loss': f'{train_info["critic1_loss"]:.4f}',
                    'q_value': f'{train_info["q_value"]:.2f}',
                })
        
        # End of episode
        if done:
            pbar.write(f"Episode {episode_num + 1}: {episode_timesteps} steps, reward: {episode_reward:.2f}")
            
            # Reset environment
            obs, _ = env.reset()
            state = np.concatenate([obs['qpos'], obs['qvel']])
            episode_reward = 0
            episode_timesteps = 0
            episode_num += 1
        
        # Evaluate
        if (t + 1) % eval_freq == 0:
            eval_reward = evaluate_policy(agent, eval_env, episodes=5)
            pbar.write(f"Evaluation at step {t + 1}: {eval_reward:.2f}")
        
        # Save model
        if (t + 1) % save_freq == 0:
            save_path = os.path.join(model_dir, f"td3_{task}_step_{t + 1}.pt")
            agent.save(save_path)
            pbar.write(f"Model saved to {save_path}")
        
        pbar.update(1)
    
    pbar.close()
    
    # Final save
    final_path = os.path.join(model_dir, f"td3_{task}_final.pt")
    agent.save(final_path)
    print(f"\nTraining completed. Final model saved to {final_path}")
    
    env.close()
    eval_env.close()


def evaluate_policy(agent: TD3, env: GreenhouseEnv, episodes: int = 10) -> float:
    """
    Evaluate policy performance.
    
    Args:
        agent: TD3 agent
        env: Environment
        episodes: Number of evaluation episodes
    
    Returns:
        avg_reward: Average episode reward
    """
    total_reward = 0
    
    for _ in range(episodes):
        obs, _ = env.reset()
        state = np.concatenate([obs['qpos'], obs['qvel']])
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, add_noise=False)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = np.concatenate([obs['qpos'], obs['qvel']])
            episode_reward += reward
        
        total_reward += episode_reward
    
    return total_reward / episodes


def demo_trained_model(model_path: str, task: str = "disease_detection", episodes: int = 3):
    """
    Demonstrate a trained model.
    
    Args:
        model_path: Path to saved model
        task: Task to demonstrate
        episodes: Number of episodes to run
    """
    print(f"Loading model from {model_path}")
    
    # Initialize environment with rendering
    env = GreenhouseEnv(task=task, render_mode="human")
    
    # Get dimensions
    state_dim = 26 * 2
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    # Initialize and load agent
    agent = TD3(state_dim=state_dim, action_dim=action_dim, max_action=max_action)
    agent.load(model_path)
    
    print(f"Running {episodes} episodes...")
    
    for episode in range(episodes):
        obs, _ = env.reset()
        state = np.concatenate([obs['qpos'], obs['qvel']])
        episode_reward = 0
        done = False
        step = 0
        
        while not done:
            action = agent.select_action(state, add_noise=False)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = np.concatenate([obs['qpos'], obs['qvel']])
            episode_reward += reward
            step += 1
            
            # Render
            env.render()
        
        print(f"Episode {episode + 1}: {step} steps, reward: {episode_reward:.2f}")
    
    env.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train TD3 agent on greenhouse tasks")
    parser.add_argument("--task", type=str, default="disease_detection",
                        choices=["disease_detection", "pruning", "spraying", "harvesting"],
                        help="Task to train on")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total training timesteps")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for training")
    parser.add_argument("--eval_freq", type=int, default=5_000,
                        help="Frequency of evaluation")
    parser.add_argument("--model_dir", type=str, default="./models",
                        help="Directory to save models")
    parser.add_argument("--demo", type=str, default=None,
                        help="Path to model to demonstrate (skips training)")
    
    args = parser.parse_args()
    
    if args.demo:
        demo_trained_model(args.demo, args.task)
    else:
        train(
            task=args.task,
            total_timesteps=args.timesteps,
            batch_size=args.batch_size,
            eval_freq=args.eval_freq,
            model_dir=args.model_dir,
        )
