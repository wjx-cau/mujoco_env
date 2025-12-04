"""Test script for greenhouse environment.

Validates:
- Environment initialization
- Action/observation spaces
- Step and reset functionality
- Rendering
- Reward computation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'python'))

import numpy as np
from env import GreenhouseEnv


def test_environment_creation():
    """Test environment can be created."""
    print("=" * 60)
    print("TEST: Environment Creation")
    print("=" * 60)
    
    try:
        env = GreenhouseEnv(task="disease_detection", render_mode=None)
        print("✓ Environment created successfully")
        print(f"  Number of actuators: {env.model.nu}")
        print(f"  Number of DOF: {env.model.nq}")
        print(f"  Number of sensors: {env.model.nsensor}")
        print(f"  Number of bodies: {env.model.nbody}")
        return env
    except Exception as e:
        print(f"✗ Failed to create environment: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_action_observation_spaces(env):
    """Test action and observation spaces."""
    print("\n" + "=" * 60)
    print("TEST: Action and Observation Spaces")
    print("=" * 60)
    
    try:
        action_space = env.action_space
        observation_space = env.observation_space
        
        print("✓ Spaces defined successfully")
        print(f"  Action space: {action_space}")
        print(f"  Action space shape: {action_space.shape}")
        print(f"  Observation space: {observation_space}")
        
        # Sample action
        action = action_space.sample()
        print(f"\n  Sample action shape: {action.shape}")
        print(f"  Sample action: {action[:10]}...")
        
        return True
    except Exception as e:
        print(f"✗ Failed to test spaces: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reset(env):
    """Test environment reset."""
    print("\n" + "=" * 60)
    print("TEST: Environment Reset")
    print("=" * 60)
    
    try:
        obs, info = env.reset()
        print("✓ Environment reset successfully")
        print(f"  Observation keys: {obs.keys()}")
        print(f"  qpos shape: {obs['qpos'].shape}")
        print(f"  qvel shape: {obs['qvel'].shape}")
        print(f"  ee_positions shape: {obs['ee_positions'].shape}")
        print(f"  Info keys: {info.keys()}")
        
        return obs
    except Exception as e:
        print(f"✗ Failed to reset: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_step(env):
    """Test environment step."""
    print("\n" + "=" * 60)
    print("TEST: Environment Step")
    print("=" * 60)
    
    try:
        # Reset first
        obs, _ = env.reset()
        
        # Take a random action
        action = env.action_space.sample() * 0.1  # Small action
        obs, reward, terminated, truncated, info = env.step(action)
        
        print("✓ Step executed successfully")
        print(f"  Reward: {reward:.4f}")
        print(f"  Terminated: {terminated}")
        print(f"  Truncated: {truncated}")
        print(f"  Info keys: {info.keys()}")
        
        return True
    except Exception as e:
        print(f"✗ Failed to step: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multiple_steps(env, num_steps=10):
    """Test multiple environment steps."""
    print("\n" + "=" * 60)
    print(f"TEST: Multiple Steps ({num_steps} steps)")
    print("=" * 60)
    
    try:
        obs, _ = env.reset()
        
        total_reward = 0
        for step in range(num_steps):
            action = env.action_space.sample() * 0.05  # Very small random actions
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                print(f"  Episode ended at step {step + 1}")
                break
        
        print("✓ Multiple steps executed successfully")
        print(f"  Total steps: {step + 1}")
        print(f"  Total reward: {total_reward:.4f}")
        print(f"  Average reward: {total_reward / (step + 1):.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Failed multiple steps: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_different_tasks(tasks=["disease_detection", "pruning", "spraying", "harvesting"]):
    """Test different task modes."""
    print("\n" + "=" * 60)
    print("TEST: Different Task Modes")
    print("=" * 60)
    
    for task in tasks:
        try:
            env = GreenhouseEnv(task=task, render_mode=None)
            obs, _ = env.reset()
            action = env.action_space.sample() * 0.05
            obs, reward, terminated, truncated, info = env.step(action)
            env.close()
            
            print(f"✓ Task '{task}': OK (reward={reward:.4f})")
        except Exception as e:
            print(f"✗ Task '{task}': FAILED - {e}")
    
    return True


def test_rendering():
    """Test rendering functionality."""
    print("\n" + "=" * 60)
    print("TEST: Rendering")
    print("=" * 60)
    
    try:
        # Test rgb_array rendering
        env = GreenhouseEnv(task="disease_detection", render_mode="rgb_array")
        obs, _ = env.reset()
        
        frame = env.render()
        print(f"✓ RGB array rendering: OK (shape={frame.shape})")
        
        env.close()
        return True
    except Exception as e:
        print(f"✗ Rendering failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 80)
    print(" GREENHOUSE ENVIRONMENT TEST SUITE")
    print("=" * 80)
    
    # Test 1: Create environment
    env = test_environment_creation()
    if env is None:
        print("\n✗ Critical failure: Could not create environment")
        return
    
    # Test 2: Action/observation spaces
    test_action_observation_spaces(env)
    
    # Test 3: Reset
    test_reset(env)
    
    # Test 4: Single step
    test_step(env)
    
    # Test 5: Multiple steps
    test_multiple_steps(env, num_steps=10)
    
    # Close main test environment
    env.close()
    
    # Test 6: Different tasks
    test_different_tasks()
    
    # Test 7: Rendering
    test_rendering()
    
    print("\n" + "=" * 80)
    print(" TEST SUITE COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
