#!/usr/bin/env python
"""快速验证测试"""
import sys
sys.path.insert(0, 'python')

from env import GreenhouseEnv
import numpy as np

print("=" * 60)
print("温室机器人仿真环境 - 快速验证")
print("=" * 60)

# 测试环境创建和交互
env = GreenhouseEnv(task="disease_detection", render_mode=None)
print(f"\n✓ 环境创建成功")
print(f"  执行器: {env.model.nu}")
print(f"  自由度: {env.model.nq}")

obs, info = env.reset()
print(f"\n✓ 重置成功")
print(f"  观察空间键: {list(obs.keys())}")

action = np.zeros(env.action_space.shape)
obs, reward, terminated, truncated, info = env.step(action)
print(f"\n✓ 步进成功")
print(f"  奖励: {reward:.4f}")
print(f"  终止: {terminated}")

env.close()

print("\n" + "=" * 60)
print("✓ 所有测试通过！")
print("=" * 60)
