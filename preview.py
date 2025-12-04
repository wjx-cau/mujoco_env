#!/usr/bin/env python
"""可视化预览温室机器人环境

运行此脚本可以：
1. 在交互式查看器中查看环境
2. 控制机器人移动
3. 查看相机视角
"""
import sys
sys.path.insert(0, 'python')

import mujoco
import mujoco.viewer
import numpy as np
from env import GreenhouseEnv
import time

def preview_with_mujoco_viewer():
    """使用MuJoCo内置查看器预览环境（推荐）"""
    print("=" * 70)
    print("温室机器人环境 - 交互式预览")
    print("=" * 70)
    print("\n操作说明:")
    print("  - 鼠标左键拖动: 旋转视角")
    print("  - 鼠标右键拖动: 平移视角")
    print("  - 鼠标滚轮: 缩放")
    print("  - 双击物体: 聚焦")
    print("  - 空格键: 暂停/继续")
    print("  - Ctrl+P: 截图")
    print("  - Esc: 退出")
    print("\n机器人将执行随机动作演示...\n")
    
    # 加载模型
    model = mujoco.MjModel.from_xml_path('base_environment.xml')
    data = mujoco.MjData(model)
    
    print(f"模型信息:")
    print(f"  - 执行器: {model.nu}")
    print(f"  - 自由度: {model.nq}")
    print(f"  - 物体: {model.nbody}")
    print(f"  - 传感器: {model.nsensor}")
    print(f"  - 摄像头: {model.ncam}")
    print("\n启动查看器...")
    
    # 在macOS上使用launch而不是launch_passive
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            # 设置相机
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -30
            viewer.cam.distance = 8
            viewer.cam.lookat[:] = [0, 0, 1.5]
            
            step = 0
            while viewer.is_running():
                step_start = time.time()
                
                # 每100步改变一次动作
                if step % 100 == 0:
                    # 生成小幅随机动作
                    ctrl = np.random.uniform(-0.1, 0.1, model.nu)
                    data.ctrl[:] = ctrl
                
                # 推进仿真
                mujoco.mj_step(model, data)
                
                # 更新查看器
                viewer.sync()
                
                # 控制帧率 (60 FPS)
                time_until_next_step = model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
                
                step += 1
                
                # 每1000步打印一次信息
                if step % 1000 == 0:
                    print(f"仿真步数: {step}, 时间: {data.time:.2f}s")
    except RuntimeError as e:
        if "mjpython" in str(e):
            print(f"\n✗ macOS需要使用mjpython运行交互式查看器")
            print("\n解决方案:")
            print("  1. 如果已安装mjpython:")
            print("     mjpython preview.py --mode viewer")
            print("\n  2. 使用matplotlib查看器 (推荐):")
            print("     python preview.py --mode gym")
            print("\n  3. 导出静态图像:")
            print("     python preview.py --mode save")
            return
        else:
            raise


def preview_with_gymnasium():
    """使用Gymnasium环境预览（包含渲染）"""
    print("=" * 70)
    print("温室机器人环境 - Gymnasium预览")
    print("=" * 70)
    print("\n使用Gymnasium环境进行渲染预览...")
    print("按Ctrl+C停止\n")
    
    # 创建环境（人类模式）
    env = GreenhouseEnv(task="disease_detection", render_mode="human")
    
    try:
        obs, info = env.reset()
        print(f"✓ 环境重置成功")
        print(f"  观察空间维度: {len(obs)}")
        
        for episode in range(3):
            print(f"\n--- Episode {episode + 1} ---")
            obs, _ = env.reset()
            done = False
            step = 0
            total_reward = 0
            
            while not done and step < 500:
                # 执行随机动作（小幅度）
                action = env.action_space.sample() * 0.05
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward
                step += 1
                
                # 渲染
                env.render()
                time.sleep(0.01)  # 控制速度
                
                if step % 100 == 0:
                    print(f"  步数: {step}, 累计奖励: {total_reward:.2f}")
            
            print(f"  完成! 总步数: {step}, 总奖励: {total_reward:.2f}")
    
    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        env.close()


def save_camera_views():
    """保存不同相机视角的图像"""
    import cv2
    
    print("=" * 70)
    print("保存相机视角图像")
    print("=" * 70)
    
    env = GreenhouseEnv(task="disease_detection", render_mode="rgb_array")
    obs, _ = env.reset()
    
    # 获取渲染图像
    frame = env.render()
    
    # 保存主视角
    cv2.imwrite('preview_main_view.png', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(f"✓ 保存主视角: preview_main_view.png")
    
    # 如果有相机观察，保存它们
    if 'rgb_left' in obs:
        cv2.imwrite('preview_camera_left.png', cv2.cvtColor(obs['rgb_left'], cv2.COLOR_RGB2BGR))
        print(f"✓ 保存左相机: preview_camera_left.png")
    
    if 'rgb_right' in obs:
        cv2.imwrite('preview_camera_right.png', cv2.cvtColor(obs['rgb_right'], cv2.COLOR_RGB2BGR))
        print(f"✓ 保存右相机: preview_camera_right.png")
    
    if 'depth' in obs:
        # 深度图归一化并保存
        depth_normalized = (obs['depth'] / obs['depth'].max() * 255).astype(np.uint8)
        cv2.imwrite('preview_depth.png', depth_normalized)
        print(f"✓ 保存深度图: preview_depth.png")
    
    env.close()
    print(f"\n所有图像已保存到当前目录")


def print_model_info():
    """打印模型详细信息"""
    print("=" * 70)
    print("模型详细信息")
    print("=" * 70)
    
    model = mujoco.MjModel.from_xml_path('base_environment.xml')
    
    print(f"\n基本信息:")
    print(f"  执行器数量: {model.nu}")
    print(f"  自由度: {model.nq}")
    print(f"  速度维度: {model.nv}")
    print(f"  物体数量: {model.nbody}")
    print(f"  关节数量: {model.njnt}")
    print(f"  传感器数量: {model.nsensor}")
    print(f"  摄像头数量: {model.ncam}")
    
    print(f"\n执行器列表:")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        ctrl_range = model.actuator_ctrlrange[i]
        print(f"  [{i:2d}] {name:20s} 控制范围: [{ctrl_range[0]:6.1f}, {ctrl_range[1]:6.1f}]")
    
    print(f"\n摄像头列表:")
    for i in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        fovy = model.cam_fovy[i]
        print(f"  [{i}] {name:20s} FOV: {fovy:.1f}°")
    
    print(f"\n关键帧:")
    for i in range(model.nkey):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i)
        print(f"  [{i}] {name}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="预览温室机器人环境")
    parser.add_argument('--mode', type=str, default='viewer',
                        choices=['viewer', 'gym', 'save', 'info'],
                        help='预览模式: viewer(交互式), gym(Gymnasium), save(保存图像), info(模型信息)')
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'viewer':
            preview_with_mujoco_viewer()
        elif args.mode == 'gym':
            preview_with_gymnasium()
        elif args.mode == 'save':
            save_camera_views()
        elif args.mode == 'info':
            print_model_info()
    except KeyboardInterrupt:
        print("\n\n✓ 预览结束")
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
