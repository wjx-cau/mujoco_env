#!/usr/bin/env python3
"""
简单的matplotlib查看器 - 适用于macOS
实时显示MuJoCo仿真的摄像机视图
"""

import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import argparse

def create_simple_viewer(duration=10.0):
    """创建简单的matplotlib实时查看器"""
    print("=" * 70)
    print("温室机器人环境 - 简单查看器 (matplotlib)")
    print("=" * 70)
    print("\n加载模型...")
    
    # 加载模型
    model = mujoco.MjModel.from_xml_path('base_environment.xml')
    data = mujoco.MjData(model)
    
    print(f"\n模型信息:")
    print(f"  - 执行器: {model.nu}")
    print(f"  - 自由度: {model.nq}")
    print(f"  - 物体: {model.nbody}")
    print(f"  - 传感器: {model.nsensor}")
    print(f"  - 摄像头: {model.ncam}")
    
    # 创建渲染器
    renderer = mujoco.Renderer(model, height=480, width=640)
    
    # 设置初始状态
    mujoco.mj_resetData(model, data)
    
    # 创建图形窗口
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('温室机器人环境 - 多视角实时预览', fontsize=14, fontweight='bold')
    
    # 初始化图像
    images = []
    for ax in axes.flat:
        img = ax.imshow(np.zeros((480, 640, 3), dtype=np.uint8))
        ax.axis('off')
        images.append(img)
    
    # 设置标题
    axes[0, 0].set_title('主视角 (默认相机)', fontsize=10)
    axes[0, 1].set_title('左侧相机', fontsize=10)
    axes[1, 0].set_title('右侧相机', fontsize=10)
    axes[1, 1].set_title('俯视图', fontsize=10)
    
    plt.tight_layout()
    
    # 仿真状态
    step_count = [0]
    
    def update_frame(frame):
        """更新动画帧"""
        # 每10步更新一次控制
        if step_count[0] % 10 == 0:
            # 随机小幅度控制输入
            data.ctrl[:] = np.random.uniform(-0.05, 0.05, model.nu)
        
        # 步进仿真
        mujoco.mj_step(model, data)
        step_count[0] += 1
        
        # 渲染不同视角
        views = [
            {},  # 默认视角
            {'camera': 'left_rgb'},  # 左相机
            {'camera': 'right_rgb'},  # 右相机
            {'camera': 'global_view'}  # 全局视角
        ]
        
        for idx, (img, view) in enumerate(zip(images, views)):
            # 更新数据到渲染器
            camera_name = view.get('camera')
            if camera_name:
                renderer.update_scene(data, camera=camera_name)
            else:
                renderer.update_scene(data)
            
            # 渲染图像
            pixels = renderer.render()
            img.set_data(pixels)
        
        # 更新标题显示仿真信息
        fig.suptitle(
            f'温室机器人环境 | 步数: {step_count[0]} | 时间: {data.time:.2f}s',
            fontsize=14,
            fontweight='bold'
        )
        
        return images
    
    # 创建动画
    fps = 30
    frames = int(duration * fps)
    print(f"\n启动查看器...")
    print(f"将运行 {duration:.1f} 秒 ({frames} 帧)")
    print("关闭窗口以停止")
    
    anim = FuncAnimation(
        fig,
        update_frame,
        frames=frames,
        interval=1000/fps,
        blit=True,
        repeat=False
    )
    
    plt.show()
    
    print("\n✓ 查看器已关闭")

def create_static_view():
    """创建静态多视角图像"""
    print("=" * 70)
    print("温室机器人环境 - 静态多视角")
    print("=" * 70)
    
    # 加载模型
    model = mujoco.MjModel.from_xml_path('base_environment.xml')
    data = mujoco.MjData(model)
    
    # 重置到home姿态
    mujoco.mj_resetData(model, data)
    if model.nkey > 0:  # 如果有关键帧
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
        if key_id >= 0:
            data.qpos[:] = model.key_qpos[key_id]
            mujoco.mj_forward(model, data)
    
    # 创建渲染器（使用较小分辨率以适配offscreen缓冲区）
    renderer = mujoco.Renderer(model, height=480, width=640)
    
    # 定义6个不同视角
    views = [
        {'name': '正面视角'},
        {'name': '侧面视角'},
        {'name': '俯视图'},
        {'name': '左侧相机', 'camera': 'left_rgb'},
        {'name': '右侧相机', 'camera': 'right_rgb'},
        {'name': '全局视角', 'camera': 'global_view'},
    ]
    
    # 创建图形
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('温室机器人环境 - 多视角预览', fontsize=16, fontweight='bold')
    
    for idx, (ax, view) in enumerate(zip(axes.flat, views)):
        # 更新场景
        camera_name = view.get('camera')
        if camera_name:
            # 使用指定相机
            renderer.update_scene(data, camera=camera_name)
        else:
            # 使用自由相机
            renderer.update_scene(data)
        
        # 渲染
        pixels = renderer.render()
        
        # 显示
        ax.imshow(pixels)
        ax.set_title(view['name'], fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    
    # 保存
    output_file = 'environment_overview.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n✓ 静态视图已保存: {output_file}")
    
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='温室机器人环境简单查看器')
    parser.add_argument(
        '--mode',
        type=str,
        choices=['live', 'static'],
        default='static',
        help='显示模式: live=实时动画, static=静态多视角 (默认: static)'
    )
    parser.add_argument(
        '--duration',
        type=float,
        default=10.0,
        help='实时模式运行时长（秒）'
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'live':
            create_simple_viewer(duration=args.duration)
        else:
            create_static_view()
    except KeyboardInterrupt:
        print("\n\n✓ 用户中断")
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
