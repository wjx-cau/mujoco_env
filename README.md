"""README for Greenhouse Robot Simulation

智能温室机器人仿真环境 / Intelligent Greenhouse Robot Simulation
"""

# Greenhouse Robot Simulation

温室植物工厂智能机器人系统的MuJoCo物理仿真环境。

A MuJoCo-based physics simulation environment for intelligent greenhouse plant factory robotic systems.

## 项目概述 / Project Overview

本项目实现了一个完整的温室机器人仿真系统，用于：
- 植物病害检测 (Disease Detection)
- 精准修剪 (Precision Pruning)
- 靶向喷洒 (Targeted Spraying)
- 智能采摘 (Intelligent Harvesting)

This project implements a complete greenhouse robot simulation system for:
- Plant disease detection
- Precision pruning
- Targeted spraying
- Intelligent harvesting

### 核心特性 / Key Features

1. **高精度物理仿真** / High-Precision Physics Simulation
   - 基于MuJoCo物理引擎
   - 26自由度机器人系统（3 DOF滑轨 + 5 DOF主臂 + 3×6 DOF小臂）
   - 逼真的接触动力学和力反馈

2. **主动3D感知** / Active 3D Perception
   - 双目立体视觉（RAFT-Stereo集成）
   - RGB-D深度估计
   - 作物/病害检测算法

3. **层次化控制** / Hierarchical Control
   - 深度强化学习（TD3算法）
   - 多臂协同控制
   - 工具切换机制

4. **多任务支持** / Multi-Task Support
   - 4种农业任务模式
   - 稀疏/稠密/形状奖励
   - 任务特定观察空间

## 系统架构 / System Architecture

```
mujoco_env/
├── assets/                  # 模型资源
│   ├── materials.xml        # 材质定义
│   ├── textures.xml         # 纹理定义
│   ├── sensors.xml          # 传感器配置
│   ├── tomato_plant.xml     # 番茄植株模型
│   └── tools/               # 末端执行器
│       ├── clipper.xml      # 修剪刀
│       ├── sprayer.xml      # 喷雾器
│       └── gripper.xml      # 抓手
├── robot/                   # 机器人模型
│   ├── rail_base.xml        # 滑轨底座
│   ├── main_arm.xml         # 主机械臂
│   ├── small_arm_*.xml      # 小机械臂
│   ├── camera.xml           # 相机系统
│   └── robot_compound.xml   # 完整机器人
├── scene/                   # 场景模型
│   ├── greenhouse.xml       # 温室结构
│   ├── plant_row_1.xml      # 植物行1
│   └── plant_row_2.xml      # 植物行2
├── base_environment.xml     # 主环境文件
└── python/                  # Python代码
    ├── env.py               # Gymnasium环境
    ├── reward.py            # 奖励计算
    ├── utils/               # 工具模块
    │   ├── xml_loader.py
    │   ├── observation.py
    │   └── action_scale.py
    ├── perception/          # 感知模块
    │   ├── stereo.py        # 立体视觉
    │   ├── depth_encoder.py # 深度编码
    │   └── crop_detector.py # 作物检测
    └── controller/          # 控制模块
        ├── td3.py           # TD3算法
        ├── policy.py        # 策略网络
        └── replay_buffer.py # 经验回放
```

## 快速开始 / Quick Start

### 环境要求 / Requirements

**重要：本项目需要使用`lerobot` conda环境**

```bash
# 激活conda环境
conda activate lerobot

# 核心依赖（如果尚未安装）
pip install mujoco gymnasium numpy opencv-python torch tqdm matplotlib
```

### 预览环境 / Preview Environment

**推荐：使用交互式查看器预览**

```bash
# 激活环境
conda activate lerobot

# 方式1: 交互式3D查看器（推荐）
python preview.py --mode viewer

# 方式2: 保存相机视角图像
python preview.py --mode save

# 方式3: 查看模型详细信息
python preview.py --mode info

# 方式4: Gymnasium渲染模式
python preview.py --mode gym
```

交互式查看器操作：
- 🖱️ **鼠标左键拖动**: 旋转视角
- 🖱️ **鼠标右键拖动**: 平移视角  
- 🖱️ **鼠标滚轮**: 缩放
- ⌨️ **空格键**: 暂停/继续
- ⌨️ **Esc**: 退出

### 测试环境 / Test Environment

```bash
# 运行完整测试套件
python test_env.py

# 快速验证
python quick_test.py
```

测试结果示例：
```
✓ 环境加载成功: 23个执行器, 23个自由度, 34个物体, 53个传感器
✓ 动作/观察空间验证通过
✓ 重置和步进功能正常
✓ 多任务模式测试通过 (disease_detection, pruning, spraying, harvesting)
✓ 渲染功能正常
```

测试包括：
- 环境创建
- 动作/观察空间验证
- 重置和步进功能
- 多任务模式
- 渲染功能

### 训练模型 / Train Model

```bash
# 激活环境
conda activate lerobot

# 训练病害检测任务
python train_td3.py --task disease_detection --timesteps 100000

# 训练修剪任务
python train_td3.py --task pruning --timesteps 100000

# 训练喷洒任务
python train_td3.py --task spraying --timesteps 100000

# 训练采摘任务
python train_td3.py --task harvesting --timesteps 100000
```

训练参数：
- `--task`: 任务类型
- `--timesteps`: 训练步数
- `--batch_size`: 批量大小
- `--eval_freq`: 评估频率
- `--model_dir`: 模型保存目录

### 演示模型 / Demonstrate Model

```bash
# 演示训练好的模型
python train_td3.py --demo models/td3_disease_detection_final.pt --task disease_detection
```

## API使用 / API Usage

### 创建环境 / Create Environment

```python
from python.env import GreenhouseEnv

# 创建环境
env = GreenhouseEnv(
    task="disease_detection",  # 任务类型
    render_mode="human",        # 渲染模式: "human", "rgb_array", "depth_array"
    reward_type="shaped",       # 奖励类型: "sparse", "dense", "shaped"
    frame_skip=5,               # 帧跳过
)

# 重置环境
obs, info = env.reset()

# 执行动作
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)

# 渲染
frame = env.render()
```

### 观察空间 / Observation Space

```python
obs = {
    'qpos': np.ndarray,          # 关节位置 (26,)
    'qvel': np.ndarray,          # 关节速度 (26,)
    'ee_positions': np.ndarray,  # 末端执行器位置 (3, 3)
    'ee_orientations': np.ndarray, # 末端执行器姿态 (3, 4)
    'camera_pos': np.ndarray,    # 相机位置 (3,)
    'camera_quat': np.ndarray,   # 相机姿态 (4,)
    
    # 任务特定观察
    'rgb_left': np.ndarray,      # 左相机RGB (480, 640, 3)
    'rgb_right': np.ndarray,     # 右相机RGB (480, 640, 3)
    'depth': np.ndarray,         # 深度图 (480, 640)
    'target_positions': np.ndarray, # 目标位置
}
```

### 动作空间 / Action Space

26维连续动作空间 [-1, 1]:
- 滑轨系统 (3): 平移、升降、旋转
- 主臂 (5): 肩关节×2、肘关节、腕关节×2
- 小臂1 (6): 底座、肩、肘、腕、工具旋转
- 小臂2 (6): 同上
- 小臂3 (6): 同上

## 技术细节 / Technical Details

### 机器人系统 / Robot System

- **滑轨底座**: 3自由度移动平台，工作范围10m×1.5m
- **主机械臂**: 5自由度操作臂，臂长1.9m
- **小机械臂**: 3个4自由度精细操作臂，臂长0.5m
- **工具系统**: 旋转工具交换器，支持修剪刀/喷雾器/抓手
- **视觉系统**: 双目相机（120mm基线）+ 深度相机 + IMU

### 感知系统 / Perception System

1. **立体视觉** (`stereo.py`)
   - SGBM半全局立体匹配
   - RAFT-Stereo深度学习匹配（可选）
   - 视差到深度转换
   - 3D点云重建

2. **深度编码** (`depth_encoder.py`)
   - CNN深度特征提取
   - RGB-D融合编码
   - PointNet点云编码（可选）

3. **作物检测** (`crop_detector.py`)
   - 基于颜色的植物分割
   - 病害区域检测
   - 番茄成熟度评估
   - 3D位置估计

### 控制系统 / Control System

1. **TD3算法** (`td3.py`)
   - 双Q网络减轻过估计
   - 延迟策略更新
   - 目标策略平滑
   - 经验回放缓冲

2. **策略网络** (`policy.py`)
   - Actor-Critic架构
   - 层次化策略（可选）
   - 多臂策略（可选）

3. **奖励设计** (`reward.py`)
   - 任务完成奖励
   - 距离形状奖励
   - 碰撞/能耗惩罚
   - 时间效率惩罚

## 性能优化 / Performance Optimization

- 使用`frame_skip`减少计算负担（推荐5-10）
- 关闭渲染模式加速训练（`render_mode=None`）
- 批量采样经验回放（`batch_size=256`）
- GPU加速神经网络（自动检测）

## 扩展开发 / Extension Development

### 添加新任务 / Add New Task

1. 在`reward.py`中添加奖励函数：
```python
def _new_task_reward(self, obs, action, next_obs):
    # 实现奖励逻辑
    return reward
```

2. 在`GreenhouseEnv`中注册任务：
```python
self.task_registry['new_task'] = {
    'description': '...',
    'observation_keys': [...],
}
```

### 自定义机器人 / Customize Robot

修改`robot/`目录下的XML文件：
- 调整关节范围
- 修改几何尺寸
- 添加新传感器
- 更换末端执行器

### 集成VLM / Integrate VLM

在`policy.py`中使用`HierarchicalActor`：
```python
actor = HierarchicalActor(
    state_dim=state_dim,
    action_dim=action_dim,
    use_vlm_features=True,
)

# 传入Qwen-VL特征
action = actor(state, vlm_features)
```

## 已知问题与解决方案 / Known Issues & Solutions

1. **XML Include问题**: MuJoCo的`<include>`指令对文件格式有严格要求。当前版本已将资产内联到主XML文件中，场景文件（greenhouse, plant_rows）暂时未包含，但机器人系统完整可用。

2. **RAFT-Stereo**: 需要预训练权重（未包含），可从官方仓库下载或使用OpenCV SGBM作为替代。

3. **VLM集成**: Qwen-VL集成需要额外配置，可通过`HierarchicalActor`类进行扩展。

4. **Conda环境**: 必须使用`lerobot`环境，其中包含所有必需的依赖项。

## 引用 / Citation

如果本项目对您的研究有帮助，请引用：

```bibtex
@software{greenhouse_robot_sim,
  title={Greenhouse Robot Simulation Environment},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/greenhouse-robot-sim}
}
```

## 许可证 / License

MIT License

## 联系方式 / Contact

如有问题或建议，请通过以下方式联系：
- 提交Issue
- 发送邮件至：your.email@example.com

---

**注意**: 本项目为研究原型，仅供学术和研究用途。实际部署需要额外的安全验证和优化。
