# Ubuntu环境配置说明

## 1. 安装系统依赖

```bash
# 更新系统
sudo apt update && sudo apt upgrade -y

# 安装OpenGL和GLFW依赖
sudo apt install -y libgl1-mesa-glx libgl1-mesa-dev
sudo apt install -y libglfw3 libglfw3-dev
sudo apt install -y libglew-dev
sudo apt install -y freeglut3-dev

# 安装其他必要工具
sudo apt install -y gcc g++ make cmake
```

## 2. 安装Python依赖

```bash
# 激活conda环境
conda activate lerobot

# 安装MuJoCo
pip install mujoco

# 安装OpenGL Python绑定
pip install PyOpenGL PyOpenGL-accelerate

# 安装GLFW Python绑定
pip install glfw

# 其他依赖
pip install numpy gymnasium matplotlib
```

## 3. 运行交互式控制器

```bash
# 带摄像头显示（推荐）
python interactive_control_with_cameras.py

# 简单版本（不带摄像头）
python interactive_control.py
```

## 4. 控制说明

### MuJoCo主窗口控制
- **W/S**: 轨道前进/后退
- **A/D**: 升降
- **Q/E**: 旋转平台
- **1-0**: 主臂5个关节
- **Z/X/C**: 切换控制小臂1/2/3
- **U/I/O/P/[/]/;/'**: 当前小臂4个关节
- **K/L**: 打开/关闭夹爪（小臂3）
- **R**: 重置姿态
- **H**: 显示帮助

### 摄像头窗口控制
- **1**: 小臂1深度相机
- **2**: 小臂2 RGB相机
- **3**: 左立体相机
- **4**: 右立体相机
- **5**: 中央深度相机
- **ESC**: 关闭摄像头窗口

## 5. 故障排除

### 如果遇到 "cannot open shared object file" 错误：
```bash
sudo ldconfig
```

### 如果GLFW初始化失败：
```bash
# 检查显示服务器
echo $DISPLAY

# 如果为空，设置显示
export DISPLAY=:0
```

### 如果OpenGL错误：
```bash
# 安装mesa工具
sudo apt install mesa-utils

# 测试OpenGL
glxinfo | grep "OpenGL version"
```

## 6. 三个小臂的末端执行器

- **小臂1（左）**: 深度相机 - 用于3D感知和深度测量
- **小臂2（中）**: RGB相机 - 用于颜色图像采集
- **小臂3（右）**: 平行夹爪 - 用于抓取番茄和工具操作

## 7. 主立体相机系统

位于主臂末端平台上方：
- **左RGB相机**: 立体视觉左眼
- **右RGB相机**: 立体视觉右眼  
- **中央深度相机**: 辅助深度感知

可实现SLAM和3D重建功能。
