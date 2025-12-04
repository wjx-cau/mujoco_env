#!/usr/bin/env python3
"""
交互式机械臂控制器
使用键盘控制温室机器人的各个关节
"""

import mujoco
import numpy as np
import time
import sys

def print_controls():
    """打印控制说明"""
    print("\n" + "="*70)
    print("温室机器人交互式控制器")
    print("="*70)
    print("\n【轨道移动】")
    print("  W/S : 沿轨道前进/后退 (Y轴)")
    print("  A/D : 左右平移 (X轴)")
    print("  Q/E : 上升/下降 (Z轴)")
    
    print("\n【主臂关节】")
    print("  1/2 : 主臂基座旋转")
    print("  3/4 : 主臂肩关节")
    print("  5/6 : 主臂肘关节")
    print("  7/8 : 主臂腕关节1")
    print("  9/0 : 主臂腕关节2")
    
    print("\n【小臂选择】")
    print("  F1  : 控制小臂1")
    print("  F2  : 控制小臂2")
    print("  F3  : 控制小臂3")
    
    print("\n【当前小臂关节】")
    print("  U/I : 小臂基座旋转")
    print("  O/P : 小臂肩关节")
    print("  [/] : 小臂肘关节")
    print("  ;/' : 小臂腕关节")
    
    print("\n【系统】")
    print("  H   : 显示帮助")
    print("  R   : 重置机器人姿态")
    print("  ESC : 退出")
    print("="*70)
    print("\n按 H 键随时查看控制说明\n")

class InteractiveController:
    def __init__(self, model_path):
        # 加载模型
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # 控制参数
        self.step_size = 0.1  # 每次按键的移动量（弧度或米）
        self.current_small_arm = 1  # 当前控制的小臂（1, 2, 3）
        
        # 关节名称映射
        self.rail_joints = ['rail_slide', 'rail_lift', 'rail_rotate']
        self.main_arm_joints = [
            'main_base_rotate',
            'main_shoulder',
            'main_elbow',
            'main_wrist_1',
            'main_wrist_2'
        ]
        
        # 三个小臂的关节名称
        self.small_arm_joints = {
            1: ['small_1_base', 'small_1_shoulder', 'small_1_elbow', 'small_1_wrist'],
            2: ['small_2_base', 'small_2_shoulder', 'small_2_elbow', 'small_2_wrist'],
            3: ['small_3_base', 'small_3_shoulder', 'small_3_elbow', 'small_3_wrist']
        }
        
        print_controls()
        print(f"当前控制: 小臂 {self.current_small_arm}")
    
    def get_joint_id(self, joint_name):
        """获取关节ID"""
        try:
            return self.model.joint(joint_name).id
        except:
            print(f"警告: 关节 '{joint_name}' 不存在")
            return None
    
    def move_joint(self, joint_name, delta):
        """移动指定关节"""
        joint_id = self.get_joint_id(joint_name)
        if joint_id is not None:
            qpos_adr = self.model.jnt_qposadr[joint_id]
            # 获取关节范围
            joint_range = self.model.jnt_range[joint_id]
            # 计算新位置并限制在范围内
            new_pos = self.data.qpos[qpos_adr] + delta
            if joint_range[0] < joint_range[1]:  # 如果有范围限制
                new_pos = np.clip(new_pos, joint_range[0], joint_range[1])
            self.data.qpos[qpos_adr] = new_pos
    
    def reset_pose(self):
        """重置机器人到初始姿态"""
        mujoco.mj_resetData(self.model, self.data)
        print("✓ 机器人姿态已重置")
    
    def handle_key(self, key):
        """处理键盘输入"""
        # 轨道控制
        if key == 'w':
            self.move_joint('rail_slide', self.step_size)
        elif key == 's':
            self.move_joint('rail_slide', -self.step_size)
        elif key == 'a':
            self.move_joint('rail_lift', -self.step_size)
        elif key == 'd':
            self.move_joint('rail_lift', self.step_size)
        elif key == 'q':
            self.move_joint('rail_rotate', self.step_size)
        elif key == 'e':
            self.move_joint('rail_rotate', -self.step_size)
        
        # 主臂控制
        elif key == '1':
            self.move_joint('main_base_rotate', -self.step_size)
        elif key == '2':
            self.move_joint('main_base_rotate', self.step_size)
        elif key == '3':
            self.move_joint('main_shoulder', -self.step_size)
        elif key == '4':
            self.move_joint('main_shoulder', self.step_size)
        elif key == '5':
            self.move_joint('main_elbow', -self.step_size)
        elif key == '6':
            self.move_joint('main_elbow', self.step_size)
        elif key == '7':
            self.move_joint('main_wrist_1', -self.step_size)
        elif key == '8':
            self.move_joint('main_wrist_1', self.step_size)
        elif key == '9':
            self.move_joint('main_wrist_2', -self.step_size)
        elif key == '0':
            self.move_joint('main_wrist_2', self.step_size)
        
        # 小臂选择
        elif key == '!':  # F1 (Shift+1 在某些终端)
            self.current_small_arm = 1
            print(f"\n>>> 切换到小臂 {self.current_small_arm}")
        elif key == '@':  # F2 (Shift+2)
            self.current_small_arm = 2
            print(f"\n>>> 切换到小臂 {self.current_small_arm}")
        elif key == '#':  # F3 (Shift+3)
            self.current_small_arm = 3
            print(f"\n>>> 切换到小臂 {self.current_small_arm}")
        
        # 当前小臂控制
        elif key == 'u':
            joint = self.small_arm_joints[self.current_small_arm][0]
            self.move_joint(joint, -self.step_size)
        elif key == 'i':
            joint = self.small_arm_joints[self.current_small_arm][0]
            self.move_joint(joint, self.step_size)
        elif key == 'o':
            joint = self.small_arm_joints[self.current_small_arm][1]
            self.move_joint(joint, -self.step_size)
        elif key == 'p':
            joint = self.small_arm_joints[self.current_small_arm][1]
            self.move_joint(joint, self.step_size)
        elif key == '[':
            joint = self.small_arm_joints[self.current_small_arm][2]
            self.move_joint(joint, -self.step_size)
        elif key == ']':
            joint = self.small_arm_joints[self.current_small_arm][2]
            self.move_joint(joint, self.step_size)
        elif key == ';':
            joint = self.small_arm_joints[self.current_small_arm][3]
            self.move_joint(joint, -self.step_size)
        elif key == "'":
            joint = self.small_arm_joints[self.current_small_arm][3]
            self.move_joint(joint, self.step_size)
        
        # 系统命令
        elif key == 'r':
            self.reset_pose()
        elif key == 'h':
            print_controls()
            print(f"当前控制: 小臂 {self.current_small_arm}")
        
        return key != '\x1b'  # ESC键退出
    
    def run_with_viewer(self):
        """使用MuJoCo viewer运行（需要mjpython）"""
        try:
            import mujoco.viewer
            
            print("\n启动交互式查看器...")
            print("提示: 在MuJoCo窗口中按住鼠标拖动可以旋转视角")
            print("      按住Ctrl+鼠标拖动可以平移")
            print("      滚轮缩放\n")
            
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                viewer.cam.distance = 8.0
                viewer.cam.azimuth = 45
                viewer.cam.elevation = -20
                
                # 主循环
                while viewer.is_running():
                    # 更新物理仿真
                    mujoco.mj_step(self.model, self.data)
                    viewer.sync()
                    time.sleep(0.01)
                    
        except Exception as e:
            print(f"\n错误: 无法启动MuJoCo viewer")
            print(f"详情: {e}")
            print("\n提示: 在macOS上需要使用 mjpython 运行此脚本:")
            print("  mjpython interactive_control.py")
            return False
        
        return True
    
    def print_joint_status(self):
        """打印当前关节状态"""
        print("\n" + "="*70)
        print("当前关节状态")
        print("="*70)
        
        print("\n【轨道位置】")
        for joint_name in self.rail_joints:
            joint_id = self.get_joint_id(joint_name)
            if joint_id is not None:
                qpos_adr = self.model.jnt_qposadr[joint_id]
                pos = self.data.qpos[qpos_adr]
                print(f"  {joint_name:20s}: {pos:8.3f}")
        
        print("\n【主臂关节】")
        for joint_name in self.main_arm_joints:
            joint_id = self.get_joint_id(joint_name)
            if joint_id is not None:
                qpos_adr = self.model.jnt_qposadr[joint_id]
                pos = self.data.qpos[qpos_adr]
                print(f"  {joint_name:20s}: {pos:8.3f} rad ({np.degrees(pos):7.2f}°)")
        
        for arm_idx in [1, 2, 3]:
            print(f"\n【小臂 {arm_idx}】")
            for joint_name in self.small_arm_joints[arm_idx]:
                joint_id = self.get_joint_id(joint_name)
                if joint_id is not None:
                    qpos_adr = self.model.jnt_qposadr[joint_id]
                    pos = self.data.qpos[qpos_adr]
                    print(f"  {joint_name:20s}: {pos:8.3f} rad ({np.degrees(pos):7.2f}°)")
        
        print("="*70)

def main():
    model_path = "base_environment.xml"
    
    print("\n正在加载模型...")
    try:
        controller = InteractiveController(model_path)
        
        # 打印初始状态
        controller.print_joint_status()
        
        # 运行交互式viewer
        success = controller.run_with_viewer()
        
        if success:
            print("\n控制器已退出")
        
    except FileNotFoundError:
        print(f"\n错误: 找不到模型文件 '{model_path}'")
        print("请确保在正确的目录下运行此脚本")
        sys.exit(1)
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
