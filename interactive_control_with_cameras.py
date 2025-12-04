#!/usr/bin/env python3
"""
带摄像头显示的交互式机械臂控制器
显示深度相机、RGB相机和主立体相机的实时画面
"""

import mujoco
import mujoco.viewer
import numpy as np
import threading
import time
import glfw
from OpenGL.GL import *

def print_controls():
    """打印控制说明"""
    print("\n" + "="*70)
    print("温室机器人交互式控制器 (带摄像头显示)")
    print("="*70)
    print("\n【轨道移动】")
    print("  W/S : 沿轨道前进/后退 (Y轴)")
    print("  A/D : 升降 (Z轴)")
    print("  Q/E : 旋转平台")
    
    print("\n【主臂关节】")
    print("  1/2 : 主臂肩关节")
    print("  3/4 : 主臂肘关节")
    print("  5/6 : 主臂腕关节1")
    print("  7/8 : 主臂腕关节2")
    print("  9/0 : 主臂腕关节3")
    
    print("\n【小臂选择】")
    print("  Z   : 控制小臂1 (深度相机)")
    print("  X   : 控制小臂2 (RGB相机)")
    print("  C   : 控制小臂3 (夹爪)")
    
    print("\n【当前小臂关节】")
    print("  U/I : 小臂关节1")
    print("  O/P : 小臂关节2")
    print("  [/] : 小臂关节3")
    print("  ;/' : 小臂关节4")
    
    print("\n【夹爪控制 (小臂3)】")
    print("  K   : 打开夹爪")
    print("  L   : 关闭夹爪")
    
    print("\n【摄像头切换 (在摄像头窗口中)】")
    print("  1   : 小臂1深度相机")
    print("  2   : 小臂2 RGB相机")
    print("  3   : 左立体相机")
    print("  4   : 右立体相机")
    print("  5   : 中央深度相机")
    
    print("\n【系统】")
    print("  H   : 显示帮助")
    print("  R   : 重置机器人姿态")
    print("  ESC : 退出")
    print("="*70)
    print("\n摄像头窗口将在单独的窗口中显示\n")

class CameraViewer:
    """摄像头显示类 - 使用GLFW窗口"""
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.running = True
        
        # 摄像头配置
        self.cameras = {
            'small_1_depth': {'name': '小臂1深度相机', 'width': 640, 'height': 480},
            'small_2_rgb': {'name': '小臂2 RGB相机', 'width': 1280, 'height': 720},
            'left_rgb': {'name': '左立体相机', 'width': 1280, 'height': 720},
            'right_rgb': {'name': '右立体相机', 'width': 1280, 'height': 720},
            'depth_camera': {'name': '中央深度相机', 'width': 640, 'height': 480},
        }
        
        self.current_camera = 'small_1_depth'
        self.renderer = None
        self.window = None
        self.texture_id = None
        
    def init_renderer(self):
        """初始化渲染器"""
        cam_config = self.cameras[self.current_camera]
        self.renderer = mujoco.Renderer(self.model, cam_config['height'], cam_config['width'])
        
    def init_window(self):
        """初始化GLFW窗口"""
        if not glfw.init():
            raise Exception("无法初始化GLFW")
        
        cam_config = self.cameras[self.current_camera]
        self.window = glfw.create_window(
            cam_config['width'], cam_config['height'],
            "Robot Cameras - Press 1-5 to switch", None, None
        )
        
        if not self.window:
            glfw.terminate()
            raise Exception("无法创建GLFW窗口")
        
        glfw.make_context_current(self.window)
        glfw.set_key_callback(self.window, self.key_callback)
        
        # 创建OpenGL纹理
        self.texture_id = glGenTextures(1)
        
    def key_callback(self, window, key, scancode, action, mods):
        """GLFW键盘回调"""
        if action == glfw.PRESS:
            if key == glfw.KEY_1:
                self.switch_camera('small_1_depth')
            elif key == glfw.KEY_2:
                self.switch_camera('small_2_rgb')
            elif key == glfw.KEY_3:
                self.switch_camera('left_rgb')
            elif key == glfw.KEY_4:
                self.switch_camera('right_rgb')
            elif key == glfw.KEY_5:
                self.switch_camera('depth_camera')
            elif key == glfw.KEY_ESCAPE:
                self.running = False
        
    def switch_camera(self, camera_name):
        """切换摄像头"""
        if camera_name in self.cameras:
            self.current_camera = camera_name
            print(f"\n>>> 切换到: {self.cameras[camera_name]['name']}")
            # 重新调整窗口大小
            if self.window:
                cam_config = self.cameras[camera_name]
                glfw.set_window_size(self.window, cam_config['width'], cam_config['height'])
                glfw.set_window_title(self.window, f"Robot Cameras - {self.cameras[camera_name]['name']}")
            self.init_renderer()
    
    def render_frame(self):
        """渲染当前帧"""
        if self.renderer is None:
            self.init_renderer()
        
        # 更新渲染器
        self.renderer.update_scene(self.data, camera=self.current_camera)
        
        # 渲染RGB图像
        rgb = self.renderer.render()
        
        return rgb
    
    def run(self):
        """运行摄像头显示循环"""
        print("启动摄像头显示...")
        
        try:
            self.init_window()
            self.init_renderer()
            
            while self.running and not glfw.window_should_close(self.window):
                try:
                    # 渲染帧
                    frame = self.render_frame()
                    
                    # 上传到OpenGL纹理
                    glBindTexture(GL_TEXTURE_2D, self.texture_id)
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, frame.shape[1], frame.shape[0],
                                0, GL_RGB, GL_UNSIGNED_BYTE, frame)
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                    
                    # 清空并绘制
                    glClear(GL_COLOR_BUFFER_BIT)
                    glEnable(GL_TEXTURE_2D)
                    glBindTexture(GL_TEXTURE_2D, self.texture_id)
                    
                    glBegin(GL_QUADS)
                    glTexCoord2f(0, 1); glVertex2f(-1, -1)
                    glTexCoord2f(1, 1); glVertex2f(1, -1)
                    glTexCoord2f(1, 0); glVertex2f(1, 1)
                    glTexCoord2f(0, 0); glVertex2f(-1, 1)
                    glEnd()
                    
                    glfw.swap_buffers(self.window)
                    glfw.poll_events()
                    
                except Exception as e:
                    print(f"渲染错误: {e}")
                    time.sleep(0.1)
                    
        except Exception as e:
            print(f"摄像头窗口错误: {e}")
        finally:
            if self.window:
                glfw.destroy_window(self.window)
            glfw.terminate()

class InteractiveController:
    def __init__(self, model_path):
        # 加载模型
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # 控制参数
        self.step_size = 0.1
        self.gripper_step = 0.005
        self.current_small_arm = 1
        
        # 摄像头查看器
        self.camera_viewer = CameraViewer(self.model, self.data)
        self.camera_thread = None
        
        print_controls()
        print(f"当前控制: 小臂 {self.current_small_arm}")
    
    def get_joint_id(self, joint_name):
        """获取关节ID"""
        try:
            return self.model.joint(joint_name).id
        except:
            return None
    
    def move_joint(self, joint_name, delta):
        """移动指定关节"""
        joint_id = self.get_joint_id(joint_name)
        if joint_id is not None:
            qpos_adr = self.model.jnt_qposadr[joint_id]
            joint_range = self.model.jnt_range[joint_id]
            new_pos = self.data.qpos[qpos_adr] + delta
            if joint_range[0] < joint_range[1]:
                new_pos = np.clip(new_pos, joint_range[0], joint_range[1])
            self.data.qpos[qpos_adr] = new_pos
    
    def control_gripper(self, open_amount):
        """控制夹爪"""
        self.move_joint('gripper_left', open_amount)
        self.move_joint('gripper_right', open_amount)
    
    def reset_pose(self):
        """重置机器人到初始姿态"""
        mujoco.mj_resetData(self.model, self.data)
        print("✓ 机器人姿态已重置")
    
    def handle_key(self, key_code):
        """处理键盘输入"""
        key = chr(key_code) if 32 <= key_code <= 126 else None
        
        # 轨道控制
        if key == 'w':
            self.move_joint('rail_slide', self.step_size)
        elif key == 's':
            self.move_joint('rail_slide', -self.step_size)
        elif key == 'a':
            self.move_joint('vertical_lift', self.step_size)
        elif key == 'd':
            self.move_joint('vertical_lift', -self.step_size)
        elif key == 'q':
            self.move_joint('base_rotation', -self.step_size)
        elif key == 'e':
            self.move_joint('base_rotation', self.step_size)
        
        # 主臂控制
        elif key == '1':
            self.move_joint('main_shoulder', -self.step_size)
        elif key == '2':
            self.move_joint('main_shoulder', self.step_size)
        elif key == '3':
            self.move_joint('main_elbow', -self.step_size)
        elif key == '4':
            self.move_joint('main_elbow', self.step_size)
        elif key == '5':
            self.move_joint('main_wrist_roll', -self.step_size)
        elif key == '6':
            self.move_joint('main_wrist_roll', self.step_size)
        elif key == '7':
            self.move_joint('main_wrist_pitch', -self.step_size)
        elif key == '8':
            self.move_joint('main_wrist_pitch', self.step_size)
        elif key == '9':
            self.move_joint('main_wrist_yaw', -self.step_size)
        elif key == '0':
            self.move_joint('main_wrist_yaw', self.step_size)
        
        # 小臂选择
        elif key == 'z':
            self.current_small_arm = 1
            print(f"\n>>> 切换到小臂 {self.current_small_arm} (深度相机)")
        elif key == 'x':
            self.current_small_arm = 2
            print(f"\n>>> 切换到小臂 {self.current_small_arm} (RGB相机)")
        elif key == 'c':
            self.current_small_arm = 3
            print(f"\n>>> 切换到小臂 {self.current_small_arm} (夹爪)")
        
        # 当前小臂控制
        elif key == 'u':
            self.move_joint(f'small_{self.current_small_arm}_j1', -self.step_size)
        elif key == 'i':
            self.move_joint(f'small_{self.current_small_arm}_j1', self.step_size)
        elif key == 'o':
            self.move_joint(f'small_{self.current_small_arm}_j2', -self.step_size)
        elif key == 'p':
            self.move_joint(f'small_{self.current_small_arm}_j2', self.step_size)
        elif key == '[':
            self.move_joint(f'small_{self.current_small_arm}_j3', -self.step_size)
        elif key == ']':
            self.move_joint(f'small_{self.current_small_arm}_j3', self.step_size)
        elif key == ';':
            self.move_joint(f'small_{self.current_small_arm}_j4', -self.step_size)
        elif key == "'":
            self.move_joint(f'small_{self.current_small_arm}_j4', self.step_size)
        
        # 夹爪控制
        elif key == 'k':
            self.control_gripper(-self.gripper_step)
            print("夹爪张开")
        elif key == 'l':
            self.control_gripper(self.gripper_step)
            print("夹爪闭合")
        
        # 摄像头切换在摄像头窗口中使用1-5键
        
        # 系统命令
        elif key == 'r':
            self.reset_pose()
        elif key == 'h':
            print_controls()
            print(f"当前控制: 小臂 {self.current_small_arm}")
    
    def start_camera_viewer(self):
        """启动摄像头显示线程"""
        self.camera_thread = threading.Thread(target=self.camera_viewer.run, daemon=True)
        self.camera_thread.start()
    
    def run(self):
        """运行主控制循环"""
        print("\n启动交互式查看器...")
        print("提示: 在MuJoCo窗口中按住鼠标拖动可以旋转视角\n")
        
        # 启动摄像头显示
        self.start_camera_viewer()
        
        try:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                viewer.cam.distance = 8.0
                viewer.cam.azimuth = 45
                viewer.cam.elevation = -20
                
                # 主循环
                while viewer.is_running() and self.camera_viewer.running:
                    # 更新物理仿真
                    mujoco.mj_step(self.model, self.data)
                    viewer.sync()
                    time.sleep(0.01)
                    
        except Exception as e:
            print(f"\n错误: {e}")
        finally:
            self.camera_viewer.running = False
            if self.camera_thread:
                self.camera_thread.join(timeout=1.0)
        
        print("\n控制器已退出")

def main():
    model_path = "base_environment.xml"
    
    print("\n正在加载模型...")
    try:
        controller = InteractiveController(model_path)
        controller.run()
        
    except FileNotFoundError:
        print(f"\n错误: 找不到模型文件 '{model_path}'")
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
