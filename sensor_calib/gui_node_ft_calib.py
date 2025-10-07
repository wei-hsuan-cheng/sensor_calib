from gui_ft_calib_241209 import Ui_Dialog
import os, sys, subprocess
import numpy as np
import rclpy
from math import pi, sqrt, atan2, cos, sin
import modern_robotics as mr
import subprocess

from rclpy.serialization import serialize_message

from threading import Thread
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
# from tf2_ros import TransformListener, Buffer, LookupException
from std_msgs.msg import String, Int8
from std_msgs.msg import Int32, Int32MultiArray, Float64MultiArray, Bool, Float64
from tf2_ros import TransformListener, Buffer, LookupException
# from geometry_msgs.msg import WrenchStamped

from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import *
from PyQt5 import QtWidgets
from scipy.spatial.transform import Rotation as R

from datetime import datetime
from time import time, sleep
from collections import deque
from tm_msgs.msg import *
from tmr_utils import TMRUtils 
tmr = TMRUtils()

degree = True
r2d = 180 / np.pi
d2r = 1 / r2d
m2mm = 1000
mm2m = 1 / 1000


class FTCalibGUI(Node):
    def __init__(self, 
                    ui, 
                    ):
        super().__init__("ft_calib_gui")
        
        self.ui = ui
        
        ''' Initialise ROS2 and PyQt components '''
        self.init_ros2_components()
        self.init_connections_()
        
        ''' Feedback signals '''
        self.wrench_ft_m_mavg = np.zeros(6)
        self.zyx_euler_b_f = np.zeros(3)
        
        ''' Calibration poses '''
        self.pose_b_f_cmds = np.array([
                                       [0.114395, -0.1222, 0.891601, 1.57079, -0, 1.5708],
                                       [-0.114399, -0.1222, 0.679601, -1.57079, -0, 1.5708],
                                       [-0.106, -0.122199, 0.9, 0, 9.74337e-06, 1.5708],
                                       [0.41814, -0.122521, 0.36105, -3.14158, 9.50287e-06, 1.57079],
                                       [-5.78773e-06, -0.2366, 0.8916, 1.5708, -2.21161e-05, 6.19185e-06],
                                       [7.31292e-09, 0.2366, 0.8916, -1.5708, 9.86258e-06, 0],
                                       [0.106, 0.1222, 0.9, 0, -0, 0],
                                       [0.106003, 0.1222, 0.671199, -3.14159, 6.28631e-06, 0], # 0-7
                                       
                                       [0.114401, 0.1222, 0.891599, 0, 1.57079, 0],
                                       [-0.1144, 0.122199, 0.8916, 9.78709e-06, -1.5708, 0],
                                       [0.105999, 0.122201, 0.9, 0, -0, -3.14159],
                                       [-0.106001, 0.122199, 0.6712, -3.14159, -0, -3.14159], 
                                       [-2.79971e-08, -0.2366, 0.8916, 1.5708, 1.5708, 0],
                                       [-1.10194e-06, 0.2366, 0.8916, -1.57079, -1.57079, 0], 
                                       [0.106007, 0.1222, 0.899999, -1.24199e-05, -0, -1.5708], 
                                       [0.4173, 0.122322, 0.35872, -3.14156, -1.55277e-05, 1.57077], # 8-15
                                       
                                       [0.114397, 0.122201, 0.891601, -6.24259e-06, 1.57079, 0],
                                       [0.114397, 0.1222, 0.891601, -3.14159, -1.57078, 0], 
                                       [0.114406, 0.1222, 0.891598, 1.57081, -0, 1.5708], # TBD
                                       [0.114402, 0.1222, 0.8916, -1.5708, -0, -1.5708], 
                                       [-0.1222, 0.1144, 0.8916, -1.5708, 1.5708, 0], 
                                       [-0.122201, 0.114401, 0.891599, -1.57079, -1.57079, 0], 
                                       [-0.1222, 0.114401, 0.891599, -1.57081, -0, 0], 
                                       [-0.1222, 0.114397, 0.891601, 1.57079, -0, -3.14159], # 16-23
                                       ]) # [m, rad]
        self.pose_b_f_cmds[:, :3] *= m2mm # [mm]
        self.pose_b_f_cmds[:, 3:] *= r2d # [deg]
        
        self.current_pose_idx = 0
        self.wrench_ft_b_est = np.zeros(6)
        self.m_est = 0.0
        self.r_est = np.zeros(3)
        
        ''' FSM states '''
        # States
        self.fsm_state = "IDLE" # "IDLE", "CALIB", "END"
        
        ''' Display texts '''
        self.end_of_calib_text = f"[Aborted] end of calibration process"
        self.idle_text = f"IDLE"
        self.reset_home_pose_text = f"Reset to pose[{0}]: {[round(p, 3) for p in self.pose_b_f_cmds[0]]}"
        
    def init_ros2_components(self):
        # Subscribers
        self.arm_sub_ = self.create_subscription(FeedbackState, 'feedback_states', self.arm_callback_, 10)
        self.wrench_ft_m_mavg_sub_ = self.create_subscription(Float64MultiArray, '/ft_calib/wrench_ft_m_mavg', self.wrench_ft_m_mavg_callback_, 10)
        self.recorded_wrench_sub_ = self.create_subscription(Float64MultiArray, '/ft_calib/recorded_wrench', self.recorded_wrench_callback_, 10)
        self.current_pose_sub_ = self.create_subscription(Float64MultiArray, '/ft_calib/current_pose', self.current_pose_callback_, 10)
        self.current_pose_idx_sub_ = self.create_subscription(Int8, '/ft_calib/current_pose_idx', self.current_pose_idx_callback_, 10)
        self.wrench_ft_b_est_sub_ = self.create_subscription(Float64MultiArray, '/ft_calib/wrench_ft_b_est', self.wrench_ft_b_est_callback_, 10)
        self.m_est_sub_ = self.create_subscription(Float64, '/ft_calib/m_est', self.m_est_callback_, 10)
        self.r_est_sub_ = self.create_subscription(Float64MultiArray, '/ft_calib/r_est', self.r_est_callback_, 10)
        self.fsm_state_sub_ = self.create_subscription(String, '/ft_calib/fsm_state', self.fsm_state_callback_, 10)

        # Publishers
        self.start_calib_clicked_pub_ = self.create_publisher(String, "/ft_calib_gui/start_calib_clicked", 10)
        self.reset_home_clicked_pub_ = self.create_publisher(String, "/ft_calib_gui/reset_home_clicked", 10)
        self.record_wrench_clicked_pub_ = self.create_publisher(String, "/ft_calib_gui/record_wrench_clicked", 10)
        self.next_pose_clicked_pub_ = self.create_publisher(String, "/ft_calib_gui/next_pose_clicked", 10)

    def init_connections_(self):                
        # Buttons for FT calib
        self.ui.start_calib.clicked.connect(self.start_calib_callback_)
        self.ui.reset_home.clicked.connect(self.reset_home_callback_)
        self.ui.next_pose.clicked.connect(self.next_pose_callback_)
        self.ui.record_wrench.clicked.connect(self.record_wrench_callback_)

    def start_calib_callback_(self):
        # Publish to ft_calib node
        self.start_calib_clicked_pub_.publish(String(data="start_calib"))

    def reset_home_callback_(self):
        # Publish to ft_calib node
        self.reset_home_clicked_pub_.publish(String(data="reset_home"))
            
    def record_wrench_callback_(self):
        # Publish to ft_calib node
        self.record_wrench_clicked_pub_.publish(String(data="record_wrench"))         
    
    def next_pose_callback_(self):
        # Publish to ft_calib node
        self.next_pose_clicked_pub_.publish(String(data="next_pose"))
    
    def display_ft_calib_result(self):
            ft_calib_result_text = f"F-T calibration result: \nWrench bias [N, Nm] = {self.wrench_ft_b_est}, \nEquivalent mass [kg] = {self.m_est}, \nEquivalent centre of mass [m] = {self.r_est}"
            self.ui.ft_calib_result_label.setText(ft_calib_result_text)


    ''' Callback functions for feedback signals '''  
    def arm_callback_(self, msg):  
        # Arm joint feedback
        self.joint_angles = np.array([p * r2d for p in msg.joint_pos])
        self.joint_velocities = np.array([v * r2d for v in msg.joint_vel])
         
        # Arm pose feedback
        self.x_m = msg.tool_pose[0] * m2mm # [mm]
        self.y_m = msg.tool_pose[1] * m2mm # [mm]
        self.z_m = msg.tool_pose[2] * m2mm # [mm]
        self.Rx_m = tmr.ConstrainedAngle(msg.tool_pose[3] * r2d, degree) # [deg]
        self.Ry_m = tmr.ConstrainedAngle(msg.tool_pose[4] * r2d, degree)# [deg]
        self.Rz_m = tmr.ConstrainedAngle(msg.tool_pose[5] * r2d, degree)# [deg]  
        self.pose_b_f = np.array([self.x_m, self.y_m, self.z_m, self.Rx_m, self.Ry_m, self.Rz_m]) # [mm] [deg]
        
        self.R_b_f, self.p_b_f = tmr.R6Pose2Rp(self.pose_b_f)
        self.T_b_f = tmr.R6Pose2SE3(self.pose_b_f)
        
        # Arm twist feedback
        self.vx_m = msg.tcp_speed[0] * m2mm # [mm/s]
        self.vy_m = msg.tcp_speed[1] * m2mm # [mm/s]
        self.vz_m = msg.tcp_speed[2] * m2mm # [mm/s]
        self.wx_m = msg.tcp_speed[3] * r2d # [deg/s]
        self.wy_m = msg.tcp_speed[4] * r2d # [deg/s]
        self.wz_m = msg.tcp_speed[5] * r2d # [deg/s]
        self.b_twist_m = np.array([self.vx_m, self.vy_m, self.vz_m, self.wx_m, self.wy_m, self.wz_m]) # [mm/s] [deg/s]

        self.arm_sub_flag = 1
        
        self.ui.current_pose_label.setText(f"Current pose [mm, deg]: {[round(p, 3) for p in self.pose_b_f]}")
        
        self.display_ft_calib_result()
    
    def wrench_ft_m_mavg_callback_(self, msg):
        self.wrench_ft_m_mavg = np.array(msg.data)
        self.ui.current_wrench_measurement_label.setText(f"Current wrench mesurement [N, Nm]: {[round(f, 3) for f in self.wrench_ft_m_mavg]}")
        
    def recorded_wrench_callback_(self, msg):
        self.recorded_wrench = np.array(msg.data)
        print(f"\n-------------------")
        if self.fsm_state == "CALIB":
            record_text = f"Record wrench measurement [N, Nm]: {[round(f, 3) for f in self.recorded_wrench]}, at \npose[{self.current_pose_idx}] [mm, deg]: {[round(p, 3) for p in self.pose_b_f_cmds[self.current_pose_idx]]}"
            print(record_text)
            self.ui.record_wrench_label.setText(record_text)
    
    def current_pose_callback_(self, msg):
        self.current_pose = np.array(msg.data)
        
        print(f"\n-------------------")
        if self.fsm_state == "CALIB":
            print(f"\nCurrent pose: {self.current_pose}")
            self.ui.current_pose_label.setText(f"Current pose [mm, deg]: {[round(p, 3) for p in self.current_pose]}")
        
    def current_pose_idx_callback_(self, msg):
        self.current_pose_idx = msg.data
        
        print(f"\n-------------------")
        if self.fsm_state == "CALIB":
            print(f"\nCurrent pose index: {self.current_pose_idx}")
            self.ui.next_pose_label.setText(f"Next pose[{self.current_pose_idx}] [mm, deg]: {[round(p, 3) for p in self.pose_b_f_cmds[self.current_pose_idx]]}")
    
    def wrench_ft_b_est_callback_(self, msg):
        self.wrench_ft_b_est = np.array(msg.data)
    
    def m_est_callback_(self, msg):
        self.m_est = msg.data
        
    def r_est_callback_(self, msg):
        self.r_est = np.array(msg.data)
        
    def fsm_state_callback_(self, msg):
        self.fsm_state = msg.data
        
        print(f"\n-------------------")
        if self.fsm_state == "IDLE":
            print(f"\n[IDLE] Waiting for user input . . .")
            self.ui.reset_home_label.setText(self.reset_home_pose_text)
            self.ui.record_wrench_label.setText(self.idle_text)
            self.ui.next_pose_label.setText(self.idle_text)
            
        elif self.fsm_state == "END":
            print(f"\n[END] Calibration finished!")
            self.ui.reset_home_label.setText(self.end_of_calib_text)
            self.ui.record_wrench_label.setText(self.end_of_calib_text)
            self.ui.next_pose_label.setText(self.end_of_calib_text)
            

def main(args=None):
    global hmi_node
    rclpy.init(args=args)

    app = QApplication(sys.argv)
    HMI = QDialog()

    ui = Ui_Dialog()
    ui.setupUi(HMI)
    hmi_node = FTCalibGUI(ui=ui, 
                               )
    
    executor = MultiThreadedExecutor()
    executor.add_node(hmi_node)

    thread = Thread(target=executor.spin)
    thread.start()

    hmi_node.get_logger().info("Spinned ROS2 Node . . .")

    try:
        HMI.show()
        sys.exit(app.exec_())
    finally:
        hmi_node.get_logger().info("Shutting down ROS2 Node . . .")
        hmi_node.destroy_node()
        executor.shutdown()

if __name__ == '__main__':
    main()