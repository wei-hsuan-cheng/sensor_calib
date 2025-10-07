from gui_hand_eye_calib_241216 import Ui_Dialog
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


class HandEyeCalibGUI(Node):
    def __init__(self, 
                    ui, 
                    ):
        super().__init__("hand_eye_calib_gui")
        
        self.ui = ui
        
        ''' Initialise ROS2 and PyQt components '''
        self.init_ros2_components()
        self.init_connections_()
                
        self.image_idx = 0
        
        ''' FSM states '''
        # States
        self.fsm_state = "IDLE" # "IDLE", "CALIB", "END"
        
        
    def init_ros2_components(self):
        # Subscribers
        self.arm_sub_ = self.create_subscription(FeedbackState, '/feedback_states', self.arm_callback_, 10)
        self.image_idx_sub_ = self.create_subscription(Int8, '/hand_eye_calib/image_idx', self.image_idx_callback_, 10)
        self.fsm_state_sub_ = self.create_subscription(String, '/hand_eye_calib/fsm_state', self.fsm_state_callback_, 10)

        # Publishers
        self.start_calib_clicked_pub_ = self.create_publisher(String, "/hand_eye_calib_gui/start_calib_clicked", 10)
        self.record_image_pose_clicked_pub_ = self.create_publisher(String, "/hand_eye_calib_gui/record_image_pose_clicked", 10)

    def init_connections_(self):                
        # Buttons for hand-eye calib
        self.ui.start_calib.clicked.connect(self.start_calib_callback_)
        self.ui.record_image_pose.clicked.connect(self.record_image_pose_callback_)

    def start_calib_callback_(self):
        # Publish to hand_eye_calib node
        self.start_calib_clicked_pub_.publish(String(data="start_calib"))
            
    def record_image_pose_callback_(self):
        # Publish to hand_eye_calib node
        self.record_image_pose_clicked_pub_.publish(String(data="record_image_pose"))         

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
            
    def image_idx_callback_(self, msg):
        self.image_idx = msg.data
        
        print(f"\n-------------------")
        print(f"\nimage_idx = {self.image_idx}")
        self.ui.record_image_pose_label.setText(f"Recorded image and pose idx: {self.image_idx}.")
    
        
    def fsm_state_callback_(self, msg):
        self.fsm_state = msg.data
        
        print(f"\n-------------------")
        print(f"\nfsm_state = {self.fsm_state}")

def main(args=None):
    global hmi_node
    rclpy.init(args=args)

    app = QApplication(sys.argv)
    HMI = QDialog()

    ui = Ui_Dialog()
    ui.setupUi(HMI)
    hmi_node = HandEyeCalibGUI(ui=ui, 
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