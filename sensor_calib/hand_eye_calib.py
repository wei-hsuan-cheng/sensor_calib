import os, sys
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
import threading
from sensor_msgs.msg import Image
from std_msgs.msg import Int8MultiArray, Float64MultiArray, String
import csv
import cv2 as cv
from datetime import datetime
import time
from cv_bridge import CvBridge, CvBridgeError

from collections import deque
import numpy as np
from eih_calib_utils import compute_pose_f_cam, ReadImage
from tmr_utils import TMRUtils

tmr = TMRUtils()

from tm_msgs.msg import *
from tm_msgs.srv import *

degree = True
r2d = 180 / np.pi
d2r = 1 / r2d
m2mm = 1000
mm2m = 1 / 1000
DIR_datalog = "/home/rmml01/sup_tms/tmr_ws/datalog/hand_eye_calib"

date = "250408/"
path_out_rgb = DIR_datalog + "/calib_caps/" + date + "caps_eih_d435/rgb_eih_d435/rgb_eih_d435_{}.png"

class HandEyeCalib(Node):
    def __init__(self):
        # ROS 2 node
        self.node_name = "hand_eye_calib"
        super().__init__(self.node_name)

        ''' ROS2 components '''
        # Subscribers
        self.arm_sub_ = self.create_subscription(FeedbackState, '/feedback_states', self.arm_callback_, 10)
        self.cam_sub_ = self.create_subscription(Image, '/d435/color/image_raw', self.cam_callback_, 10)
        self.start_calib_clicked_sub_ = self.create_subscription(String, "/hand_eye_calib_gui/start_calib_clicked", self.start_calib_clicked_callback, 10)
        self.record_image_pose_clicked_sub_ = self.create_subscription(String, '/hand_eye_calib_gui/record_image_pose_clicked', self.record_image_pose_clicked_callback_, 10)
        
        # Publishers
        self.image_idx_pub_ = self.create_publisher(Int8MultiArray, '/hand_eye_calib/image_idx', 10)
        self.pose_f_cam_pub_ = self.create_publisher(Float64MultiArray, '/hand_eye_calib/pose_f_cam', 10)
        self.fsm_state_pub_ = self.create_publisher(String, '/hand_eye_calib/fsm_state', 10)
        
        ''' Feedback signals'''
        self.pose_b_f = np.zeros(6) # [mm, deg]
        self.pose_f_cam = np.zeros(6) # [mm, deg]
         
        # Create a CvBridge
        self.bridge = CvBridge()
        
        
        ''' Initialise calibration images and poses '''
        # self.N = 15
        self.N = 10
        # self.N = 5
        self.image_idx = 0
        self.raw_image = []
        self.raw_image_cv2 = []
        
        # Recorded poses
        self.recorded_poses = deque(maxlen=self.N)
        
        
        ''' Data logging '''
        # Log the recorded calibration poses
        self.filename_record = f"{DIR_datalog}/" + datetime.now().strftime(self.node_name + "_record_%Y-%m-%d_%H-%M-%S") + ".csv"
        save_data_record = open(self.filename_record, 'w')
        self.writer_record = csv.writer(save_data_record) # create csv writer
        heading_row = [
                        'pose_idx',
                        'x_m','y_m','z_m','Rx_m','Ry_m','Rz_m', 
                      ]
        self.writer_record.writerow(heading_row)
        
        # Log the calibration result
        filename_result = f"{DIR_datalog}/" + datetime.now().strftime(self.node_name + "_result_%Y-%m-%d_%H-%M-%S") + ".csv"
        save_data_result = open(filename_result, 'w')
        self.writer_result = csv.writer(save_data_result) # create csv writer
        heading_row_result = [
                              'pose_f_cam_x [mm, deg]', 'pose_f_cam_y [mm, deg]', 'pose_f_cam_z [mm, deg]', 'pose_f_cam_Rx [mm, deg]', 'pose_f_cam_Ry [mm, deg]', 'pose_f_cam_Rz [mm, deg]',
                              'pose_f_cam_x [m, rad]', 'pose_f_cam_y [m, rad]', 'pose_f_cam_z [m, rad]', 'pose_f_cam_Rx [m, rad]', 'pose_f_cam_Ry [m, rad]', 'pose_f_cam_Rz [m, rad]',
                              'pos_quat_f_cam_x [m, quat]', 'pos_quat_f_cam_y [m, quat]', 'pos_quat_f_cam_z [m, quat]', 'pos_quat_f_cam_qw [m, quat]', 'pos_quat_f_cam_qx [m, quat]', 'pos_quat_f_cam_qy [m, quat]', 'pos_quat_f_cam_qz [m, quat]', 
                             ]
        self.writer_result.writerow(heading_row_result)
        
        
        ''' FSM satates '''
        # Flags
        self.arm_sub_flag = 0
        self.image_flag = 0
        
        # States
        self.fsm_state = "IDLE" # "IDLE", "CALIB", "END"

        print(f"\n---------- Start hand-eye calibration (recording images and poses) ----------")

        # print(f"\n--------------------------------------------------")
        # print(f"\n---------- Hand-eye calibration results ----------")
        # print(f"\n--------------------------------------------------")
        # self.pose_f_cam, self.pose_f_cam_meter_rad, self.pos_quat_f_cam_meter = self.compute_calib_result()
        
        # # Log result into csv file
        # data_result = [
        #                 self.pose_f_cam[0], self.pose_f_cam[1], self.pose_f_cam[2], self.pose_f_cam[3], self.pose_f_cam[4], self.pose_f_cam[5],
        #                 self.pose_f_cam_meter_rad[0], self.pose_f_cam_meter_rad[1], self.pose_f_cam_meter_rad[2], self.pose_f_cam_meter_rad[3], self.pose_f_cam_meter_rad[4], self.pose_f_cam_meter_rad[5],
        #                 self.pos_quat_f_cam_meter[0], self.pos_quat_f_cam_meter[1], self.pos_quat_f_cam_meter[2], self.pos_quat_f_cam_meter[3], self.pos_quat_f_cam_meter[4], self.pos_quat_f_cam_meter[5], self.pos_quat_f_cam_meter[6],
        #                 ]
        # self.writer_result.writerow(data_result)
        # sys.exit()
        

    def compute_calib_result(self):
        # Camera intrinsics (D435)
        fx, fy, cx, cy = 604.913, 604.633, 317.603, 242.478
        camera_mat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        camera_distort = np.zeros((1, 5))

        print(f"\nComputing pose_f_cam using {self.N} poses...")

        

        # # Load poses from CSV
        # poses = []

        # # poses_data_name = "/hand_eye_calib_record_2024-12-26_13-32-37.csv"
        # # path_poses = DIR_datalog + poses_data_name
        # # with open(path_poses, "r") as f:
        # #     reader = csv.reader(f)
        # #     next(reader)  # Skip header
        # #     for row in reader:
        # #         poses.append([float(x) for x in row[1:]])  # skip idx column

        # with open(self.filename_record, "r") as f:
        #     reader = csv.reader(f)
        #     next(reader)  # Skip header
        #     for row in reader:
        #         poses.append([float(x) for x in row[1:]])  # skip idx column

        # pose_b_f = np.array(poses)
        # pose_b_f = pose_b_f[:self.N]
        
        
        # Recorded poses
        # pose_b_f = self.recorded_poses[:self.N]
        pose_b_f = self.recorded_poses
        print(f"\nNumber of recorded poses: {len(pose_b_f)}")

        # Convert poses to SE(3)
        Ts_b_f = [tmr.R6Pose2SE3(pose) for pose in pose_b_f]
        Ts_b_f = np.stack(Ts_b_f, axis=0)

        # Load images
        imgs = [ReadImage(path_out_rgb.format(i)) for i in range(self.N)]


        ''' Call calibration function '''
        print(f"\n[INFO] Computing pose_f_cam...")
        T_f_cam = compute_pose_f_cam(camera_mat, camera_distort, Ts_b_f, imgs)


        ''' Hand-eye calibration result '''
        # Convert to other representations
        zyxEuler_f_cam = tmr.Rot2zyxEuler(T_f_cam[:3, :3])
        p_f_cam = T_f_cam[:3, 3]

        pose_f_cam = np.array([*p_f_cam, zyxEuler_f_cam[2], zyxEuler_f_cam[1], zyxEuler_f_cam[0]])

        pose_f_cam_meter_rad = pose_f_cam.copy()
        pose_f_cam_meter_rad[0:3] *= mm2m
        pose_f_cam_meter_rad[3:6] *= d2r

        pos_quat_f_cam = tmr.R6Pose2PosQuat(pose_f_cam)
        pos_quat_f_cam_meter = pos_quat_f_cam.copy()
        pos_quat_f_cam_meter[0:3] *= mm2m
    
        print(f"\n[Result] pose_f_cam [mm, deg] = \n {pose_f_cam.tolist()}")
        print(f"\n[Result] pose_f_cam [m, rad] = \n {pose_f_cam_meter_rad.tolist()}")
        print(f"\n[Result] pos_quat_f_cam [m, quat] = \n {pos_quat_f_cam_meter.tolist()}")

        return pose_f_cam, pose_f_cam_meter_rad, pos_quat_f_cam_meter

    
    def start_cailb(self):
        if self.fsm_state != "END":
            self.fsm_state = "CALIB"
            print(f"\n[START] Calibration started!")

    def record_image_pose(self):
        if self.fsm_state == "IDLE":
            print(f"\nPlease start the calibration first.")
            
        elif self.fsm_state == "END":
            print(f"\n[END] Calibration finished!")
            
        elif self.fsm_state == "CALIB":
            # Record color image
            cv.imwrite(path_out_rgb.format(self.image_idx), self.raw_image_cv2)
            print(f"\nSave image at {path_out_rgb.format(self.image_idx)}")
            
            # Record pose
            recorded_pose = [
                           self.image_idx,
                           self.pose_b_f[0], self.pose_b_f[1], self.pose_b_f[2], self.pose_b_f[3], self.pose_b_f[4], self.pose_b_f[5],
                          ]
            self.writer_record.writerow(recorded_pose)
            print(f"\nrecorded_pose{self.image_idx} = {recorded_pose}")
            
            # Recorded poses
            self.recorded_poses.append(self.pose_b_f)
            
            # Publish the image index
            self.image_idx_pub_.publish(Int8MultiArray(data=[self.image_idx]))
                   
            # If achieved the all calibration poses, end the calibration process
            if self.image_idx == self.N - 1:
                self.fsm_state = "END"
                print(f"\n[END] Recorded totally {self.N} images and poses.")
                print(f"\n---------- End hand-eye calibration (recording images and poses) ----------")

                print(f"\n--------------------------------------------------")
                print(f"\n---------- Hand-eye calibration results ----------")
                print(f"\n--------------------------------------------------")
                self.pose_f_cam, self.pose_f_cam_meter_rad, self.pos_quat_f_cam_meter = self.compute_calib_result()

                
                # Log result into csv file
                data_result = [
                                self.pose_f_cam[0], self.pose_f_cam[1], self.pose_f_cam[2], self.pose_f_cam[3], self.pose_f_cam[4], self.pose_f_cam[5],
                                self.pose_f_cam_meter_rad[0], self.pose_f_cam_meter_rad[1], self.pose_f_cam_meter_rad[2], self.pose_f_cam_meter_rad[3], self.pose_f_cam_meter_rad[4], self.pose_f_cam_meter_rad[5],
                                self.pos_quat_f_cam_meter[0], self.pos_quat_f_cam_meter[1], self.pos_quat_f_cam_meter[2], self.pos_quat_f_cam_meter[3], self.pos_quat_f_cam_meter[4], self.pos_quat_f_cam_meter[5], self.pos_quat_f_cam_meter[6],
                                ]
                self.writer_result.writerow(data_result)

                # Publish the pose_f_cam
                msg_pose_f_cam = Float64MultiArray(data=self.pose_f_cam.tolist())
                self.pose_f_cam_pub_.publish(msg_pose_f_cam)
                
                sys.exit()
                
            else:
                # Ready to move on to next pose, update pose index for next pose
                self.image_idx += 1
        
        
    ''' Client and subscriber for command and feedback '''
    def arm_callback_(self, msg):   
        # Pose feedback
        self.x_m = msg.tool_pose[0] * m2mm # [mm]
        self.y_m = msg.tool_pose[1] * m2mm # [mm]
        self.z_m = msg.tool_pose[2] * m2mm # [mm]
        self.Rx_m = tmr.ConstrainedAngle(msg.tool_pose[3] * r2d, degree) # [deg]
        self.Ry_m = tmr.ConstrainedAngle(msg.tool_pose[4] * r2d, degree)# [deg]
        self.Rz_m = tmr.ConstrainedAngle(msg.tool_pose[5] * r2d, degree)# [deg]  
        self.pose_b_f = np.array([self.x_m, self.y_m, self.z_m, self.Rx_m, self.Ry_m, self.Rz_m]) # [mm] [deg]
        
        self.arm_sub_flag = 1
        
    def cam_callback_(self, msg_image):
        self.raw_image = msg_image
        image = self.bridge.imgmsg_to_cv2(msg_image)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        self.raw_image_cv2 = image
        
        self.image_flag = 1
        
    def start_calib_clicked_callback(self, msg):
        if np.array([self.arm_sub_flag, self.image_flag]).all() != 0:
            self.start_cailb()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
            
    def record_image_pose_clicked_callback_(self, msg):
        if np.array([self.arm_sub_flag, self.image_flag]).all() != 0:
            self.record_image_pose()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
    

def main(args=None):
    rclpy.init()
    node = HandEyeCalib()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown() 

if __name__ == '__main__':
    main()

    


