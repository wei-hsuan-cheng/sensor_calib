import rclpy
from rclpy.node import Node

import numpy as np
from math import pi
from scipy.spatial.transform import Rotation 
import modern_robotics as mr
from collections import deque

import time
from datetime import datetime
import os
import csv
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import sys
from tm_msgs.msg import FeedbackState
from tm_msgs.srv import SendScript

from geometry_msgs.msg import WrenchStamped 
from tm_msgs.msg import FeedbackState 
from std_msgs.msg import String, Float64MultiArray, Int8, Float64

from tmr_utils import TMRUtils
tmr = TMRUtils()

degree = True
r2d = 180 / pi
d2r = 1 / r2d
m2mm = 1000
mm2m = 1 / 1000
ros2_ws_path = "/home/rmml01/sup_tms/tmr_ws"
DIR_datalog = ros2_ws_path + "/datalog/ft_validate"
latex_or_not = False

        
class FTValidate(Node):
    def __init__(self):
        # ROS 2 node
        self.node_name = "ft_validate"
        super().__init__(self.node_name)

        ''' ROS2 components '''
        # Arm client
        self.arm_client_ = self.create_client(SendScript, 'send_script')
        while not self.arm_client_.wait_for_service(timeout_sec = 1.0):
            self.get_logger().info('[Arm client] Service not availabe, waiting again...')
        
        # Subscribers
        self.arm_sub_ = self.create_subscription(
            FeedbackState, 
            '/feedback_states', 
            self.arm_callback_, 
            10)
        self.wrench_ft_raw_sub_ = self.create_subscription(
            WrenchStamped, 
            "/robotiq_force_torque_sensor_broadcaster/wrench", 
            self.wrench_ft_raw_callback, 
            10)
        self.wrench_ft_sub_ = self.create_subscription(
            WrenchStamped, 
            "/wrench_contact/wrench_ft", 
            self.wrench_ft_callback, 
            10)
        self.wrench_tcp_sub_ = self.create_subscription(
            WrenchStamped, 
            "/wrench_contact/wrench_tcp", 
            self.wrench_tcp_callback, 
            10)
        
        self.start_validate_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_validate_gui/start_validate_clicked", 
            self.start_validate_clicked_callback, 
            10)
        self.reset_home_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_validate_gui/reset_home_clicked", 
            self.reset_home_clicked_callback, 
            10)
        self.record_wrench_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_validate_gui/record_wrench_clicked", 
            self.record_wrench_clicked_callback, 
            10)
        self.next_pose_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_validate_gui/next_pose_clicked", 
            self.next_pose_clicked_callback, 
            10)
        
        # Publishers
        self.wrench_ft_pub_ = self.create_publisher(Float64MultiArray, '/ft_validate/wrench_ft', 10)
        self.recorded_wrench_pub_ = self.create_publisher(Float64MultiArray, '/ft_validate/recorded_wrench', 10)
        self.current_pose_pub_ = self.create_publisher(Float64MultiArray, '/ft_validate/current_pose', 10)
        self.current_pose_idx_pub_ = self.create_publisher(Int8, '/ft_validate/current_pose_idx', 10)
        self.fsm_state_pub_ = self.create_publisher(String, '/ft_validate/fsm_state', 10)


        ''' Feedback signals'''
        self.pose_b_f = np.zeros(6)
        self.wrench_ft_raw = np.zeros(6)
        self.wrench_ft = np.zeros(6)
        self.wrench_tcp = np.zeros(6)
        self.window_size = 30
        self.buffer = deque(maxlen=self.window_size) # For the moving average


        ''' Initialise validation wrenches and poses '''
        self.N = 24
        self.joint_cmds = np.array([
                                    [0, -6.22098e-06, -0, 0, 1.5708, -0],
                                    [0, 0, 6.22098e-06, -3.14159, 1.5708, -0],
                                    [0, 0, -0, -1.5708, 1.57081, -0],
                                    [-0.0003795, -0.00108867, 1.57308, -0.00470269, 1.5722, -0.00332582],
                                    [6.19185e-06, -6.22098e-06, -6.22098e-06, 0, -0, 9.69627e-06],
                                    [3.14159, 0, -0, 0, -0, 3.1416],
                                    [3.14159, 0, -0, -1.5708, 1.5708, 1.5708],
                                    [3.14159, -6.22098e-06, -0, -1.5708, -1.5708, 1.5708], # 0-7
                                    
                                    [3.14159, 0, -0, -9.69627e-06, -1.5708, -1.5708],
                                    [3.14159, 0, -0, 0, 1.57081, 1.5708],
                                    [3.1416, 0, -0, -1.5708, 1.5708, -1.5708],
                                    [3.1416, 0, -0, 1.5708, 1.5708, 1.5708], 
                                    [0, 0, -0, 0, -0, -1.5708], 
                                    [3.14159, 0, -0, 0, 9.69627e-06, 1.57081],
                                    [3.14159, -6.22098e-06, -6.22098e-06, -1.5708, 1.5708, -0],
                                    [3.14194, 0.000721633, -1.57234, 0.00324825, -1.57204, -0.00218166], # 8-15
                                    
                                    [3.1416, 0, 6.22098e-06, 0, -1.5708, 4.71239], 
                                    [3.14159, 0, 6.22098e-06, 0, -1.5708, 1.57081],
                                    [3.14159, -6.22098e-06, -0, -9.69627e-06, -1.5708, -0], # TBD
                                    [3.14159, -6.22098e-06, 6.22098e-06, 0, -1.5708, 3.14159], 
                                    [4.71239, 0, -0, 0, -1.5708, 4.71239], 
                                    [4.71239, 0, -0, -9.69627e-06, -1.57079, 1.5708], 
                                    [4.71239, 0, -0, -9.69627e-06, -1.5708, 3.14159], 
                                    [4.71239, 0, 6.22098e-06, 0, -1.5708, -0], # 16-23
                                    ]) * r2d # [deg]
        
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

        if len(self.joint_cmds) != len(self.pose_b_f_cmds) or len(self.joint_cmds) != self.N:
            print(f"\n[Error] Number of joint and pose commands should be N = {self.N}.")
            sys.exit()

        self.current_pose_idx = 0
        self.recorded_wrench_ft_raw = []
        self.recorded_wrench_ft = []
        self.recorded_wrench_tcp = []
        self.recorded_pose_b_f = []

        # System params
        self.g_b = np.array([0, 0, -9.80665]) # [m/s^2]

        # Calibration results
        self.m_est = 1.3694218277109547
        self.r_est = np.array([0.014735965911666857, 0.008872545235662947, 0.04373411811954338])


        ''' Data logging '''
        # Log the recorded wrenches and poses
        filename_record = f"{DIR_datalog}/" + datetime.now().strftime(self.node_name + "_record_%Y-%m-%d_%H-%M-%S") + ".csv"
        save_data_record = open(filename_record, 'w')
        self.writer_record = csv.writer(save_data_record) # create csv writer
        heading_row_record = [
                              'pose_idx',
                              'wrench_ft_raw_x', 'wrench_ft_raw_y', 'wrench_ft_raw_z', 'wrench_ft_raw_Rx', 'wrench_ft_raw_Ry', 'wrench_ft_raw_Rz',
                              'wrench_ft_x', 'wrench_ft_y', 'wrench_ft_z', 'wrench_ft_Rx', 'wrench_ft_Ry', 'wrench_ft_Rz',
                              'wrench_tcp_x', 'wrench_tcp_y', 'wrench_tcp_z', 'wrench_tcp_Rx', 'wrench_tcp_Ry', 'wrench_tcp_Rz',
                              'pose_b_f_x', 'pose_b_f_y', 'pose_b_f_z', 'pose_b_f_Rx', 'pose_b_f_Ry', 'pose_b_f_Rz',
                             ]
        self.writer_record.writerow(heading_row_record)

        # # Log the validation result
        # filename_result = f"{DIR_datalog}/" + datetime.now().strftime(self.node_name + "_result_%Y-%m-%d_%H-%M-%S") + ".csv"
        # save_data_result = open(filename_result, 'w')
        # self.writer_result = csv.writer(save_data_result) # create csv writer
        # heading_row_result = [
        #                       'wrench_ft_b_est_x', 'wrench_ft_b_est_y', 'wrench_ft_b_est_z', 'wrench_ft_b_est_Rx', 'wrench_ft_b_est_Ry', 'wrench_ft_b_est_Rz',
        #                       'm_est',
        #                       'r_est_x', 'r_est_y', 'r_est_z',
        #                      ]
        # self.writer_result.writerow(heading_row_result)
        
        ''' Plot settings '''
        self.plotting_style = {
                            "text.usetex": latex_or_not,
                            "font.family": "serif",
                            "axes.facecolor": "white",
                            "axes.labelcolor": "black",
                            "axes.titlecolor": "black",
                            "figure.facecolor": "white",
                            "legend.labelcolor": "black",
                            "xtick.labelcolor": "black",
                            "ytick.labelcolor": "black",
                            "grid.color": "#707070"
                        }
        self.f_error_plot_path = f"{DIR_datalog}/{self.node_name}_f_error_plot.pdf"
        self.tau_error_plot_path = f"{DIR_datalog}/{self.node_name}_tau_error_plot.pdf"


        ''' FSM satates '''
        # Flags
        self.arm_sub_flag = 0
        self.wrench_ft_raw_flag = 0
        self.wrench_ft_flag = 0
        self.wrench_tcp_flag = 0
        self.record_wrench_flag = 0

        # States
        self.fsm_state = "IDLE" # "IDLE", "VALIDATE", "END"

        print(f"\n---------- Start F-T validation ----------")
        # Starting pose at the beginning
        print(f"\nResetting the to pose[{self.current_pose_idx}] [mm, deg] = {self.pose_b_f_cmds[self.current_pose_idx].tolist()}.")
        joint_cmd, pose_b_f_cmd = [self.joint_cmds[self.current_pose_idx]], [self.pose_b_f_cmds[self.current_pose_idx]]
        

        ''' Send pose command '''
        self.StopContinueVmode()
        self.StopAndClearBuffer()
        self.Jmotions(joint_cmd)
        print(f"\n[IDLE] Waiting for user input...")
            

    ''' Self-defined functions '''
    def ToStr(self, array):
        return ", ".join(str(array_num) for array_num in array)
    
    def StopAndClearBuffer(self):
        self.send_script("StopAndClearBuffer()")
        print(f"\nStopAndClearBuffer")
    
    def StopContinueVmode(self):
        self.send_script("StopContinueVmode()")
        print(f"\nStopContinueVmode")
    
    def MoveJoint(self, Jpose):
        self.send_script("PTP(\"JPP\"," + self.ToStr(Jpose) + ",20,50,100,false)")
       
    def Jmotions(self, cmd_Jpose):
        for i in range(len(cmd_Jpose)):
            self.MoveJoint(cmd_Jpose[i])

    def MoveCartesian(self, Cpose):
        self.send_script("PTP(\"CPP\"," + self.ToStr(Cpose) + ",24,500,100,false)") # TCP Speed = 55 [mm/s] / 5 %, 110 [mm/s] / 10 %
    
    def Cmotions(self, cmd_Cpose):
        for i in range(len(cmd_Cpose)):
            self.MoveCartesian(cmd_Cpose[i])
        
    def compute_wrench_residual_mean_std(self, recorded_wrench_ft, recorded_wrench_tcp):
        ''' Calculate the mean and standard deviation of the wrench residual along each axis '''
        wrench_ft_residual_mean = np.array([np.mean(recorded_wrench_ft[:, i]) for i in range(6)])
        wrench_ft_residual_std = np.array([np.sqrt(np.mean((recorded_wrench_ft[:, i]) ** 2) / self.N) for i in range(6)])
        print(f"\nwrench_ft_residual_mean [N, Nm]: {[round(mean, 3) for mean in wrench_ft_residual_mean]}")
        print(f"\nwrench_ft_residual_std [N, Nm]: {[round(std, 3) for std in wrench_ft_residual_std]}")
        
        wrench_ft_residual_mean = np.array([np.mean(recorded_wrench_tcp[:, i]) for i in range(6)])
        wrench_tcp_residual_std = np.array([np.sqrt(np.mean((recorded_wrench_tcp[:, i]) ** 2) / self.N) for i in range(6)])
        print(f"\nwrench_tcp_residual_mean [N, Nm]: {[round(mean, 3) for mean in wrench_ft_residual_mean]}")
        print(f"\nwrench_tcp_residual_std [N, Nm]: {[round(std, 3) for std in wrench_tcp_residual_std]}")
        
        
        
    def plot_wrench_ft_error(self, f_raw_data, f_calibrated_data, force_or_torque, plot_path, circle_size=25):
        ''' Plot the wrench (force/torque) error '''
        # Setting Plot Styles
        plt.rcParams.update(self.plotting_style)

        # Create the Plot
        fig = plt.figure()
        plot_num = 3
        gs = gridspec.GridSpec(plot_num, 1, height_ratios=np.ones(plot_num))
        data_idx = np.arange(0, self.N)
        
        axes = []
        legends = [r'$\mathcal{F}_{\mathrm{FT},raw}$ (raw measurement)', r'$\mathcal{F}_{\mathrm{FT}}$ (calibrated signal)']
        colors = ['r', 'b']  # Colors for scatter and line plot
        y_labels = [r"$f_x$ [N]", r"$f_y$ [N]", r"$f_z$ [N]"] if force_or_torque == "force" else [r"$\tau_x$ [Nm]", r"$\tau_y$ [Nm]", r"$\tau_z$ [Nm]"]
        title_name = r'Force (raw v.s. calibrated) [N]' if force_or_torque == "force" else r'Torque (raw v.s. calibrated) [Nm]'
        
        # Create subplots and plot data using a loop
        for i in range(plot_num):
            ax = fig.add_subplot(gs[i])
            axes.append(ax)
            
            ax.scatter(data_idx, f_raw_data[:, i], color=colors[0], s=circle_size, zorder=3, label=None)
            ax.scatter(data_idx, f_calibrated_data[:, i], color=colors[1], s=circle_size, zorder=3, label=None)
            ax.plot(data_idx, f_calibrated_data[:, i], color=colors[1], linewidth=2.0, label=None)
            
            # Draw line segments from raw data to calibrated data
            for j in range(len(data_idx)):
                ax.plot([data_idx[j], data_idx[j]], [f_raw_data[j, i], f_calibrated_data[j, i]], color='gray', linestyle='--', linewidth=1.5)


            ax.set_xlim(data_idx[0], data_idx[-1])
            # ax.set_ylim(0.5 * max(f_calibrated_data[:, i]), 1.5 * max(f_calibrated_data[:, i]))
            ax.set_ylabel(y_labels[i])
            
            ax.grid()
            ax.legend(loc="upper right", fontsize=9)
        
        # Set title and legend for the first subplot
        axes[0].set_title(title_name)
        axes[0].legend([legends[0], legends[1]], loc='upper right', fontsize=9)
            
        # Disable x-tick labels for all but the last subplot
        for ax in axes[:-1]:
            ax.set_xticklabels([])
            
        # Set x-axis label for the last subplot
        axes[-1].set_xlabel("Wrench/Pose Data Index")
            
        # Save the figure
        plt.tight_layout()
        plt.savefig(plot_path, format='pdf', dpi=300)
        print(f"{force_or_torque} error plot saved to {plot_path}.")

        plt.close(fig)  # Close the figure to free memory
    
    def validate_force(self, recorded_wrench_ft_raw, recorded_wrench_ft, recorded_wrench_tcp):
        ''' 
        Validate force error (raw signal v.s. calibrated signal)
        ''' 
        self.plot_wrench_ft_error(recorded_wrench_ft_raw[:, :3], recorded_wrench_ft[:, :3], "force", self.f_error_plot_path)

    def validate_torque(self, recorded_wrench_ft_raw, recorded_wrench_ft, recorded_wrench_tcp):
        ''' 
        Validate torque error (raw signal v.s. calibrated signal)
        '''
        self.plot_wrench_ft_error(recorded_wrench_ft_raw[:, 3:], recorded_wrench_ft[:, 3:], "torque", self.tau_error_plot_path)
    
    def start_cailb(self):
        if self.fsm_state != "END":
            self.fsm_state = "VALIDATE"
            print(f"\n[START] Validation started!")
    
    def reset_home(self):
        # Reset robot arm to home pose and reset the current pose index
        print(f"\nResetting the to pose[0] [mm, deg] = {self.pose_b_f_cmds[0].tolist()}.")
        joint_cmd, pose_b_f_cmd = [self.joint_cmds[0]], [self.pose_b_f_cmds[0]]
        self.current_pose_idx = 0

        ''' Send pose command '''
        self.StopContinueVmode()
        self.StopAndClearBuffer()
        self.Jmotions(joint_cmd)

        # Set state to IDLE and clear recorded wrenches
        self.fsm_state = "IDLE"
        print(f"\n[IDLE] Waiting for user input...")
        self.recorded_wrench_ft_raw = []
        self.recorded_wrench_ft = []
        self.recorded_wrench_tcp = []
        self.recorded_pose_b_f = []

        # Not yet recorded wrench
        self.record_wrench_flag == 0

    def record_wrench(self):
        if self.fsm_state == "IDLE":
            print(f"\nPlease start the validation first.")
            
        elif self.fsm_state == "END":
            print(f"\n[END] Validation finished!")
            
        elif self.fsm_state == "VALIDATE" and self.record_wrench_flag == 0:
            # Push back the recorded wrench and pose
            self.recorded_wrench_ft_raw.append(self.wrench_ft_raw)
            self.recorded_wrench_ft.append(self.wrench_ft)
            self.recorded_wrench_tcp.append(self.wrench_tcp)
            self.recorded_pose_b_f.append(self.pose_b_f_cmds[self.current_pose_idx])
            
            print(f"\nRecord")
            print(f"\nwrench_ft_raw = {self.wrench_ft_raw.tolist()},")
            print(f"\nwrench_ft = {self.wrench_ft.tolist()},")
            print(f"\nwrench_tcp = {self.wrench_tcp.tolist()} at")
            print(f"\npose_cmd[{self.current_pose_idx}] = {self.pose_b_f_cmds[self.current_pose_idx].tolist()},")
            print(f"\npose_m[{self.current_pose_idx}] = {self.pose_b_f.tolist()}.")

            # Log records into csv file
            data_record = [
                           self.current_pose_idx,
                           self.wrench_ft_raw[0], self.wrench_ft_raw[1], self.wrench_ft_raw[2], self.wrench_ft_raw[3], self.wrench_ft_raw[4], self.wrench_ft_raw[5],
                           self.wrench_ft[0], self.wrench_ft[1], self.wrench_ft[2], self.wrench_ft[3], self.wrench_ft[4], self.wrench_ft[5],
                           self.wrench_tcp[0], self.wrench_tcp[1], self.wrench_tcp[2], self.wrench_tcp[3], self.wrench_tcp[4], self.wrench_tcp[5],
                           self.pose_b_f_cmds[self.current_pose_idx, 0], self.pose_b_f_cmds[self.current_pose_idx, 1], self.pose_b_f_cmds[self.current_pose_idx, 2], self.pose_b_f_cmds[self.current_pose_idx, 3], self.pose_b_f_cmds[self.current_pose_idx, 4], self.pose_b_f_cmds[self.current_pose_idx, 5],
                          ]
            self.writer_record.writerow(data_record)

            # Publish the recorded wrench, current pose and current pose index
            self.recorded_wrench_pub_.publish(Float64MultiArray(data=self.wrench_ft))
            self.current_pose_pub_.publish(Float64MultiArray(data=self.pose_b_f_cmds[self.current_pose_idx]))
            self.current_pose_idx_pub_.publish(Int8(data=self.current_pose_idx))

            # Already recorded wrench
            self.record_wrench_flag = 1

            # If achieved the all validation poses, end the validation process
            if self.current_pose_idx == self.N - 1:
                self.fsm_state = "END"
                print(f"\n[END] Validation finished! Totally recorded {len(self.recorded_wrench_ft)} wrenches (bias removed) and {len(self.recorded_pose_b_f)} poses.")
                
                # Compute bias, equivalent mass, and equivalent center of mass
                print(f"\n---------- F-T validation results ----------")
                # print(f"\nrecorded_wrench_ft_raw [N, Nm]:\n{self.recorded_wrench_ft_raw}")
                # print(f"\nrecorded_wrench_ft [N, Nm]:\n{self.recorded_wrench_ft}")
                # print(f"\nrecorded_wrench_tcp [N, Nm]:\n{self.recorded_wrench_tcp}")
                
                self.compute_wrench_residual_mean_std(self.recorded_wrench_ft, self.recorded_wrench_tcp)
                self.validate_force(self.recorded_wrench_ft_raw, self.recorded_wrench_ft, self.recorded_wrench_tcp)
                self.validate_torque(self.recorded_wrench_ft_raw, self.recorded_wrench_ft, self.recorded_wrench_tcp)
                
                print(f"\n---------- Resetting to home pose ----------")
                # Reset robot arm to home pose and reset the current pose index
                print(f"\nResetting the to pose[0] [mm, deg] = {self.pose_b_f_cmds[0].tolist()}.")
                joint_cmd, pose_b_f_cmd = [self.joint_cmds[0]], [self.pose_b_f_cmds[0]]
                self.current_pose_idx = 0

                ''' Send pose command '''
                self.StopContinueVmode()
                self.StopAndClearBuffer()
                self.Jmotions(joint_cmd)
                print(f"\n--------------------------------------------")
                sys.exit()
                
            else:
                # Ready to move on to next pose, update pose index for next pose
                self.current_pose_idx += 1
    
    def next_pose(self):
        if self.record_wrench_flag == 0:
            print(f"\nPlease record the wrench before moving to the next pose.")

        elif self.fsm_state == "VALIDATE" and self.record_wrench_flag == 1:
            # Move to next pose
            print(f"\nMove to the next pose[{self.current_pose_idx}] = {self.pose_b_f_cmds[self.current_pose_idx].tolist()}.")
            joint_cmd, pose_b_f_cmd = [self.joint_cmds[self.current_pose_idx]], [self.pose_b_f_cmds[self.current_pose_idx]]

            ''' Send pose command '''
            self.Jmotions(joint_cmd)

            # Publish the current pose and pose index
            self.current_pose_pub_.publish(Float64MultiArray(data=self.pose_b_f_cmds[self.current_pose_idx]))
            # self.current_pose_pub_.publish(Float64MultiArray(data=self.pose_b_f))
            self.current_pose_idx_pub_.publish(Int8(data=self.current_pose_idx))

            # Not yet recorded wrench
            self.record_wrench_flag = 0


    ''' Client and subscriber for command and feedback '''
    def send_script(self, script):
        move_cmd = SendScript.Request()
        move_cmd.script = script
        self.arm_client_.call_async(move_cmd)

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

    def wrench_ft_raw_callback(self, msg):
        self.wrench_ft_raw = np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z, 
                                       msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z])
        self.wrench_ft_raw_flag = 1
        
    def wrench_ft_callback(self, msg):
        self.wrench_ft = np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z, 
                                                msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z])

        # Publish wrench_ft
        self.wrench_ft_pub_.publish(Float64MultiArray(data=self.wrench_ft))
        self.wrench_ft_flag = 1
    
    def wrench_tcp_callback(self, msg):
        self.wrench_tcp = np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z, 
                                                msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z])
        self.wrench_tcp_flag = 1
    
    def check_subscriber_flags(self):
        if np.array([self.arm_sub_flag, self.wrench_ft_raw_flag, self.wrench_ft_flag, self.wrench_tcp_flag]).all() != 0:
            return True
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
            return False
        
    def start_validate_clicked_callback(self, msg):
        if self.check_subscriber_flags():
            self.start_cailb()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")

    def reset_home_clicked_callback(self, msg):
        if self.check_subscriber_flags():
            self.reset_home()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")

    def record_wrench_clicked_callback(self, msg):
        if self.check_subscriber_flags():
            self.record_wrench()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
        
    def next_pose_clicked_callback(self, msg):
        if self.check_subscriber_flags():
            self.next_pose()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
        

def main(args=None):
    rclpy.init()
    node = FTValidate()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown() 
        

if __name__ == '__main__':
    main()