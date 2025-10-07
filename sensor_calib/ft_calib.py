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
DIR_datalog = ros2_ws_path + "/datalog/ft_calib"

        
class FTCalib(Node):
    def __init__(self):
        # ROS 2 node
        self.node_name = "ft_calib"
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
        self.wrench_ft_sub_ = self.create_subscription(
            WrenchStamped, 
            "/robotiq_force_torque_sensor_broadcaster/wrench", 
            self.wrench_ft_callback, 
            10)
        
        self.start_calib_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_calib_gui/start_calib_clicked", 
            self.start_calib_clicked_callback, 
            10)
        self.reset_home_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_calib_gui/reset_home_clicked", 
            self.reset_home_clicked_callback, 
            10)
        self.record_wrench_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_calib_gui/record_wrench_clicked", 
            self.record_wrench_clicked_callback, 
            10)
        self.next_pose_clicked_sub_ = self.create_subscription(
            String, 
            "/ft_calib_gui/next_pose_clicked", 
            self.next_pose_clicked_callback, 
            10)
        
        # Publishers
        self.wrench_ft_m_mavg_pub_ = self.create_publisher(Float64MultiArray, '/ft_calib/wrench_ft_m_mavg', 10)
        self.recorded_wrench_pub_ = self.create_publisher(Float64MultiArray, '/ft_calib/recorded_wrench', 10)
        self.current_pose_pub_ = self.create_publisher(Float64MultiArray, '/ft_calib/current_pose', 10)
        self.current_pose_idx_pub_ = self.create_publisher(Int8, '/ft_calib/current_pose_idx', 10)
        self.wrench_ft_bias_est_pub_ = self.create_publisher(Float64MultiArray, '/ft_calib/wrench_ft_bias_est', 10)
        self.m_est_pub_ = self.create_publisher(Float64, '/ft_calib/m_est', 10)
        self.r_est_pub_ = self.create_publisher(Float64MultiArray, '/ft_calib/r_est', 10)
        self.fsm_state_pub_ = self.create_publisher(String, '/ft_calib/fsm_state', 10)


        ''' Feedback signals'''
        self.pose_b_f = np.zeros(6)
        self.wrench_ft_m = np.zeros(6)
        self.window_size = 30
        self.buffer = deque(maxlen=self.window_size) # For the moving average
        self.wrench_ft_m_mavg = np.zeros(6)


        ''' Initialise calibration wrenches and poses '''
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
        self.recorded_wrench_ft = []
        self.recorded_pose_b_f = []

        # System params
        self.g_b = np.array([0, 0, -9.80665]) # [m/s^2]

        # Calibration results
        self.wrench_ft_bias_est = np.zeros(6)
        self.m_est = 0.0
        self.r_est = np.zeros(3)


        ''' Data logging '''
        # Log the recorded wrenches and poses
        filename_record = f"{DIR_datalog}/" + datetime.now().strftime(self.node_name + "_record_%Y-%m-%d_%H-%M-%S") + ".csv"
        save_data_record = open(filename_record, 'w')
        self.writer_record = csv.writer(save_data_record) # create csv writer
        heading_row_record = [
                              'pose_idx',
                              'wrench_ft_m_x', 'wrench_ft_m_y', 'wrench_ft_m_z', 'wrench_ft_m_Rx', 'wrench_ft_m_Ry', 'wrench_ft_m_Rz',
                              'pose_b_f_x', 'pose_b_f_y', 'pose_b_f_z', 'pose_b_f_Rx', 'pose_b_f_Ry', 'pose_b_f_Rz',
                             ]
        self.writer_record.writerow(heading_row_record)

        # Log the calibration result
        filename_result = f"{DIR_datalog}/" + datetime.now().strftime(self.node_name + "_result_%Y-%m-%d_%H-%M-%S") + ".csv"
        save_data_result = open(filename_result, 'w')
        self.writer_result = csv.writer(save_data_result) # create csv writer
        heading_row_result = [
                              'wrench_ft_b_est_x', 'wrench_ft_b_est_y', 'wrench_ft_b_est_z', 'wrench_ft_b_est_Rx', 'wrench_ft_b_est_Ry', 'wrench_ft_b_est_Rz',
                              'm_est',
                              'r_est_x', 'r_est_y', 'r_est_z',
                             ]
        self.writer_result.writerow(heading_row_result)
        
        ''' Plot settings '''
        self.plotting_style = {
                            "text.usetex": False,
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
        self.force_error_plot_path = f"{DIR_datalog}/{self.node_name}_force_error_plot.pdf"
        self.torque_error_plot_path = f"{DIR_datalog}/{self.node_name}_torque_error_plot.pdf"


        ''' FSM satates '''
        # Flags
        self.arm_sub_flag = 0
        self.wrench_ft_m_flag = 0
        self.record_wrench_flag = 0

        # States
        self.fsm_state = "IDLE" # "IDLE", "CALIB", "END"

        print(f"\n---------- Start F-T calibration ----------")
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
    
    def compute_bias(self, recorded_wrench_ft):
        ''' Calculate the average of the recorded wrenches along each axis '''
        f_bias_y = np.mean([recorded_wrench_ft[0], recorded_wrench_ft[1],
                            recorded_wrench_ft[4], recorded_wrench_ft[5],
                            recorded_wrench_ft[18], recorded_wrench_ft[19],
                            recorded_wrench_ft[22], recorded_wrench_ft[23],
                            ], axis=0)[1]

        f_bias_z = np.mean([recorded_wrench_ft[2], recorded_wrench_ft[3],
                            recorded_wrench_ft[6], recorded_wrench_ft[7],
                            recorded_wrench_ft[10], recorded_wrench_ft[11],
                            recorded_wrench_ft[14], recorded_wrench_ft[15],
                            ], axis=0)[2]
        
        f_bias_x = np.mean([recorded_wrench_ft[8], recorded_wrench_ft[9],
                            recorded_wrench_ft[12], recorded_wrench_ft[13],
                            recorded_wrench_ft[16], recorded_wrench_ft[17],
                            recorded_wrench_ft[20], recorded_wrench_ft[21],
                            ], axis=0)[0]
        
        m_bias_x = np.mean([recorded_wrench_ft[i] for i in range(0, 8)
                            ], axis=0)[3]
        
        m_bias_y = np.mean([recorded_wrench_ft[i] for i in range(8, 16)
                            ], axis=0)[4]
        
        m_bias_z = np.mean([recorded_wrench_ft[i] for i in range(16, 24)
                            ], axis=0)[5]


        wrench_ft_bias_est = np.array([f_bias_x, f_bias_y, f_bias_z,
                                       m_bias_x, m_bias_y, m_bias_z,
                                       ])

        print(f"\nwrench_ft_b_est [N, Nm] = {[round(f, 3) for f in wrench_ft_bias_est]}")
        return wrench_ft_bias_est # [N, Nm]
        
    def plot_force_error(self, f_data, m_est, g_data, force_error_plot_path, circle_size=25):
        ''' Plot the force error '''
        # Process the data
        abs_f_data = np.array([tmr.Norm(f_data_i) for f_data_i in f_data])
        abs_mg_data = m_est * np.array([tmr.Norm(g_data_i) for g_data_i in g_data])

        # Setting Plot Styles
        plt.rcParams.update(self.plotting_style)

        # Create the Plot
        fig = plt.figure()
        gs = gridspec.GridSpec(1, 1, height_ratios=[1])
        data_idx = np.arange(0, len(abs_f_data))

        ax = fig.add_subplot(gs[0])

        # Legends and Labels
        legends = [r'$\Vert f_m \Vert $ (measured force magnitude)', r'$\Vert m_{est} \,g \Vert $ (estimated force magnitude caused by gravity)']
        colors = ['r', 'b']  # Colors for scatter and line plot

        # Plot abs_mg_data as a line
        ax.plot(data_idx, abs_mg_data[:], color=colors[1], linewidth=2.0, label=legends[1])

        # Plot abs_f_data as scatter points
        ax.scatter(data_idx, abs_f_data[:], color=colors[0], s=circle_size, zorder=3, label=legends[0])

        # Draw line segments from abs_f_data to abs_mg_data
        for i in range(len(data_idx)):
            ax.plot([data_idx[i], data_idx[i]], [abs_f_data[i], abs_mg_data[i]], color='r', linestyle='-', linewidth=1.5)

        # Axes settings
        ax.set_xlim(data_idx[0], data_idx[-1])
        ax.set_ylim(0.5 * max(abs_mg_data), 1.5 * max(abs_mg_data))
        ax.set_ylabel(r"$f$ [N]")
        ax.set_xlabel("Wrench/Pose Data Index")
        ax.set_title(r"Absolute Force Error $f_{e}$ in Equivalent Mass Estimation [N]")
        ax.grid()
        ax.legend(loc="upper right", fontsize=9)

        # Save the figure
        plt.tight_layout()
        plt.savefig(self.force_error_plot_path, format='pdf', dpi=300)
        print(f"Force error plot saved to {self.force_error_plot_path}.")

        plt.close(fig)  # Close the figure to free memory
    
    def plot_torque_error(self, t_data, m_est, g_data, r_est, torque_error_plot_path, circle_size=25):
        ''' Plot the torque error '''
        # Process the data
        abs_t_data = np.array([tmr.Norm(t_data_i) for t_data_i in t_data])
        abs_mgr_est = m_est * np.array([tmr.Norm( g_data_i @ r_est ) for g_data_i in g_data])

        # Setting Plot Styles
        plt.rcParams.update(self.plotting_style)

        # Create the Plot
        fig = plt.figure()
        gs = gridspec.GridSpec(1, 1, height_ratios=[1])
        data_idx = np.arange(0, len(abs_t_data))

        ax = fig.add_subplot(gs[0])

        # Legends and Labels
        legends = [r'$\Vert \tau_m \Vert $ (measured torque magnitude)', r'$\Vert m_{est}\, r_{est} \, \times g \Vert $ (estimated torque magnitude caused by gravity)']
        colors = ['r', 'b']
        
        # Plot abs_mgr_est as a line
        ax.plot(data_idx, abs_mgr_est[:], color=colors[1], linewidth=2.0, label=legends[1])
        
        # Plot abs_t_data as scatter points
        ax.scatter(data_idx, abs_t_data[:], color=colors[0], s=circle_size, zorder=3, label=legends[0])
        
        # Draw line segments from abs_t_data to abs_mgr_est
        for i in range(len(data_idx)):
            ax.plot([data_idx[i], data_idx[i]], [abs_t_data[i], abs_mgr_est[i]], color='r', linestyle='-', linewidth=1.5)
        
        # Axes settings
        ax.set_xlim(data_idx[0], data_idx[-1])
        # ax.set_ylim(0.5 * max(abs_mgr_est), 1.5 * max(abs_mgr_est))
        ax.set_ylim(0.0 * max(abs_mgr_est), 1.5 * max(abs_mgr_est))
        ax.set_ylabel(r"$\tau$ [Nm]")
        ax.set_xlabel("Wrench/Pose Data Index")
        ax.set_title(r"Absolute Torque Error $\tau_{e}$ in Equivalent Centre of Mass Estimation [Nm]")
        ax.grid()
        ax.legend(loc="upper right", fontsize=9)
        
        # Save the figure
        plt.tight_layout()
        plt.savefig(self.torque_error_plot_path, format='pdf', dpi=300)
        print(f"Torque error plot saved to {self.torque_error_plot_path}.")
        
        plt.close(fig)  # Close the figure to free memory
    
    def compute_equivalent_mass(self, recorded_wrench_ft, recorded_pose_b_f, wrench_ft_bias_est, g_b):
        ''' 
        Estimate the equivalent mass (after bias subtracted) 
        1. Preprocess data
            1) Subtract the bias for each recorded wrench.
            2) Reorient the gravitational acc. vectors into ft-sensor frame for each calibration pose.
            3) Stack all preprocessed forces (contained in the wrenches) and acc. vectors into vectors.
        2. Estimate the mass
            1) Solve least squares problem to estimate the mass.
        3. Calculate the abosulte force error
            1) Calculate the RMSE of the least squares problem.
        '''

        ## 1. Preprocess data
        # 1) Subtract the bias for each recorded wrench
        recorded_wrench_ft_bias_removed = np.array([ (recorded_wrench_ft_i - wrench_ft_bias_est) for recorded_wrench_ft_i in recorded_wrench_ft ]) # [N, Nm]
        
        # 2) Reorient the gravitational acc. vectors into ft-sensor frame for each calibration pose
        g_ft = np.array([ (tmr.Rotzyx( np.flip(recorded_pose_b_f_i[3:6]) ).T @ g_b) for recorded_pose_b_f_i in recorded_pose_b_f ]) # g_ft_i = R_b_ft_i^T * g_b [m/s^2]
        
        # 3) Stack all preprocessed forces (contained in the wrenches) and acc. vectors into vectors
        F_m = recorded_wrench_ft_bias_removed[:, :3].flatten() # [N]
        # print(f"\nF_m [N] = {F_m}, shape = {np.shape(F_m)}")
        G = g_ft.flatten() # [m/s^2]
        # print(f"\nG [m/s^2] = {G}, shape = {np.shape(G)}")

        ## 2. Estimate the mass
        m_est = G.T @ F_m / (G.T @ G)
        
        ## 3. Calculate the abosulte force error
        f_error = tmr.Norm( (F_m - m_est * G)  / np.sqrt(self.N) )  # [N]
        self.plot_force_error(recorded_wrench_ft_bias_removed[:, :3], m_est, g_ft, self.force_error_plot_path)
        
        print(f"\nm_est [kg] = {m_est}")
        print(f"\nf_error [N] = {f_error}")
        
        return m_est, f_error # [kg, N]

    def compute_equivalent_center_of_mass(self, recorded_wrench_ft, recorded_pose_b_f, wrench_ft_bias_est, g_b, m_est):
        ''' 
        Estimate the equivalent centre of mass (after bias subtracted) 
        1. Preprocess data
            1) Subtract the bias for each recorded wrench.
            2) Reorient the gravitational acc. vectors into ft-sensor frame, and convert it into skew-symmetric matrix for each calibration pose.
            3) Stack all preprocessed torques (contained in the wrenches) and acc. skew-symmetric matrices into vectors/matrices.
        2. Estimate the centre of mass
            1) Based on the mass estimated previously, solve least squares problem to estimate the centre of mass.
        3. Calculate the abosulte torque error
            1) Calculate the RMSE of the least squares problem.
        '''

        ## 1. Preprocess data
        # 1) Subtract the bias for each recorded wrench
        recorded_wrench_ft_bias_removed = np.array([ (recorded_wrench_ft_i - wrench_ft_bias_est) for recorded_wrench_ft_i in recorded_wrench_ft ]) # [N, Nm]

        # 2) Reorient the gravitational acc. vectors into ft-sensor frame for each calibration pose
        g_ft = np.array([ (tmr.Rotzyx( np.flip(recorded_pose_b_f_i[3:6]) ).T @ g_b) for recorded_pose_b_f_i in recorded_pose_b_f ]) # g_ft_i = R_b_ft_i^T * g_b [m/s^2]

        # 3) Stack all preprocessed torques (contained in the wrenches) and acc. skew-symmetric matrices into vectors/matrices
        T_m = recorded_wrench_ft_bias_removed[:, 3:].flatten() # [Nm]
        # print(f"\nT_m [Nm] = {T_m}, shape = {np.shape(T_m)}")
        A = np.array([ mr.VecToso3(-g_ft_i) for g_ft_i in g_ft ]).reshape(-1, 3) # [m/s^2]
        # print(f"\nA = {A} [m/s^2], shape = {np.shape(A)}")

        ## 2. Estimate the centre of mass
        # r_est = (1 / m_est) * tmr.Inv(A.T @ A) @ A.T @ T_m # [m]
        r_est = (1 / m_est) * tmr.LeftPInv(A) @ T_m # [m]
        
        ## 3. Calculate the abosulte torque error
        tau_error = tmr.Norm( (T_m - m_est * A @ r_est) / np.sqrt(self.N) )
        # self.plot_torque_error(recorded_wrench_ft_bias_removed[:, 3:], m_est, g_ft, r_est, self.torque_error_plot_path)
        self.plot_torque_error(recorded_wrench_ft_bias_removed[:, 3:], m_est, np.array([ mr.VecToso3(-g_ft_i) for g_ft_i in g_ft ]), r_est, self.torque_error_plot_path)
        
        print(f"\nr_est [m] = {[round(r, 3) for r in r_est]}")
        print(f"\ntau_error [Nm] = {tau_error}")
        
        return r_est, tau_error # [m, Nm]
    
    def start_cailb(self):
        if self.fsm_state != "END":
            self.fsm_state = "CALIB"
            print(f"\n[START] Calibration started!")
    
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
        self.recorded_wrench_ft = []
        self.recorded_pose_b_f = []

        # Not yet recorded wrench
        self.record_wrench_flag == 0

    def record_wrench(self):
        if self.fsm_state == "IDLE":
            print(f"\nPlease start the calibration first.")
            
        elif self.fsm_state == "END":
            print(f"\n[END] Calibration finished!")
            
        elif self.fsm_state == "CALIB" and self.record_wrench_flag == 0:
            # Push back the recorded wrench and pose
            self.recorded_wrench_ft.append(self.wrench_ft_m_mavg)
            self.recorded_pose_b_f.append(self.pose_b_f_cmds[self.current_pose_idx])
            # self.recorded_pose_b_f.append(self.pose_b_f)
            
            print(f"\nRecord wrench_ft_m_mavg = {self.wrench_ft_m_mavg.tolist()} at")
            print(f"\npose_cmd[{self.current_pose_idx}] = {self.pose_b_f_cmds[self.current_pose_idx].tolist()},")
            print(f"\npose_m[{self.current_pose_idx}] = {self.pose_b_f.tolist()}.")

            # Log records into csv file
            data_record = [
                           self.current_pose_idx,
                           self.wrench_ft_m_mavg[0], self.wrench_ft_m_mavg[1], self.wrench_ft_m_mavg[2], self.wrench_ft_m_mavg[3], self.wrench_ft_m_mavg[4], self.wrench_ft_m_mavg[5],
                           self.pose_b_f_cmds[self.current_pose_idx, 0], self.pose_b_f_cmds[self.current_pose_idx, 1], self.pose_b_f_cmds[self.current_pose_idx, 2], self.pose_b_f_cmds[self.current_pose_idx, 3], self.pose_b_f_cmds[self.current_pose_idx, 4], self.pose_b_f_cmds[self.current_pose_idx, 5],
                           # self.pose_b_f[0], self.pose_b_f[1], self.pose_b_f[2], self.pose_b_f[3], self.pose_b_f[4], self.pose_b_f[5],
                          ]
            self.writer_record.writerow(data_record)

            # Publish the recorded wrench, current pose and current pose index
            self.recorded_wrench_pub_.publish(Float64MultiArray(data=self.wrench_ft_m_mavg))
            self.current_pose_pub_.publish(Float64MultiArray(data=self.pose_b_f_cmds[self.current_pose_idx]))
            # self.current_pose_pub_.publish(Float64MultiArray(data=self.pose_b_f))
            self.current_pose_idx_pub_.publish(Int8(data=self.current_pose_idx))

            # Already recorded wrench
            self.record_wrench_flag = 1

            # If achieved the all calibration poses, end the calibration process
            if self.current_pose_idx == self.N - 1:
                self.fsm_state = "END"
                print(f"\n[END] Calibration finished! Totally recorded {len(self.recorded_wrench_ft)} wrenches and {len(self.recorded_pose_b_f)} poses.")
                
                # Compute bias, equivalent mass, and equivalent center of mass
                print(f"\n---------- F-T calibration results ----------")
                self.wrench_ft_bias_est = self.compute_bias(self.recorded_wrench_ft) # [N, Nm]
                self.m_est, self.f_error = self.compute_equivalent_mass(self.recorded_wrench_ft, self.recorded_pose_b_f, self.wrench_ft_bias_est, self.g_b) # [kg, N]
                self.r_est, self.tau_error = self.compute_equivalent_center_of_mass(self.recorded_wrench_ft, self.recorded_pose_b_f, self.wrench_ft_bias_est, self.g_b, self.m_est) # [m, Nm]

                # Publish the calibration results
                self.wrench_ft_bias_est_pub_.publish(Float64MultiArray(data=self.wrench_ft_bias_est.tolist()))
                self.m_est_pub_.publish(Float64(data=float(self.m_est)))
                self.r_est_pub_.publish(Float64MultiArray(data=self.r_est.tolist()))

                # Log result into csv file
                data_result = [
                                self.wrench_ft_bias_est[0], self.wrench_ft_bias_est[1], self.wrench_ft_bias_est[2], self.wrench_ft_bias_est[3], self.wrench_ft_bias_est[4], self.wrench_ft_bias_est[5],
                                self.m_est,
                                self.r_est[0], self.r_est[1], self.r_est[2],
                                ]
                self.writer_result.writerow(data_result)
                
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

        elif self.fsm_state == "CALIB" and self.record_wrench_flag == 1:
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

    def wrench_ft_callback(self, msg):
        self.wrench_ft_m = np.array([msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z, 
                                     msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z])
        self.wrench_ft_m_mavg = tmr.MAvg(self.wrench_ft_m, self.buffer, self.window_size)

        # Publish the moving average of the wrench
        self.wrench_ft_m_mavg_pub_.publish(Float64MultiArray(data=self.wrench_ft_m_mavg))
        self.wrench_ft_m_flag = 1

    def start_calib_clicked_callback(self, msg):
        if np.array([self.arm_sub_flag, self.wrench_ft_m_flag]).all() != 0:
            self.start_cailb()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
            # print(f"\n----------")

    def reset_home_clicked_callback(self, msg):
        if np.array([self.arm_sub_flag, self.wrench_ft_m_flag]).all() != 0:
            self.reset_home()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
            # print(f"\n----------")

    def record_wrench_clicked_callback(self, msg):
        if np.array([self.arm_sub_flag, self.wrench_ft_m_flag]).all() != 0:
            self.record_wrench()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
            # print(f"\n----------")
        
    def next_pose_clicked_callback(self, msg):
        if np.array([self.arm_sub_flag, self.wrench_ft_m_flag]).all() != 0:
            self.next_pose()
            # Publish the FSM state
            self.fsm_state_pub_.publish(String(data=self.fsm_state))
        else:
            print(f"\n[Wait] Topics not completely subscribed yet!")
            # print(f"\n----------")
        

def main(args=None):
    rclpy.init()
    node = FTCalib()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown() 
        

if __name__ == '__main__':
    main()