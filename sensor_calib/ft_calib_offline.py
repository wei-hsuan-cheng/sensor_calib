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

        
class FTCalibOffline(Node):
    def __init__(self):
        # ROS 2 node
        self.node_name = "ft_calib_offline"
        super().__init__(self.node_name)

        ''' Initialise calibration wrenches and poses '''
        # Load data
        data_path = DIR_datalog + "/"
        # data_name = "ft_calib_record_2024-12-13_12-54-40.csv"
        # data_name = "ft_calib_record_2024-12-13_13-23-34.csv"
        data_name = "ft_calib_record_2024-12-13_13-49-03.csv"

        reader = csv.reader(open(data_path + data_name, "rt"), delimiter=",")
        csv_data = list(reader)
        csv_data = [item[0:] for item in csv_data]
        raw_data = np.array(csv_data[1:]).astype("float")
        # print(f"\nshape of raw_data: {raw_data.shape}")
        
        # Save data into matrices
        start_index = int(len(raw_data[:, 0]) * 0.0)
        end_index = int(len(raw_data[:, 0]) * 1.0)
        self.pose_idx = raw_data[start_index : end_index, 0] # [idx]
        self.recorded_wrench_ft = raw_data[start_index : end_index, 1 : 7] # [N, Nm]
        self.recorded_pose_b_f = raw_data[start_index : end_index, 7 : 13] # [mm, deg]

        # System params
        self.g_b = np.array([0, 0, -9.80665]) # [m/s^2]

        # Calibration results
        self.N = 24 # Total number of calibration wrenches/poses
        self.wrench_ft_bias_est = np.zeros(6)
        self.m_est = 0.0
        self.r_est = np.zeros(3)


        ''' Data logging '''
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


        ''' Start F-T calibration '''
        print(f"\n---------- Start F-T calibration ----------")
        self.calib_ft()
            

    ''' Self-defined functions '''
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

    def calib_ft(self):
        # Compute bias, equivalent mass, and equivalent center of mass
        print(f"\n---------- F-T calibration results ----------")
        self.wrench_ft_bias_est = self.compute_bias(self.recorded_wrench_ft) # [N, Nm]
        self.m_est, self.f_error = self.compute_equivalent_mass(self.recorded_wrench_ft, self.recorded_pose_b_f, self.wrench_ft_bias_est, self.g_b) # [kg, N]
        self.r_est, self.tau_error = self.compute_equivalent_center_of_mass(self.recorded_wrench_ft, self.recorded_pose_b_f, self.wrench_ft_bias_est, self.g_b, self.m_est) # [m, Nm]

        # Log result into csv file
        data_result = [
                        self.wrench_ft_bias_est[0], self.wrench_ft_bias_est[1], self.wrench_ft_bias_est[2], self.wrench_ft_bias_est[3], self.wrench_ft_bias_est[4], self.wrench_ft_bias_est[5],
                        self.m_est,
                        self.r_est[0], self.r_est[1], self.r_est[2],
                        ]
        self.writer_result.writerow(data_result)
        print(f"\n--------------------------------------------")
        sys.exit()
          
        

def main(args=None):
    rclpy.init()
    node = FTCalibOffline()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown() 
        

if __name__ == '__main__':
    main()