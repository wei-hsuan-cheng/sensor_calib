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

        
class FTValidateOffline(Node):
    def __init__(self):
        # ROS 2 node
        self.node_name = "ft_validate_offline"
        super().__init__(self.node_name)

        ''' Initialise Validation wrenches and poses '''
        # Load data
        data_path = DIR_datalog + "/"
        data_name = "ft_validate_record_2024-12-18_14-48-25.csv"

        reader = csv.reader(open(data_path + data_name, "rt"), delimiter=",")
        csv_data = list(reader)
        csv_data = [item[0:] for item in csv_data]
        raw_data = np.array(csv_data[1:]).astype("float")
        
        # Save data into matrices
        start_index = int(len(raw_data[:, 0]) * 0.0)
        end_index = int(len(raw_data[:, 0]) * 1.0)
        self.pose_idx = raw_data[start_index : end_index, 0] # [idx]
        self.recorded_wrench_ft_raw = raw_data[start_index : end_index, 1 : 7] # [N, Nm]
        self.recorded_wrench_ft = raw_data[start_index : end_index, 7 : 13] # [N, Nm]
        self.recorded_wrench_tcp = raw_data[start_index : end_index, 13 : 19] # [N, Nm]
        self.recorded_pose_b_f = raw_data[start_index : end_index, 19 : 25] # [m, rad]

        # System params
        self.g_b = np.array([0, 0, -9.80665]) # [m/s^2]

        # Calibration results
        self.N = 24 # Total number of Validation wrenches/poses
        self.m_est = 1.3694218277109547
        self.r_est = np.array([0.014735965911666857, 0.008872545235662947, 0.04373411811954338])

        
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


        ''' Start F-T Validation '''
        print(f"\n---------- Start F-T Validation ----------")
        self.validate_ft()
            

    ''' Self-defined functions '''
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
        
    def validate_ft(self):
        # Compute bias, equivalent mass, and equivalent center of mass
        print(f"\n---------- F-T validation results ----------")
        # print(f"\nrecorded_wrench_ft_raw [N, Nm]:\n{self.recorded_wrench_ft_raw}")
        # print(f"\nrecorded_wrench_ft [N, Nm]:\n{self.recorded_wrench_ft}")
        # print(f"\nrecorded_wrench_tcp [N, Nm]:\n{self.recorded_wrench_tcp}")
        
        self.compute_wrench_residual_mean_std(self.recorded_wrench_ft, self.recorded_wrench_tcp)
        self.validate_force(self.recorded_wrench_ft_raw, self.recorded_wrench_ft, self.recorded_wrench_tcp)
        self.validate_torque(self.recorded_wrench_ft_raw, self.recorded_wrench_ft, self.recorded_wrench_tcp)
                
        print(f"\n--------------------------------------------")
        sys.exit()
          
        

def main(args=None):
    rclpy.init()
    node = FTValidateOffline()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown() 
        

if __name__ == '__main__':
    main()