import numpy as np
from math import pi, sqrt, cos, sin, atan2, asin, acos
from scipy.spatial.transform import Rotation 
from scipy.linalg import block_diag
from scipy.spatial import cKDTree
import modern_robotics as mr
import cv2
import matplotlib.pyplot as plt
import open3d as o3d
import copy

from tm_msgs.msg import *
from tm_msgs.srv import *

degree = True
r2d = 180 / np.pi
d2r = 1 / r2d
m2mm = 1000
mm2m = 1 / 1000

T_cam_cam = np.identity(4)
x_cam, y_cam, z_cam, p_cam_cam = T_cam_cam[:3, 0], T_cam_cam[:3, 1], T_cam_cam[:3, 2], T_cam_cam[:3, 3]

class TMRUtils():
    '''
    Basic math functions
    '''
    def ErrorPercentage(self, m, gt):
        return (m - gt) / gt
    
    def Norm(self, v):
        v = v.flatten()
        norm = np.linalg.norm(v)
        return norm
        
    def Normalized(self, v):
        norm = self.Norm(v)
        if norm == 0: 
            return v
        return v / norm

    def Inv(self, R):
        return np.linalg.inv(R)
    
    def Det(self, M):
        return np.linalg.det(M)
    
    def Sinc(self, x):
        """
        Sinus cardinal such that xsinc(x) = sin(x)
        """
        y = x if x != 0 else 1.0e-20
        return sin(y) / y
    
    def ConstrainedAngle(self, angle, degree = True):
        if degree == True:
            angle *= d2r
            
        if angle >= pi and angle < 2 * pi:
            angle -= 2 * pi
        elif angle >= -2 * pi and angle < -pi:
            angle += 2 * pi
        else:
            angle = angle
        
        if degree == True:
            angle *= r2d
            
        return angle
    
    def Ellipse2Coefficients(self, ellipse_params):
        x, y, a, b, theta = ellipse_params[0], ellipse_params[1], ellipse_params[2], ellipse_params[3], ellipse_params[4] * d2r
        coef_x2 = a**2 * (sin(theta)**2) + b**2 * (cos(theta)**2)
        coef_xy = 2 * (b**2 - a**2) * sin(theta) * cos(theta)
        coef_y2 = a**2 * (cos(theta)**2) + b**2 * (sin(theta)**2)
        coef_x = -2 * coef_x2 * x - coef_xy * y
        coef_y = -2 * coef_y2 * y - coef_xy * x
        coef_ = coef_x2 * x**2 + coef_xy * x * y + coef_y2 * y**2 - a**2 * b**2
        return np.asarray([coef_y2, coef_xy, coef_x, coef_y, coef_]) / coef_x2
    
    '''
    Filtering
    '''
    def MAvg(self, vec, buffer, window_size):
        buffer.append(vec)
        if len(buffer) == window_size:
            error_norm_mavg = np.mean(buffer, axis=0)
        else:
            error_norm_mavg = vec
        return error_norm_mavg
    
    '''
    Robot transform functions
    '''
    def Vec2Skew(self, vec):
        vec = vec.flatten()
        return np.array([[0,       -vec[2], vec[1]],
                         [vec[2],  0,       -vec[0]],
                         [-vec[1], vec[0],  0]])
    
    def Skew2Vec(self, skew):
        return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    
    def R3Vec2Homo(self, r3_vec):
        return np.asarray([r3_vec[0], r3_vec[1], r3_vec[2], 1])
    
    def R3Vecs2Homos(self, r3_vecs):
        return np.asarray([self.R3Vec2Homo(r3_vec) for r3_vec in r3_vecs])

    def Homo2R3Vec(self, r3_homo):
        return np.asarray(r3_homo[:3])
    
    def Homos2R3Vecs(self, r3_homos):
        return np.asarray([self.Homo2R3Vec(r3_homo) for r3_homo in r3_homos])
    
    def ImgCoord2Homo(self, img_coord):
        return np.asarray([img_coord[0], img_coord[1], 1])
    
    def ImgCoords2Homos(self, img_coords):
        return np.asarray([self.ImgCoord2Homo(img_coord) for img_coord in img_coords])

    def Homo2ImgCoord(self, img_homo):
        return np.asarray(img_homo[:2])
    
    def Homos2ImgCoords(self, img_homos):
        return np.asarray([self.Homo2ImgCoord(img_homo) for img_homo in img_homos])
    
    def Rotx(self, thx, degree = True):
        if degree == True:
            thx *= d2r
        Rx = np.array([[1,        0,         0],
                    [0, cos(thx), -sin(thx)],
                    [0, sin(thx),  cos(thx)],])
        return Rx

    def Roty(self, thy, degree = True):
        if degree == True:
            thy *= d2r   
        Ry = np.array([[ cos(thy), 0, sin(thy)],
                    [        0, 1,        0],
                    [-sin(thy), 0, cos(thy)],])
        return Ry

    def Rotz(self, thz, degree = True):
        if degree == True:
            thz *= d2r
        Rz = np.array([[cos(thz), -sin(thz), 0],
                    [sin(thz),  cos(thz), 0],
                    [       0,         0, 1],])
        return Rz

    def Rotxyz(self, thxyz, degree = True):
        thx, thy, thz = thxyz[0], thxyz[1], thxyz[2]
        Rx = self.Rotx(thx, degree)
        Ry = self.Roty(thy, degree)
        Rz = self.Rotz(thz, degree)
        R = Rx @ Ry @ Rz
        return R

    def Rotzyx(self, thzyx, degree = True):
        thz, thy, thx = thzyx[0], thzyx[1], thzyx[2]
        Rz = self.Rotz(thz, degree)
        Ry = self.Roty(thy, degree)
        Rx = self.Rotx(thx, degree)
        R = Rz @ Ry @ Rx
        return R

    def Rot2zyxEuler(self, Rotzyx, degree = True):
        thy = atan2(-Rotzyx[2][0], sqrt(Rotzyx[0][0]**2 + Rotzyx[1][0]**2))
        thz = atan2(Rotzyx[1][0] / cos(thy), Rotzyx[0][0] / cos(thy))
        thx = atan2(Rotzyx[2][1] / cos(thy), Rotzyx[2][2] / cos(thy))
        if degree == True:
            thx *= r2d
            thy *= r2d
            thz *= r2d
        zyx_euler = [thz, thy, thx]
        return zyx_euler

    def ThreeAxes2Rot(self, x_1_2, y_1_2, z_1_2):
        R_1_2 = np.identity(3)
        R_1_2[:3, 0], R_1_2[:3, 1], R_1_2[:3, 2] = x_1_2, y_1_2, z_1_2
        return R_1_2

    def R6Pose2SE3(self, pose_1_2):
        T_1_2 = np.identity(4)
        T_1_2[:3, :3], T_1_2[:3, 3] = self.Rotzyx(np.flip(pose_1_2[3:]), degree), np.array([pose_1_2[0], pose_1_2[1], pose_1_2[2]])
        return T_1_2

    def R6Poses2SE3(self, pose_b_1, pose_b_2):
        T_b_1 = self.R6Pose2SE3(pose_b_1)
        T_b_2 = self.R6Pose2SE3(pose_b_2)
        T_1_2 = self.Inv(T_b_1) @ T_b_2
        return T_1_2

    def R6Pose2Rp(self, pose_1_2):
        T_1_2 = self.R6Pose2SE3(pose_1_2)
        R_1_2, p_1_2 = T_1_2[:3, :3], T_1_2[:3, 3]
        return R_1_2, p_1_2

    def R6Poses2Rp(self, pose_b_1, pose_b_2):
        T_1_2 = self.R6Poses2SE3(pose_b_1, pose_b_2)
        R_1_2, p_1_2 = T_1_2[:3, :3], T_1_2[:3, 3]
        return R_1_2, p_1_2

    def Rp2SE3(self, R_1_2, p_1_2):
        T_1_2 = np.identity(4)
        T_1_2[:3, :3], T_1_2[:3, 3] = R_1_2, p_1_2
        return T_1_2

    def SE32Rp(self, T_1_2):
        R_1_2, p_1_2 = T_1_2[:3, :3], T_1_2[:3, 3]
        return R_1_2, p_1_2

    def Rp2R6Pose(self, R_1_2, p_1_2):
        pose_1_2 = np.zeros(6)
        pose_1_2[:3], pose_1_2[3:] = p_1_2, np.flip(self.Rot2zyxEuler(R_1_2, degree))
        return pose_1_2

    def SE32R6Pose(self, T_1_2):
        R_1_2, p_1_2 = self.SE32Rp(T_1_2)
        pose_1_2 = np.zeros(6)
        pose_1_2[:3], pose_1_2[3:] = p_1_2, np.flip(self.Rot2zyxEuler(R_1_2, degree))
        return pose_1_2
    
    def R6Poses2RelativeR6pose(self, pose_b_1, pose_b_2):
        T_1_2 = self.R6Poses2SE3(pose_b_1, pose_b_2)
        pose_1_2 = self.SE32R6Pose(T_1_2)
        return pose_1_2
    
    def TransformR6Pose(self, pose_b_1, pose_1_2):
        pose_b_2 = self.SE32R6Pose( self.R6Pose2SE3(pose_b_1) @ self.R6Pose2SE3(pose_1_2) )
        return pose_b_2
    
    def SE32pso3(self, T_1_2):
        pso3_1_2 = np.zeros(6)
        pso3_1_2[:3] = T_1_2[:3, 3] # position error
        pso3_1_2[3:] = mr.so3ToVec( mr.MatrixLog3(T_1_2[:3, :3]) ) # orientation error [rad]
        return pso3_1_2
    
    def R6Pose2pso3(self, pose_1_2):
        T_1_2 = self.R6Pose2SE3(pose_1_2)
        pso3_1_2 = self.SE32pso3(T_1_2)
        return pso3_1_2
    
    def Rot2Quat(self, R):
        quat = Rotation.from_matrix(R).as_quat()
        return np.asarray([quat[3], quat[0], quat[1], quat[2]]) # qw, qx, qy, qz
    
    def Quat2Rot(self, quat):
        quat = quat.flatten() # qw, qx, qy, qz
        return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix() # qx, qy, qz, qw
    
    def zyxEuler2Quat(self, zyx_euler, degree = True):
        return self.Rot2Quat(self.Rotzyx(np.asarray(zyx_euler), degree)) # qw, qx, qy, qz
    
    def Quat2zyxEuler(self, quat, degree = True):
        return self.Rot2zyxEuler(self.Quat2Rot(quat.flatten() ), degree) # qw, qx, qy, qz
    
    def R6Pose2PosQuat(self, pose_1_2):
        R_1_2, p_1_2 = self.R6Pose2Rp(pose_1_2)
        quat_1_2 = self.Rot2Quat(R_1_2)
        return np.concatenate((p_1_2, quat_1_2))
    
    def PosQuat2R6Pose(self, pos_quat_1_2):
        p_1_2, quat_1_2 = pos_quat_1_2[:3], pos_quat_1_2[3:]
        R_1_2 = self.Quat2Rot(quat_1_2)
        pose_1_2 = self.Rp2R6Pose(R_1_2, p_1_2)
        return pose_1_2
    
    def InvR6Pose(self, pose_1_2):
        T_1_2 = self.R6Pose2SE3(pose_1_2)
        T_2_1 = self.Inv(T_1_2)
        pose_2_1 = self.SE32R6Pose(T_2_1)
        return pose_2_1
    
    def PosQuat2SE3(self, pos_quat_1_2):
        p_1_2, quat_1_2 = pos_quat_1_2[:3], pos_quat_1_2[3:]
        R_1_2 = self.Quat2Rot(quat_1_2)
        T_1_2 = self.Rp2SE3(R_1_2, p_1_2)
        return T_1_2
    
    def SE32PosQuat(self, T_1_2):
        R_1_2, p_1_2 = self.SE32Rp(T_1_2)
        quat_1_2 = self.Rot2Quat(R_1_2)
        return np.concatenate((p_1_2, quat_1_2))
        
    def Adjoint(self, R, p):
        Adjoint = np.identity(6)
        p_skew = mr.VecToso3(p)
        Adjoint[:3, :3], Adjoint[3:, 3:] = R, R
        Adjoint[:3, 3:] = p_skew @ R
        return Adjoint

    def AdjointE2B(self, R_b_e, p_offset, e_description):
        AdjointE2B = self.Adjoint(R_b_e, p_offset)
        return AdjointE2B @ e_description

    def AdjointB2E(self, R_b_e, p_offset, b_description):
        AdjointB2E = self.Inv( self.Adjoint(R_b_e, p_offset) )
        return AdjointB2E @ b_description
    
    def LeftPInv(self, left_matrix):
        X = left_matrix
        lpinv = self.Inv(X.T @ X) @ X.T
        return lpinv
    
    '''
    Image Jacobian (or feature Jacobian, interaction matrix)
    '''
    def ImageJacobian(self, feature_point_o, Z, f):
        """
        feature_point_o: observed feature points [/] (normalised, dimensionless)
        """
        img_jacob = []

        for i in range(np.shape(feature_point_o)[0]):
            x, y = feature_point_o[i, 0], feature_point_o[i, 1]
            # Visaul servo control tutorial I. basics
            Li = [[-1 / Z,      0, x / Z,      x * y, -(1 + x ** 2),  y,],
                  [     0, -1 / Z, y / Z, 1 + y ** 2,        -x * y, -x,],]
            
            # x[i], y[i], Z[i] = feature_point_o[3 * i], feature_point_o[3 * i + 1], feature_point_o[3 * i + 2]
            # print(f"\nx[i], y[i], Z[i] = {x[i]}, {y[i]}, {Z[i]}")
            
            # # Visaul servo control tutorial I. basics
            # Li = [[-1 / Z[i],         0, x[i] / Z[i],   x[i] * y[i], -(1 + x[i] ** 2),  y[i],],
            #       [        0, -1 / Z[i], y[i] / Z[i], 1 + y[i] ** 2,     -x[i] * y[i], -x[i],],]
            
            # # GitHub: https://github.com/ShivamThukral/Visual-Servoing/blob/main/src/ur5_visual_servoing/include/ur5_visual_servoing/helper_function.h
            # Li = [[-f / Z[i],         0, x[i] / Z[i],          x[i] * y[i] / f, -(f ** 2 + x[i] ** 2) / f,  y[i],],
            #       [        0, -f / Z[i], y[i] / Z[i], (f ** 2 + y[i] ** 2) / f,          -x[i] * y[i] / f, -x[i],],]
            
            # # Peter Corke
            # Li = [[-f / Z[i],         0, x[i] / Z[i],     x[i] * y[i] / f, -(f + x[i] ** 2) / f,  y[i],],
            #       [        0, -f / Z[i], y[i] / Z[i], (f + y[i] ** 2) / f,     -x[i] * y[i] / f, -x[i],],]
            
            img_jacob.append(Li[0])
            img_jacob.append(Li[1])
            
        img_jacob = np.asarray(img_jacob)
        return img_jacob
    
    def ImageJacobianPInv(self, img_jacob):
        imag_jacob_pinv = np.linalg.pinv(img_jacob)
        # imag_jacob_pinv = self.LeftPInv(img_jacob)
        return imag_jacob_pinv
    
    
    
    '''
    6D Pose generation
    '''
    def ReorientNormal(self, normal, to_axis = "z", towards_center = True):
        '''
        Reorient normal to towards/away from the camera centre
        '''
        if to_axis == "z":
            axis = np.array([0, 0, 1])
        elif to_axis == "y":
            axis = np.array([0, 1, 0])
        elif to_axis == "x":
            axis = np.array([1, 0, 0])
        
        cos = np.dot(self.Normalized(normal), axis)
        sign = -cos if towards_center == True else cos
        return self.Normalized(normal * sign) 
    
    def AlignNormalOrientation(self, normal, to_axis = "z", towards_center = True):
        """
        Reorient to align normal to z-axis
        """
        z_cam_target = self.ReorientNormal(normal, to_axis, towards_center = True)
        
        '''
        Generate orientation by ZYX Euler angles (set thz = 0)
        '''
        thz = 0
        thy = atan2(-z_cam_target[0], -z_cam_target[2]) * r2d
        thx = asin(z_cam_target[1]) * r2d
        R_cam_bt = self.Rotzyx([thz, thy, thx], degree)
        return R_cam_bt
    
    def ConstrainedHemisphere(self, vec, axes):
        """
        Reorient vector to the constrained hemisphere
        """
        cos = [np.dot(self.Normalized(vec), self.Normalized(axis)) for axis in axes]
        print(f"\ncos = {cos}")
        sign = 1 if all([c >= 0 for c in cos]) else -1
        return self.Normalized(vec * sign)
    
    def CentreNormal2SE3(self, centre, normal, help_axis):
        '''
        6D pose generate using centre and normal
        '''
        p_cam_bt, z_cam_bt = centre, normal
        z_cam_b = help_axis
        
        '''
        Generate orientation by cross products
        '''
        z_cam_b = self.Normalized(z_cam_b)
        x_cam_bt = self.Normalized( np.cross(z_cam_b, z_cam_bt) )
        y_cam_bt = self.Normalized( np.cross(z_cam_bt, x_cam_bt) )
        R_cam_bt = self.ThreeAxes2Rot(x_cam_bt, y_cam_bt, z_cam_bt)
        T_cam_bt = self.Rp2SE3(R_cam_bt, p_cam_bt)
        return T_cam_bt
    
    def CentreNormal2SE3_2(self, centre, normal):
        '''
        6D pose generate using centre and normal
        '''
        p_cam_bt, z_cam_bt = centre, normal
        
        '''
        Generate orientation by ZYX Euler angles (set thz = 0)
        '''
        thz = 0
        thy = atan2(-z_cam_bt[0], -z_cam_bt[2]) * r2d
        thx = asin(z_cam_bt[1]) * r2d
        R_cam_bt = self.Rotzyx([thz, thy, thx], degree)
        T_cam_bt = self.Rp2SE3(R_cam_bt, p_cam_bt)
        return T_cam_bt
    
    
    
    '''
    Robot controller functions
    '''
    def AdaptiveGain(self, error_norm, erro_norm_threshold, min_gain, max_gain, adaptive_gain_time_constant):
        gain_scaling_pos = max_gain[0] + (min_gain[0] - max_gain[0]) * np.exp(- (error_norm[0] - erro_norm_threshold[0]) / adaptive_gain_time_constant[0])
        gain_scaling_so3 = max_gain[1] + (min_gain[1] - max_gain[1]) * np.exp(- (error_norm[1] - erro_norm_threshold[1]) / adaptive_gain_time_constant[1])
        gain_scaling = block_diag( block_diag(gain_scaling_pos, gain_scaling_pos, gain_scaling_pos), block_diag(gain_scaling_so3, gain_scaling_so3, gain_scaling_so3) )
        return gain_scaling
    
    def AdaptiveGainso3(self, error_norm, erro_norm_threshold, min_gain, max_gain, adaptive_gain_time_constant):
        gain_scaling_so3 = max_gain + (min_gain - max_gain) * np.exp(- (error_norm - erro_norm_threshold) / adaptive_gain_time_constant)
        gain_scaling = block_diag(gain_scaling_so3, gain_scaling_so3, gain_scaling_so3)
        return gain_scaling
    
    def AdaptiveGainIBVS(self, error_norm, erro_norm_threshold, min_gain, max_gain, adaptive_gain_time_constant):
        # gain_scaling_pos = max_gain + (min_gain - max_gain) * np.exp(- (error_norm - erro_norm_threshold) / adaptive_gain_time_constant)
        # gain_scaling = block_diag(gain_scaling_pos, gain_scaling_pos, gain_scaling_pos)
        # return gain_scaling
    
        gain_scaling_pos = []
        for en, ent in zip(error_norm, erro_norm_threshold):
            gain_scaling_pos.append( min_gain + (max_gain - min_gain) * (1 - np.exp(-adaptive_gain_time_constant * (en - ent))) )   
        gain_scaling = np.diag(gain_scaling_pos)
        return gain_scaling
    
    def KpScrew(self, pose_cmd, pose_m, kp_screw, target_reached):
        T_m_cmd = self.R6Poses2SE3(pose_m, pose_cmd)
        Stheta_mr = mr.se3ToVec( mr.MatrixLog6(T_m_cmd) ) # omega, v
        pose_error = np.zeros(6)
        pose_error[:3], pose_error[3:] = Stheta_mr[3:], Stheta_mr[:3] # v, omega
        error_norm = self.Norm(pose_error)
        if target_reached == True:
            pose_error = np.zeros(6)
        e_twist_cmd = kp_screw @ pose_error      
        return e_twist_cmd, pose_error, error_norm
    
    def KpPositionso3(self, pose_m_cmd, kp_pos_so3, target_reached):        
        T_m_cmd = self.R6Pose2SE3(pose_m_cmd)
        pose_error = self.SE32pso3(T_m_cmd)
        error_norm = np.array([self.Norm(pose_error[:3]), self.Norm(pose_error[3:])]) # [m or mm] [rad]
        if target_reached == True:
            pose_error = np.zeros(6)
        e_twist_cmd = kp_pos_so3 @ pose_error 
        return e_twist_cmd, pose_error, error_norm
    
    def Kpso3(self, R_m_cmd, kp_so3, target_reached):        
        so3_error = mr.so3ToVec( mr.MatrixLog3(R_m_cmd) ) # orientation error [rad]
        error_norm = self.Norm(so3_error) # [rad]
        if target_reached == True:
            so3_error = np.zeros(3)
        e_twist_cmd = np.zeros(6)
        e_twist_cmd[3:] = kp_so3 @ so3_error 
        return e_twist_cmd, so3_error, error_norm
    
    def KpIBVS(self, feature_point_d, feature_point_o, Z, camera_mat, kp_ibvs, target_reached):
        f = camera_mat[0, 0]
        img_coord_error = [] # [/] normalised pixel error (dimensionless)
        for i in range(np.shape(feature_point_o)[0]):
            ei = [feature_point_d[i, 0] - feature_point_o[i, 0],
                  feature_point_d[i, 1] - feature_point_o[i, 1],]
            img_coord_error.append(ei[0])
            img_coord_error.append(ei[1])
                    
        img_coord_error = np.asarray(img_coord_error)   
        # error_norm = self.Norm(img_coord_error) / np.shape(feature_point_d)[0]
        error_norm = max([self.Norm(ei) for ei in img_coord_error])
        
        if target_reached == "target reached":
            img_coord_error = np.zeros(np.shape(feature_point_d)[0] * 2)
        
        img_jacob_pinv = self.ImageJacobianPInv( self.ImageJacobian(feature_point_o, f, Z) )
        e_twist_cmd = kp_ibvs @ img_jacob_pinv @ img_coord_error
        
        return e_twist_cmd, img_coord_error, error_norm
    
    def KpIBVS2(self, feature_point_d, feature_point_o, Z, camera_mat, kp_ibvs, target_reached):
        f = camera_mat[0, 0]
        img_coord_error = [] # [/] normalised pixel error (dimensionless)
        for i in range(np.shape(feature_point_o)[0]):
            ei = [feature_point_d[i, 0] - feature_point_o[i, 0],
                  feature_point_d[i, 1] - feature_point_o[i, 1],]
            img_coord_error.append(ei[0])
            img_coord_error.append(ei[1])
                    
        img_coord_error = np.asarray(img_coord_error)   
        # error_norm = self.Norm(img_coord_error) / np.shape(feature_point_d)[0]
        error_norm = max([self.Norm(ei) for ei in img_coord_error])
        
        if target_reached == "target reached":
            img_coord_error = np.zeros(np.shape(feature_point_d)[0] * 2)
        
        img_jacob_pinv = self.ImageJacobianPInv( 0.5 * (self.ImageJacobian(feature_point_o, f, Z) + self.ImageJacobian(feature_point_o, f, 20)) )
        e_twist_cmd = kp_ibvs @ img_jacob_pinv @ img_coord_error
        
        return e_twist_cmd, img_coord_error, error_norm
    
    def KpIBVSCircle(self, circle_d, circle_o, kp_ibvs, target_reached):        
        pos_error = np.array([circle_o[0] - circle_d[0], circle_o[1] - circle_d[1], (circle_d[2] / circle_o[2]) - 1], dtype=float)
        circle_error = circle_d - circle_o
        error_norm = np.asarray([self.Norm(pe) for pe in pos_error])
        
        if target_reached == "target reached":
            circle_error = np.zeros(np.shape(circle_d)[0])
        
        e_twist_cmd = np.zeros(6)
        e_twist_cmd[:3] = kp_ibvs @ pos_error
        
        return e_twist_cmd, circle_error, pos_error, error_norm
    
    def KpIBVSCircle2(self, circle_d, circle_o, z_d, z_est, kp_ibvs, target_reached): 
        pos_error = np.array([circle_o[0] - circle_d[0], circle_o[1] - circle_d[1], z_est - z_d], dtype=float)
        circle_error = circle_d - circle_o
        error_norm = self.Norm(pos_error[2])
        
        if target_reached == "target reached":
            circle_error = np.zeros(np.shape(circle_d)[0])
        
        e_twist_cmd = np.zeros(6)
        e_twist_cmd[:3] = kp_ibvs @ pos_error
        
        return e_twist_cmd, circle_error, pos_error, error_norm
    
    
    '''
    Image processing (OpenCV based)
    '''
    def NormalizedImgCoord(self, img_coord_pix, camera_mat):
        img_coord_pix_h = self.ImgCoord2Homo(img_coord_pix)
        img_coord_normalized_h = self.Inv(camera_mat) @ img_coord_pix_h
        return self.Homo2ImgCoord(img_coord_normalized_h)
    
    def NormalizedImgCoords(self, img_coords_pixs, camera_mat):
        return np.asarray([self.NormalizedImgCoord(img_coord_pix, camera_mat) for img_coord_pix in img_coords_pixs])
    
    def FOCUSROI(self, color_image, depth_image, crop_x, crop_w, crop_y, crop_h):
        croped_color_image = np.zeros((np.shape(color_image)[0], np.shape(color_image)[1], 3), np.uint8)
        croped_color_image[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w] = color_image[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        return croped_color_image, depth_image
    
    def CROPROI(self, color_image, depth_image, crop_x, crop_w, crop_y, crop_h):
        croped_color_image = color_image[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        croped_depth_image = depth_image[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        return croped_color_image, croped_depth_image, crop_w, crop_h
    
    def CropImgCoords(self, crop_w, crop_h, crop_x, crop_y):
        # Generate x and y coordinates within the crop region
        x_coords = np.arange(crop_x, crop_x + crop_w)
        y_coords = np.arange(crop_y, crop_y + crop_h)
        
        # Create a meshgrid of x and y coordinates
        x, y = np.meshgrid(x_coords, y_coords)
        
        # Stack the coordinates and reshape them into an (N, 2) ndarray
        coords = np.stack((x.flatten(), y.flatten()), axis=-1)
        
        return coords
    
    def ColorMaskingHSVRGB(self, img_input, min_hsv, max_hsv, min_rgb, max_rgb):
        img = img_input.copy()
        mask_hsv = cv2.inRange( cv2.cvtColor(img, cv2.COLOR_BGR2HSV) , min_hsv, max_hsv)
        mask_rgb = cv2.inRange(img, min_rgb, max_rgb)
        return mask_hsv + mask_rgb
    
    def FindContour(self, mask):
        element = cv2.getStructuringElement(shape=cv2.MORPH_RECT, ksize=(5, 5))
        cv2.morphologyEx(src=mask, op=cv2.MORPH_CLOSE, kernel=element, dst=mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        return contours
    
    def ContourCircleFitting(self, contours, crop_x, crop_y, cnt_area_threshold = 500):
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= cnt_area_threshold]
        Circle = [None]*len(contours)
        for i, c in enumerate(contours):
            if c.shape[0] > 0:
                Circle[i] = cv2.minEnclosingCircle(c)
        # print(f"\nnum of Circles = {len(Circle)}") 
        Circle = sorted(Circle, key = lambda x: x[1])
        if len(Circle) > 0:
            largest_circle = Circle[0]
            Circle = largest_circle if largest_circle else None
            circle_x, circle_y, circle_r = Circle[0][0], Circle[0][1], Circle[1]
            circle_x += crop_x
            circle_y += crop_y
            circle_param = [circle_x, circle_y, circle_r]
            
            return np.asarray([int(cir) for cir in circle_param])

        else:
            return None
    
    def ContourEllipseFitting(self, contours, crop_x, crop_y, cnt_area_threshold = 500):
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= cnt_area_threshold]
        Ellipse = [None]*len(contours)
        for i, c in enumerate(contours):
            if c.shape[0] > 0:
                Ellipse[i] = cv2.fitEllipse(c)
        Ellipse = sorted(Ellipse, key = lambda x: x[1])
        if len(Ellipse) > 0:
            largest_ellipse = Ellipse[0]
            Ellipse = largest_ellipse if largest_ellipse else None
            ellipse_x, ellipse_y, ellipse_a, ellipse_b, ellipse_theta = Ellipse[0][0], Ellipse[0][1], Ellipse[1][0] / 2, Ellipse[1][1] / 2, Ellipse[2]
            ellipse_x += crop_x
            ellipse_y += crop_y
            ellipose_params = [ellipse_x, ellipse_y, ellipse_a, ellipse_b, ellipse_theta]
            
            return np.asarray([int(elp) for elp in ellipose_params])

        else:
            return None
    
    
    def DrawEllipseFitting(self, img, ellipse):
        """
        Draw ellipse fitting
        """
        img_elp = img.copy()
        img_elp = cv2.ellipse(img_elp, ellipse, (0, 255, 0), 2)

        return img_elp
    
    def DrawEllipseFitting2(self, img, center_coordinates, axesLength, angle):
        """
        Draw ellipse fitting
        """
        img_elp = img.copy()
        img_elp = cv2.ellipse(img_elp, 
                              center_coordinates, # (x, y)
                              axesLength, # (semi-major, semi-minor)
                              angle, # horizontal axis angle
                              startAngle = 0, 
                              endAngle = 360, 
                              color = (0, 255, 0), 
                              thickness = 2)
        img_elp = cv2.circle(img_elp, center_coordinates, radius = 2, color = (0, 0, 0), thickness = 2)

        major_end = ( center_coordinates + axesLength[0] * np.array([cos(angle * d2r), sin(angle * d2r)]) ).astype(int)
        minor_end = ( center_coordinates + axesLength[1] * np.array([cos( (angle + 90) * d2r), sin( (angle + 90) * d2r)]) ).astype(int)        
        img_elp = cv2.line(img_elp, center_coordinates, major_end, (255, 0, 0), 2)
        img_elp = cv2.line(img_elp, center_coordinates, minor_end, (0, 0, 255), 2)
        return img_elp
    
    def DrawCircleFitting(self, img, circle_params, circle_params_d = None):
        """
        Draw circle fitting
        """
        center = (int(circle_params[0]), int(circle_params[1]))
        radius = int(circle_params[2])
        img_circle = img.copy()
        img_circle = cv2.circle(img_circle, center, radius, (0, 255, 0), 2)
        if circle_params_d is not None:
            center_d = (int(circle_params_d[0]), int(circle_params_d[1]))
            radius_d = int(circle_params_d[2])
            img_circle = cv2.circle(img_circle, center_d, radius_d, (255, 0, 0), 2)
        return img_circle
    
    def DrawCircleFitting2(self, img, circle_params, circle_params_est, circle_params_d = None):
        """
        Draw circle fitting
        """
        img_circle = img.copy()
        center = (int(circle_params[0]), int(circle_params[1]))
        radius = int(circle_params[2])
        
        img_circle = cv2.circle(img_circle, center, radius, (0, 255, 0), 2)
        
        center_est = (int(circle_params_est[0]), int(circle_params_est[1]))
        radius_est = int(circle_params_est[2])
        img_circle = cv2.circle(img_circle, center_est, radius_est, (255, 0, 255), 2)
        
        
        if circle_params_d is not None:
            center_d = (int(circle_params_d[0]), int(circle_params_d[1]))
            radius_d = int(circle_params_d[2])
            img_circle = cv2.circle(img_circle, center_d, radius_d, (255, 0, 0), 2)
        return img_circle
    
    def DrawSIFTKeypointMatching(self, img_d, keypt_pix_d, img_o, keypt_pix_o, draw_on_same_img = True):
        """
        Draw SIFT keypoint matching
        """
        if draw_on_same_img == True:
            img_sift = img_o
            for i in range(len(keypt_pix_d)):
                colors = np.asarray(plt.get_cmap("tab20")(i))[:3] * 255
                cv2.circle(img_sift, keypt_pix_d[i], radius = 4, color = (255, 0, 0), thickness = 2)
                cv2.drawMarker(img_sift, keypt_pix_o[i], color = (0, 0, 255), thickness = 2, 
                               markerType= cv2.MARKER_TILTED_CROSS, line_type = cv2.LINE_AA,
                               markerSize = 4)
                cv2.line(img_sift, keypt_pix_d[i], keypt_pix_o[i], colors, 1)
                
        elif draw_on_same_img == False:
            img_sift = np.hstack((img_d, img_o))
            for i in range(len(keypt_pix_d)):
                colors = np.asarray(plt.get_cmap("tab20")(i))[:3] * 255
                cv2.line(img_sift, keypt_pix_d[i], keypt_pix_o[i] + np.array([np.shape(img_d)[1], 0]), colors, 1)

        return img_sift
    
    def DrawSIFTKeypointMatchingWithHoughLines(self, img_d, keypt_pix_d, img_o, keypt_pix_o, draw_on_same_img = True):
        """
        Draw SIFT keypoint matching
        """
        if draw_on_same_img == True:
            img_sift = img_o
            
            for i in range(len(keypt_pix_d)):
                colors = np.asarray(plt.get_cmap("tab20")(i))[:3] * 255
                cv2.circle(img_sift, keypt_pix_d[i], radius = 4, color = (255, 0, 0), thickness = 2)
                cv2.drawMarker(img_sift, keypt_pix_o[i], color = (0, 0, 255), thickness = 2, 
                               markerType= cv2.MARKER_TILTED_CROSS, line_type = cv2.LINE_AA,
                               markerSize = 4)
                cv2.line(img_sift, keypt_pix_d[i], keypt_pix_o[i], colors, 1)
                
        elif draw_on_same_img == False:
            img_sift = np.hstack((img_d, img_o))
            for i in range(len(keypt_pix_d)):
                colors = np.asarray(plt.get_cmap("tab20")(i))[:3] * 255
                cv2.line(img_sift, keypt_pix_d[i], keypt_pix_o[i] + np.array([np.shape(img_d)[1], 0]), colors, 1)

        return img_sift
    
    def DrawSIFTKeypointMatchingGray(self, img_d, keypt_pix_d, img_o, keypt_pix_o):
        """
        Draw SIFT keypoint matching
        """
        img_d, img_o = cv2.cvtColor(img_d, cv2.COLOR_GRAY2BGR), cv2.cvtColor(img_o, cv2.COLOR_GRAY2BGR)
        img_sift = np.hstack((img_d, img_o))
        for i in range(len(keypt_pix_d)):
            colors = np.asarray(plt.get_cmap("tab20")(i))[:3] * 255
            cv2.line(img_sift, keypt_pix_d[i], keypt_pix_o[i] + np.array([np.shape(img_d)[1], 0]), colors, 1)
        return img_sift
    
    def SIFTKeypointMatching(self, img_d, img_o, min_match_count = 10):
        """
        Args:
            img_d (ndarray): desired image
            img_o (ndarray): observed image (scene)
            min_match_count (int, optional): minimal good matching keypoint numbers. Defaults to 10.

        Returns:
            img_sift (ndarray): image with sift matching
            keypt_pix_d (ndarray): desired image keypoint pixel coordinates (2D)
            keypt_pix_o (ndarray): observed image keypoint pixel coordinates (2D)
        """
        img_d = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY)
        img_o = cv2.cvtColor(img_o, cv2.COLOR_BGR2GRAY)
        
        sift = cv2.SIFT_create()
        keypt_d, des_d = sift.detectAndCompute(img_d, None)
        keypt_o, des_o = sift.detectAndCompute(img_o, None)
        
        
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
        search_params = dict(checks = 50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des_d, des_o, k = 2)
        # print(f"\nmatches num = {len(matches)}")

        good_matches = []
        ratio_thresh = 0.45
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)
        # print(f"\ngood_matches num = {len(good_matches)}")

        
        if len(good_matches) >= min_match_count:
            '''
            Extract good matching points [pix]
            '''
            keypt_pix_d = np.int32( np.asarray([ keypt_d[m.queryIdx].pt for m in good_matches ]) )
            keypt_pix_o = np.int32( np.asarray([ keypt_o[m.trainIdx].pt for m in good_matches ]) )
        
            
            src_pts = np.float32([ keypt_d[m.queryIdx].pt for m in good_matches ]).reshape(-1, 1, 2)
            dst_pts = np.float32([ keypt_o[m.trainIdx].pt for m in good_matches ]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold = 5.0)
            matchesMask = mask.ravel().tolist()
            draw_params = dict(
                            # matchColor = (0, 255, 0),
                            singlePointColor = None,
                            matchesMask = matchesMask, # draw only inliers
                            flags = 2)
            
            img_sift = cv2.drawMatches(
                            img_d, 
                            keypt_d, 
                            img_o, 
                            keypt_o, 
                            good_matches,
                            None, 
                            **draw_params
                            )
            return img_sift, keypt_pix_d, keypt_pix_o
        
        else:
            print( "Not enough matches are found - {}/{}".format(len(good_matches), min_match_count) )
            return None, None, None
    
    
    def SIFTKeypointMatchingFixAmount(self, img_d, img_o, min_match_count = 10):
        """
        Args:
            img_d (ndarray): desired image
            img_o (ndarray): observed image (scene)
            min_match_count (int, optional): minimal good matching keypoint numbers. Defaults to 10.

        Returns:
            img_sift (ndarray): image with sift matching
            keypt_pix_d (ndarray): desired image keypoint pixel coordinates (2D)
            keypt_pix_o (ndarray): observed image keypoint pixel coordinates (2D)
        """
        img_d = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY)
        img_o = cv2.cvtColor(img_o, cv2.COLOR_BGR2GRAY)
        
        sift = cv2.SIFT_create()
        keypt_d, des_d = sift.detectAndCompute(img_d, None)
        keypt_o, des_o = sift.detectAndCompute(img_o, None)
        # print(f"\nkeypt_d num = {len(keypt_d)}, keypt_o num = {len(keypt_o)}")
        
        keypt_d, des_d = zip(*sorted(zip(keypt_d, des_d), key=lambda x: x[0].response, reverse=True))
        keypt_d, des_d = list(keypt_d), np.array(des_d)
        
        keypt_o, des_o = zip(*sorted(zip(keypt_o, des_o), key=lambda x: x[0].response, reverse=True))
        keypt_o, des_o = list(keypt_o), np.array(des_o)
        
        #  # Print response values of the sorted keypoints
        # print("Desired Image Keypoint Responses:")
        # for i, kp in enumerate(keypt_d):
        #     print(f"Keypoint {i+1}: Response = {kp.response}")
        
        # print("\nObserved Image Keypoint Responses:")
        # for i, kp in enumerate(keypt_o):
        #     print(f"Keypoint {i+1}: Response = {kp.response}")
        
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des_d, des_o, k=2)

        good_matches = []
        ratio_thresh = 0.45
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

        print(f"\ngood_matches num = {len(good_matches)}")
        
        if len(good_matches) >= min_match_count:
            good_matches = good_matches[: min_match_count]
            '''
            Extract good matching points [pix]
            '''
            keypt_pix_d = np.int32(np.asarray([keypt_d[m.queryIdx].pt for m in good_matches]))
            keypt_pix_o = np.int32(np.asarray([keypt_o[m.trainIdx].pt for m in good_matches]))
        
            src_pts = np.float32([keypt_d[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([keypt_o[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=5.0)
            matchesMask = mask.ravel().tolist()
            draw_params = dict(
                            # matchColor = (0, 255, 0),
                            singlePointColor=None,
                            matchesMask=matchesMask,  # draw only inliers
                            flags=2)
            
            img_sift = cv2.drawMatches(
                            img_d, 
                            keypt_d, 
                            img_o, 
                            keypt_o, 
                            good_matches,
                            None, 
                            **draw_params
                            )
            return img_sift, keypt_pix_d, keypt_pix_o
        
        else:
            print("Not enough matches are found - {}/{}".format(len(good_matches), min_match_count))
            return None, None, None
    
    
    def SIFTKeypointMatchingFixAmountFull(self, img_d, crop_x_d, crop_y_d, img_raw_o, img_o, crop_x_o, crop_y_o, min_match_count = 10):
        """
        Args:
            img_d (ndarray): desired image
            img_o (ndarray): observed image (scene)
            min_match_count (int, optional): minimal good matching keypoint numbers. Defaults to 10.

        Returns:
            img_sift (ndarray): image with sift matching
            keypt_pix_d (ndarray): desired image keypoint pixel coordinates (2D)
            keypt_pix_o (ndarray): observed image keypoint pixel coordinates (2D)
        """
        img_d = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY)
        img_o = cv2.cvtColor(img_o, cv2.COLOR_BGR2GRAY)
        img_raw_o = cv2.cvtColor(img_raw_o, cv2.COLOR_BGR2GRAY)
        
        sift = cv2.SIFT_create()
        keypt_d, des_d = sift.detectAndCompute(img_d, None)
        keypt_o, des_o = sift.detectAndCompute(img_o, None)
        # print(f"\nkeypt_d num = {len(keypt_d)}, keypt_o num = {len(keypt_o)}")
        
        keypt_d, des_d = zip(*sorted(zip(keypt_d, des_d), key=lambda x: x[0].response, reverse=True))
        keypt_d, des_d = list(keypt_d), np.array(des_d)
        
        keypt_o, des_o = zip(*sorted(zip(keypt_o, des_o), key=lambda x: x[0].response, reverse=True))
        keypt_o, des_o = list(keypt_o), np.array(des_o)
        
        #  # Print response values of the sorted keypoints
        # print("Desired Image Keypoint Responses:")
        # for i, kp in enumerate(keypt_d):
        #     print(f"Keypoint {i+1}: Response = {kp.response}")
        
        # print("\nObserved Image Keypoint Responses:")
        # for i, kp in enumerate(keypt_o):
        #     print(f"Keypoint {i+1}: Response = {kp.response}")
        
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des_d, des_o, k=2)

        good_matches = []
        ratio_thresh = 0.45
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

        print(f"\ngood_matches num = {len(good_matches)}")
        
        if len(good_matches) >= min_match_count:
            good_matches = good_matches[: min_match_count]
            '''
            Extract good matching points [pix]
            '''
            keypt_pix_d = np.int32(np.asarray([keypt_d[m.queryIdx].pt for m in good_matches]))
            keypt_pix_o = np.int32(np.asarray([keypt_o[m.trainIdx].pt for m in good_matches]))
        
            src_pts = np.float32([keypt_d[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([keypt_o[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=5.0)
            matchesMask = mask.ravel().tolist()
            draw_params = dict(
                            # matchColor = (0, 255, 0),
                            singlePointColor=None,
                            matchesMask=matchesMask,  # draw only inliers
                            flags=2)
            
            keypt_pix_d_full = keypt_pix_d + np.array([crop_x_d, crop_y_d])
            keypt_pix_o_full = keypt_pix_o + np.array([crop_x_o, crop_y_o])
            
            return keypt_pix_d_full, keypt_pix_o_full,
        
        else:
            print("Not enough matches are found - {}/{}".format(len(good_matches), min_match_count))
            return None, None
    
    
    def SIFTKeypointMatchingFixAmountFull2(self, img_d, crop_x_d, crop_y_d, img_raw_o, img_o, crop_x_o, crop_y_o, min_match_count = 10):
        """
        Args:
            img_d (ndarray): desired image
            img_o (ndarray): observed image (scene)
            min_match_count (int, optional): minimal good matching keypoint numbers. Defaults to 10.

        Returns:
            img_sift (ndarray): image with sift matching
            keypt_pix_d (ndarray): desired image keypoint pixel coordinates (2D)
            keypt_pix_o (ndarray): observed image keypoint pixel coordinates (2D)
        """
        img_d = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY)
        img_o = cv2.cvtColor(img_o, cv2.COLOR_BGR2GRAY)
        img_raw_o = cv2.cvtColor(img_raw_o, cv2.COLOR_BGR2GRAY)
        
        sift = cv2.SIFT_create()
        keypt_d, des_d = sift.detectAndCompute(img_d, None)
        keypt_o, des_o = sift.detectAndCompute(img_o, None)
        
        keypt_d, des_d = zip(*sorted(zip(keypt_d, des_d), key=lambda x: x[0].response, reverse=True))
        keypt_d, des_d = list(keypt_d), np.array(des_d)
        
        keypt_o, des_o = zip(*sorted(zip(keypt_o, des_o), key=lambda x: x[0].response, reverse=True))
        keypt_o, des_o = list(keypt_o), np.array(des_o)
        
        print(f"\nnum of keypts, des_d = {len(keypt_d)}, des_o = {len(keypt_o)}")
        
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des_d, des_o, k=2)

        good_matches = []
        ratio_thresh = 0.45
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

        print(f"\ngood_matches num = {len(good_matches)}")
        
        if len(good_matches) >= min_match_count:
            '''
            Extract good matching points [pix]
            '''
            keypt_pix_d = np.int32(np.asarray([keypt_d[m.queryIdx].pt for m in good_matches]))
            keypt_pix_o = np.int32(np.asarray([keypt_o[m.trainIdx].pt for m in good_matches]))
            
            keypt_pix_d_full = keypt_pix_d + np.array([crop_x_d, crop_y_d])
            keypt_pix_o_full = keypt_pix_o + np.array([crop_x_o, crop_y_o])

            # Remove duplicate keypoints
            unique_keypoints = list(set(zip(map(tuple, keypt_pix_d_full), map(tuple, keypt_pix_o_full))))
            print(f"\nunique_keypoints num = {len(unique_keypoints)}")
            
            # If we still have more than min_match_count keypoints, truncate to min_match_count
            if len(unique_keypoints) >= min_match_count:
                unique_keypoints = unique_keypoints[:min_match_count]
            
                # Unzip the unique keypoints back into separate arrays
                keypt_pix_d_full, keypt_pix_o_full = zip(*unique_keypoints)
                
                keypt_pix_d_full = np.array(keypt_pix_d_full)
                keypt_pix_o_full = np.array(keypt_pix_o_full)

                return keypt_pix_d_full, keypt_pix_o_full
            
            else:
                print("Not enough unique matches are found - {}/{}".format(len(unique_keypoints), min_match_count))
                return None, None
    
        else:
            print("Not enough matches are found - {}/{}".format(len(good_matches), min_match_count))
            return None, None

    def DrawHoughLines(self, img_d, crop_x_d, crop_y_d, img_raw_o, img_o, crop_x_o, crop_y_o):
        img_sift = img_raw_o.copy()
        gray = cv2.cvtColor(img_o.copy(), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        dst = cv2.Canny(gray, 1, 10, None, 3)
        # print(f"\ndst = {dst}")
            
        # linesP = cv2.HoughLinesP(dst, 1, np.pi / 180, 50, None, 50, 10)
        # if linesP is not None:
        #     for i in range(0, len(linesP)):
        #         l = linesP[i][0]
        #         cv2.line(img_sift, (l[0], l[1]), (l[2], l[3]), (0,0,255), 3, cv2.LINE_AA)
            
        #     return img_sift
                
        lines = cv2.HoughLines(dst, 1, (np.pi / 180) * 1, 5)
        # lines = cv2.HoughLines(dst, 1, (np.pi / 180) , 150, None, -2 * d2r, 2 * d2r)
        if lines is not None:
            # lines = np.asarray([line for line in lines if abs(abs(line[0][1]) - 90 * d2r) < 1 * np.pi / 180])
            lines = np.asarray([ line for line in lines if 89  * d2r <= line[0][1] <= 91 * d2r ])
            lines = sorted(lines, key=lambda x: x[0][0], reverse=True)
            print(f"\nline num = {len(lines)}")
            lines = np.asarray([lines[0], lines[-1]])
            for i in range(0, len(lines)):
                rho = lines[i][0][0]
                theta = lines[i][0][1]
                print(f"\ntheta = {theta * r2d}")
                a = cos(theta)
                b = sin(theta)
                x0 = a * rho
                y0 = b * rho
                pt1 = np.array([int(x0 + 1000*(-b)), int(y0 + 1000*(a))]) + np.array([crop_x_o, crop_y_o])
                pt2 = np.array([int(x0 - 1000*(-b)), int(y0 - 1000*(a))]) + np.array([crop_x_o, crop_y_o])
                cv2.line(img_sift, pt1, pt2, (0,255,0), 2, cv2.LINE_AA)
                # cv2.line(dst, pt1, pt2, (0,255,0), 2, cv2.LINE_AA)
        
            return img_sift, dst       

        else:
            return None, None
    
    
    def CircleFitting(self, img_crop, crop_x, crop_y, kernel = 5, cnt_area_threshold = 25, cnt_num_threshold = 20, DrawCircle = True):
        img_gray = cv2.cvtColor(img_crop.copy(), cv2.COLOR_BGR2GRAY)
        # img_gray = cv2.GaussianBlur(img_gray, (kernel, kernel), 0)
        imgimg_gray = cv2.medianBlur(img_gray, kernel)
        canny_output = cv2.Canny(img_gray, 1, 10, None, 3)
        contours, _ = cv2.findContours(canny_output, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= cnt_area_threshold]
 
        
        Circle = [None]*len(contours)
        for i, c in enumerate(contours):
            if c.shape[0] > cnt_num_threshold:
                Circle[i] = cv2.minEnclosingCircle(c)
        
        # Find the largest circle
        max_area = 0
        largest_circle = None
        for circle in Circle:
            if circle is not None:
                (x,y),r = circle
                # Calculate the area of the circle
                area = np.pi * (r ** 2)
                if area > max_area:
                    max_area = area
                    largest_circle = circle
        
        Circle = largest_circle if largest_circle else None
        if Circle is not None:
            cirlce_x, circle_y, circle_r = Circle[0][0], Circle[0][1], Circle[1]
            # cirlce_x += crop_x
            # circle_y += crop_y
            circle_param = [cirlce_x, circle_y, circle_r]
            
            img_circle = img_crop.copy()
            img_contour = img_crop.copy()
            if DrawCircle == True:
                center = (int(cirlce_x), int(circle_y))
                radius = int(circle_r)
                img_circle = cv2.circle(img_circle, center, radius, (0, 255, 0), 2)
                img_contour = cv2.drawContours(img_contour, contours, -1, (0, 255, 0), 2)  # Draw contours in green

            return Circle, np.asarray([int(cir) for cir in circle_param]), img_circle, img_contour

        else:
            return None, None, None, None
        
    def CircleFitting1(self, img_crop, crop_x, crop_y, binary_thereshold = 80, kernel = 5, cnt_area_threshold = 25):
        img_gray = cv2.cvtColor(img_crop.copy(), cv2.COLOR_BGR2GRAY)
        img_gray = cv2.medianBlur(img_gray, kernel)
        
        # Create a binary mask
        _, binary_mask = cv2.threshold(img_gray, binary_thereshold, 255, cv2.THRESH_BINARY)

        # Find contours from the binary mask
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= cnt_area_threshold]

        Circle = [None]*len(contours)
        for i, c in enumerate(contours):
            if c.shape[0] > 0:
                Circle[i] = cv2.minEnclosingCircle(c)
        print(f"\nnum of Circles = {len(Circle)}")
        
        Circle = sorted(Circle, key = lambda x: x[1])
        print(f"\nCircle = {Circle}")
        
        second_largest_circle = Circle[0]
        Circle = second_largest_circle if second_largest_circle else None
        if Circle is not None:
            circle_x, circle_y, circle_r = Circle[0][0], Circle[0][1], Circle[1]
            circle_x += crop_x
            circle_y += crop_y
            circle_param = [circle_x, circle_y, circle_r]
            
            return np.asarray([int(cir) for cir in circle_param])

        else:
            return None
    
    def CircleFitting2(self, img_crop, crop_x, crop_y, kernel = 5, DrawCircle=True):
        img_gray = cv2.cvtColor(img_crop.copy(), cv2.COLOR_BGR2GRAY)
        img_gray = cv2.medianBlur(img_gray, kernel)
        
        # Hough Circle Transform
        circles = cv2.HoughCircles(
            img_gray, 
            cv2.HOUGH_GRADIENT, 
            dp=1, 
            minDist=20, 
            param1=50, 
            param2=30, 
            minRadius=0, 
            maxRadius=0
        )
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            # Find the largest circle
            max_area = 0
            largest_circle = None
            for circle in circles[0, :]:
                x, y, r = circle
                area = np.pi * (r ** 2)
                if area > max_area:
                    max_area = area
                    largest_circle = circle
            
            if largest_circle is not None:
                cirlce_x, circle_y, circle_r = largest_circle[0], largest_circle[1], largest_circle[2]
                circle_param = [cirlce_x, circle_y, circle_r]
                
                img_circle = img_crop.copy()
                img_contour = img_crop.copy()
                if DrawCircle:
                    center = (int(cirlce_x), int(circle_y))
                    radius = int(circle_r)
                    img_circle = cv2.circle(img_circle, center, radius, (0, 255, 0), 2)
                    # You can still draw contours if needed, but contours are not used here for circle detection
                    # img_contour = cv2.drawContours(img_contour, contours, -1, (0, 255, 0), 2)

                return largest_circle, np.asarray([int(cir) for cir in circle_param]), img_circle, img_contour

        return None, None, None, None

    
    
    def EllipseFitting(self, img_crop, crop_x, crop_y, kernel = 5, cnt_area_threshold = 25, cnt_num_threshold = 20, DrawEllipse = True):
        img_gray = cv2.cvtColor(img_crop.copy(), cv2.COLOR_BGR2GRAY)
        # img_gray = cv2.GaussianBlur(img_gray, (kernel, kernel), 0)
        imgimg_gray = cv2.medianBlur(img_gray, kernel)
        canny_output = cv2.Canny(img_gray, 1, 10, None, 3)
        contours, _ = cv2.findContours(canny_output, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= cnt_area_threshold]

        
        Ellipse = [None]*len(contours)
        for i, c in enumerate(contours):
            if c.shape[0] > cnt_num_threshold:
                Ellipse[i] = cv2.fitEllipse(c)

        # Find the largest ellipse
        max_area = 0
        largest_ellipse = None
        for ellipse in Ellipse:
            if ellipse is not None:
                (x, y), (MA, ma), angle = ellipse
                # Calculate the area of the ellipse
                area = np.pi * (MA / 2) * (ma / 2)
                if area > max_area:
                    max_area = area
                    largest_ellipse = ellipse

        # Update Ellipse to keep only the largest one
        Ellipse = largest_ellipse if largest_ellipse else None
        if Ellipse is not None:
            ellipse_x, ellipse_y, ellipse_a, ellipse_b, ellipse_th = Ellipse[0][0], Ellipse[0][1], Ellipse[1][0], Ellipse[1][1], Ellipse[2]
            ellipse_x += crop_x
            ellipse_y += crop_y
            ellipse_param = [ellipse_x, ellipse_y, ellipse_a, ellipse_b, ellipse_th]
            
            img_ellpise = img_crop.copy()
            img_contour = img_crop.copy()
            if DrawEllipse == True:
                img_ellpise = cv2.ellipse(img_ellpise, Ellipse, (0, 255, 0), 2)
                img_contour = cv2.drawContours(img_contour, contours, -1, (0, 255, 0), 2)  # Draw contours in green

            return Ellipse, np.asarray([int(elp) for elp in ellipse_param]), img_ellpise, img_contour
        
        
        else:
            return None, None, None, None

    
    '''
    Computer vision functions (OpenCV and Open3D based)
    [Caution] Open3D point cloud transform follows LEFT multiplication!!! (Matrix as operator)
    T = Tn @ Tn-1 @ ... @ T1
    '''
    def O3DFrame(self, TF = np.identity(4), size = 10  * mm2m):
        """ 
        Create a coordinate frame that can be added to the open3d point cloud
        """
        mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size = size)
        mesh_frame.transform(TF)
        return mesh_frame
    
    def CalculateArrowRzy(self, vec):
        """
        (Still problematic) Calculates the rotations required to go from the vector vec to the 
        z axis vector of the original FOR. The first rotation that is 
        calculated is over the z axis. This will leave the vector vec on the
        XZ plane. Then, the rotation over the y axis. 

        Returns the angles of rotation over axis z and y required to
        get the vector vec into the same orientation as axis z
        of the original FOR

        Args:
            - vec (): 
        """
        # Rotation over z axis of the FOR
        gamma = np.arctan(vec[1] / vec[0])
        Rz = np.array([[np.cos(gamma), -np.sin(gamma), 0],
                    [np.sin(gamma), np.cos(gamma), 0],
                    [0, 0, 1]])
        # Rotate vec to calculate next rotation
        vec = Rz.T @ vec.reshape(-1,1)
        vec = vec.reshape(-1)
        # Rotation over y axis of the FOR
        beta = np.arctan(vec[0] / vec[2])
        Ry = np.array([[np.cos(beta), 0, np.sin(beta)],
                    [0, 1, 0],
                    [-np.sin(beta), 0, np.cos(beta)]])
        return Rz, Ry
    
    def CreateArrow(self, scale = 10):
        """
        (Still problematic) Create an arrow in Open3D
        """
        cone_height = scale * 0.2
        cylinder_height = scale * 0.8
        cone_radius = scale / 10
        cylinder_radius = scale / 20
        mesh_frame = o3d.geometry.TriangleMesh.create_arrow(cone_radius = 1,
            cone_height = cone_height,
            cylinder_radius = 0.5,
            cylinder_height = cylinder_height)
        return(mesh_frame)
    
    def GetArrow(self, origin = [0, 0, 0], end = None, vec = None, scale = 10):
        """
        (Still problematic) Creates an arrow from an origin point to an end point,
        or create an arrow from a vector vec starting from origin.
        Args:
            - end (): End point. [x, y, z]
            - vec (): Vector. [i, j, k]
        """
        Ry = Rz = np.eye(3)
        T = np.array([[1, 0, 0, 0], 
                    [0, 1, 0, 0], 
                    [0, 0, 1, 0], 
                    [0, 0, 0, 1]])
        T[:3, -1] = origin
        if end is not None:
            vec = np.array(end) - np.array(origin)
        elif vec is not None:
            vec = np.array(vec)
        if end is not None or vec is not None:
            scale = self.Norm(vec)
            Rz, Ry = self.CalculateArrowRzy(vec)
        mesh = self.CreateArrow(scale)
        # Create the arrow
        mesh.rotate(Ry, center = np.array([0, 0, 0]))
        mesh.rotate(Rz, center = np.array([0, 0, 0]))
        mesh.translate(origin)
        return mesh
    
    def DrawGeometry(self, pcds, lookat = p_cam_cam, front = -z_cam, up = -y_cam, zoom = 0.3, window_name = "Point cloud"):
        """
        Draw Geometries
        Args:
            - pcds (): [pcd1,pcd2,...]
        """
        o3d.visualization.draw_geometries(pcds, lookat = lookat, front = front, up = up, zoom = zoom, window_name = window_name)
    
    def DrawGeometryContinuousRotation(self, pcds):

        def rotate_view(vis):
            ctr = vis.get_view_control()
            ctr.rotate(10.0, 0.0)
            return False

        o3d.visualization.draw_geometries_with_animation_callback(pcds,
                                                                rotate_view)
    
    '''
    Generate point cloud from RGBD image, CAD model, or mesh
    '''
    def RGBD2PCD(self, color_image, depth_image, fx, fy, cx, cy, W, H):
        """
        depth_image shape: (H, W, 3)
        """
        o3d_color = o3d.geometry.Image(color_image)
        o3d_depth = o3d.geometry.Image(depth_image)
        o3d_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d_color, o3d_depth, convert_rgb_to_intensity = False)
        pinhole_camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(o3d_rgbd, pinhole_camera_intrinsic)
        points, colors = np.asarray(pcd.points), np.asarray(pcd.colors)
        return pcd, points, colors
    
    def Pix2Coord3D(self, rgb_pix, depth, fx, fy, cx, cy, W, H, u_shift = 0, v_shift = 0, depth_scale = 10 ** (-3)):
        """
        depth_image shape: (H, W)
        """
        u_original = rgb_pix[:, 0] + u_shift
        v_original = rgb_pix[:, 1] + v_shift
        Z = depth_scale * depth
        X = (u_original - cx) * Z / fx
        Y = (v_original - cy) * Z / fy
        return np.array([X, Y, Z]).T
    
    def RGBD2PointsColors(self, color_image, depth_image, fx, fy, cx, cy, W, H, u_shift = 0, v_shift = 0, depth_scale = 10 ** (-3)):
        """
        depth_image shape: (H, W)
        """
        if (np.shape(color_image)[0] == np.shape(depth_image)[0] == H and np.shape(color_image)[1] == np.shape(depth_image)[1] == W):
            valid_depth_mask = depth_image > 0
            valid_depth = depth_image[valid_depth_mask]
            v_indices, u_indices = np.indices((H, W))
            u_original = u_indices[valid_depth_mask] + u_shift
            v_original = v_indices[valid_depth_mask] + v_shift
            Z = depth_scale * valid_depth
            X = (u_original - cx) * Z / fx
            Y = (v_original - cy) * Z / fy
            points = np.stack((X, Y, Z), axis=-1)
            colors = color_image[valid_depth_mask] / 255.0
            points, colors = np.asarray(points), np.asarray(colors)
            return points, colors
        else: 
            return None, None
    
    def PointsColors2PCD(self, points, colors):
        points, colors = np.asarray(points), np.asarray(colors)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)        
        return pcd
    
    def Points2PCD(self, points, color = [0, 1, 0]):
        points = np.asarray(points)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.paint_uniform_color(color)       
        return pcd
    
    def CAD2PCD(self, textured_mesh, pcd_num = 2000, scale = 10 ** (0), scale_centre = np.zeros(3), T_reorient_mesh = np.identity(4)):
        # textured_mesh.scale(1 / 100, center=textured_mesh.get_center())
        textured_mesh.scale(scale, center = scale_centre)
        pcd_mesh = textured_mesh.sample_points_uniformly(number_of_points = pcd_num)
        pcd_mesh.transform(T_reorient_mesh)
        textured_mesh.transform(T_reorient_mesh)
        return pcd_mesh
    
    def CAD2PCD2(self, textured_mesh, scale = 10 ** (-2), scale_centre = np.zeros(3), pcd_num = 2000, T_reorient_mesh = np.identity(4)):
        # textured_mesh.scale(1 / 100, center=textured_mesh.get_center())
        textured_mesh.scale(scale, center = scale_centre)
        
        pcd_mesh = textured_mesh.sample_points_uniformly(number_of_points = pcd_num)
        
        target = o3d.geometry.PointCloud()
        target_points = np.asarray(pcd_mesh.points)
        target_colors = np.asarray(pcd_mesh.colors)
        target.points = o3d.utility.Vector3dVector(target_points)
        target.colors = o3d.utility.Vector3dVector(target_colors)
        target.paint_uniform_color([0.7, 0.7, 0.7])
        
        target.transform(T_reorient_mesh)
        textured_mesh.transform(T_reorient_mesh)
        return target
    
    
    '''
    Point cloud processing functions
    '''
    def PCDPoints(self, pcd):
        return np.asarray(pcd.points)
    
    def PCDColors(self, pcd): 
        return np.asarray(pcd.colors)
    
    def PCDPoints3ByN(self, pcd):
        return np.asarray(pcd.points).T
    
    def PCDColors3ByN(self, pcd):
        return np.asarray(pcd.colors).T
        
    def DownsamplePCDs(self, pcds, voxel_size = 10 ** (-3), copy_or_not = True):
        return [copy.deepcopy(pcd).voxel_down_sample(voxel_size = voxel_size) for pcd in pcds] if copy_or_not == True else [pcd.voxel_down_sample(voxel_size = voxel_size) for pcd in pcds]
    
    def RemoveOutliersPCD(self, pcd_input, nn, std_multiplier, copy_or_not = True):
        """
        Statistical outlier removal
        """
        pcd = copy.deepcopy(pcd_input) if copy_or_not == True else pcd_input
        pcd.remove_non_finite_points()
        pcd_outlier_removed, filtered_idx = pcd.remove_statistical_outlier(nn, std_multiplier)
        outliers = pcd.select_by_index(filtered_idx, invert=True)
        outliers.paint_uniform_color([0, 1, 0])    
        return pcd_outlier_removed, outliers

    def ClipDistancePCD(self, pcd_input, distance_range, axis = 2, copy_or_not = True):
        min_d, max_d = distance_range
        pcd = copy.deepcopy(pcd_input) if copy_or_not == True else pcd_input
        points = np.asarray(pcd.points)
        inliers = [i for i, p in enumerate(points) if p[axis] >= min_d and p[axis] <= max_d]
        pcd = pcd.select_by_index(inliers)
        return pcd, inliers
    
    def ClipDistanceInPlanePCD(self, pcd_input, normal, centre, copy_or_not = True):
        pcd = copy.deepcopy(pcd_input) if copy_or_not == True else pcd_input
        points = np.asarray(pcd.points)
        inliers = [i for i, p in enumerate(points) if np.dot(p - centre, normal) <= 0]
        pcd = pcd.select_by_index(inliers)
        return pcd, inliers
        
    
    def TransformPCDs(self, pcds, T, copy_or_not = True):
        return [copy.deepcopy(pcd).transform(T) for pcd in pcds] if copy_or_not == True else [pcd.transform(T) for pcd in pcds]
    
    
    '''
    Point cloud feature extraction
    '''
    def PCDSurfaceNormalEstimation(self, pcd, radius_normals):
        pcd.estimate_normals(search_param = o3d.geometry.KDTreeSearchParamHybrid(radius = radius_normals, max_nn = 16), fast_normal_computation = True)
        # Adjust normal vector direction to face toward frame origin
        pcd.orient_normals_towards_camera_location(camera_location = np.zeros(3))
        normals = np.asarray(pcd.normals)
        normal_mean = np.mean(normals, axis=0)
        normal_estimate = self.Normalized(normal_mean)
        return pcd, normal_estimate
    
    def PCDColorMaskHSV(self, pcd, min_hsv, max_hsv):
        """
        Remove points in the point cloud within the specified HSV color range.

        Args:
        - points (np.ndarray): The input point cloud points.
        - colors (np.ndarray): The colors associated with the points.
        - min_hsv (np.array): The minimum HSV color range.
        - max_hsv (np.array): The maximum HSV color range.

        Returns:
        - np.ndarray: The filtered points.
        - np.ndarray: The filtered colors.
        """
        points, colors = np.asarray(pcd.points), np.asarray(pcd.colors)
        colors = (colors * 255).astype(np.uint8)  # Convert to 0-255 range
        # Convert RGB to HSV
        colors_hsv = cv2.cvtColor(colors.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
        # Create mask for colors within the HSV range
        mask = cv2.inRange(colors_hsv, min_hsv, max_hsv)
        inliers = [i for i, e in enumerate(mask) if e != 0]
        # Apply the mask to filter points and colors
        masked_points = np.asarray( points[inliers].reshape(-1, 3) )
        masked_colors = np.asarray( (colors[inliers] / 255.0).reshape(-1, 3) )
        # Create masked point cloud
        masked_pcd = o3d.geometry.PointCloud()
        masked_pcd.points = o3d.utility.Vector3dVector(masked_points)
        masked_pcd.colors = o3d.utility.Vector3dVector(masked_colors)
        return masked_pcd, masked_points, masked_colors, inliers
    
    def PointsColorsMaskHSV(self, points, colors, min_hsv, max_hsv):
        """
        Remove points in the point cloud within the specified HSV color range.

        Args:
        - points (np.ndarray): The input point cloud points.
        - colors (np.ndarray): The colors associated with the points.
        - min_hsv (np.array): The minimum HSV color range.
        - max_hsv (np.array): The maximum HSV color range.

        Returns:
        - np.ndarray: The filtered points.
        - np.ndarray: The filtered colors.
        """
        points, colors = np.asarray(points), np.asarray(colors)
        colors = (colors * 255).astype(np.uint8)  # Convert to 0-255 range
        # Convert RGB to HSV
        colors_hsv = cv2.cvtColor(colors.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
        # Create mask for colors within the HSV range
        mask = cv2.inRange(colors_hsv, min_hsv, max_hsv)
        inliers = [i for i, e in enumerate(mask) if e != 0]
        # Apply the mask to filter points and colors
        masked_points = np.asarray( points[inliers].reshape(-1, 3) )
        masked_colors = np.asarray( (colors[inliers] / 255.0).reshape(-1, 3) )
        return masked_points, masked_colors
    
    def PCDColorMaskRGB(self, pcd, min_rgb, max_rgb):
        """
        Remove points in the point cloud within the specified RGB color range.

        Args:
        - points (np.ndarray): The input point cloud points.
        - colors (np.ndarray): The colors associated with the points.
        - min_rgb (np.array): The minimum RGB color range.
        - max_rgb (np.array): The maximum RGB color range.

        Returns:
        - np.ndarray: The filtered points.
        - np.ndarray: The filtered colors.
        """
        points, colors = np.asarray(pcd.points), np.asarray(pcd.colors)
        colors = (colors * 255).astype(np.uint8)
        colors_rgb = colors.reshape(-1, 1, 3)
        mask = cv2.inRange(colors_rgb, min_rgb, max_rgb)
        inliers = [i for i, e in enumerate(mask) if e != 0]
        # Apply the mask to filter points and colors
        masked_points = np.asarray( points[inliers].reshape(-1, 3) )
        masked_colors = np.asarray( (colors[inliers] / 255.0).reshape(-1, 3) )
        # Create masked point cloud
        masked_pcd = o3d.geometry.PointCloud()
        masked_pcd.points = o3d.utility.Vector3dVector(masked_points)
        masked_pcd.colors = o3d.utility.Vector3dVector(masked_colors)
        return masked_pcd, masked_points, masked_colors, inliers
        
    def PointsColorsMaskRGB(self, points, colors, min_rgb, max_rgb):
        """
        Remove points in the point cloud within the specified RGB color range.

        Args:
        - points (np.ndarray): The input point cloud points.
        - colors (np.ndarray): The colors associated with the points.
        - min_rgb (np.array): The minimum RGB color range.
        - max_rgb (np.array): The maximum RGB color range.

        Returns:
        - np.ndarray: The filtered points.
        - np.ndarray: The filtered colors.
        """
        points, colors = np.asarray(points), np.asarray(colors)
        colors = (colors * 255).astype(np.uint8)  # Convert to 0-255 range
        colors_rgb = colors.reshape(-1, 1, 3)
        mask = cv2.inRange(colors_rgb, min_rgb, max_rgb)
        inliers = [i for i, e in enumerate(mask) if e != 0]
        # Apply the mask to filter points and colors
        masked_points = np.asarray( points[inliers].reshape(-1, 3) )
        masked_colors = np.asarray( (colors[inliers] / 255.0).reshape(-1, 3) )
        return masked_points, masked_colors
    
    def PCDColorMaskHSVRGB(self, pcd_input, min_hsv, max_hsv, min_rgb, max_rgb):
        """
        Remove points in the point cloud within the specified HSV color range.

        Args:
        - points (np.ndarray): The input point cloud points.
        - colors (np.ndarray): The colors associated with the points.
        - min_hsv (np.array): The minimum HSV color range.
        - max_hsv (np.array): The maximum HSV color range.

        Returns:
        - np.ndarray: The filtered points.
        - np.ndarray: The filtered colors.
        """
        pcd = copy.deepcopy(pcd_input)
        points, colors = np.asarray(pcd.points), np.asarray(pcd.colors)
        colors = (colors * 255).astype(np.uint8)  # Convert to 0-255 range
        
        # Convert RGB to HSV
        colors_hsv = cv2.cvtColor(colors.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
        mask_hsv = cv2.inRange(colors_hsv, min_hsv, max_hsv)
        
        colors_rgb = colors.reshape(-1, 1, 3)
        mask_rgb = cv2.inRange(colors_rgb, min_rgb, max_rgb)
        mask = mask_hsv + mask_rgb
        
        inliers = [i for i, e in enumerate(mask) if e != 0]
        # Apply the mask to filter points and colors
        masked_points = np.asarray( points[inliers].reshape(-1, 3) )
        masked_colors = np.asarray( (colors[inliers] / 255.0).reshape(-1, 3) )
        # Create masked point cloud
        masked_pcd = o3d.geometry.PointCloud()
        masked_pcd.points = o3d.utility.Vector3dVector(masked_points)
        masked_pcd.colors = o3d.utility.Vector3dVector(masked_colors)
        return masked_pcd, masked_points, masked_colors, inliers
    
    def RemovePlanePCD(self, pcd, distance_threshold, ransac_n, num_iterations):
        plane_model, inliers = pcd.segment_plane(distance_threshold = distance_threshold, ransac_n = ransac_n, num_iterations = num_iterations)
        removed_plane = pcd.select_by_index(inliers)
        pcd_plane_removed = pcd.select_by_index(inliers, invert=True)
        return pcd_plane_removed, removed_plane
    
    def SinglePlaneSegment(self, pcd, distance_threshold, ransac_n, num_iterations):
        plane_model, inliers = pcd.segment_plane(distance_threshold = distance_threshold, ransac_n = ransac_n, num_iterations = num_iterations)
        [a, b, c, d] = plane_model
        plane_normal = self.Normalized(np.array([a, b, c]))
        inlier_cloud = pcd.select_by_index(inliers)
        outlier_cloud = pcd.select_by_index(inliers, invert=True)
        inlier_cloud.paint_uniform_color([1.0, 0, 0])
        outlier_cloud.paint_uniform_color([0, 0, 1])
        return plane_model, plane_normal, inlier_cloud, outlier_cloud
    
    def MultiplePlaneSegments(self, rest, max_plane_idx, distance_threshold, ransac_n, num_iterations):
        segment_models={}
        segments={}
        merged_segments = o3d.geometry.PointCloud()
        
        for i in range(max_plane_idx):
            segment_models[i], inliers = rest.segment_plane(distance_threshold = distance_threshold, ransac_n = ransac_n, num_iterations = num_iterations)
            segments[i] = rest.select_by_index(inliers)
            rest = rest.select_by_index(inliers, invert = True)
            print("Segmenting planes",i,"/",max_plane_idx,"done.")
            merged_segments += segments[i]
        source = merged_segments
        return source, rest
    
    '''
    Point cloud global registration
    Code credit: Open3D and https://github.com/hankyang94/teaser_fpfh_threedmatch_python/blob/master/helpers.py
    '''
    def ExtractFPFHFeature(self, pcd, voxel_size):
        radius_normal = voxel_size * 2
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

        radius_feature = voxel_size * 5
        fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
        return np.array(fpfh.data).T, fpfh

    def FindKNNCPU(self, feat0, feat1, knn=1, return_distance=False):
        feat1tree = cKDTree(feat1)
        dists, nn_inds = feat1tree.query(feat0, k=knn, n_jobs=-1)
        if return_distance:
            return nn_inds, dists
        else:
            return nn_inds

    def CorrespondenceIndices(self, feats0, feats1, mutual_filter=True):
        nns01 = self.FindKNNCPU(feats0, feats1, knn=1, return_distance=False)
        corres01_idx0 = np.arange(len(nns01))
        corres01_idx1 = nns01

        if not mutual_filter:
            return corres01_idx0, corres01_idx1

        nns10 = self.FindKNNCPU(feats1, feats0, knn=1, return_distance=False)
        corres10_idx1 = np.arange(len(nns10))
        corres10_idx0 = nns10

        mutual_filter = (corres10_idx0[corres01_idx1] == corres01_idx0)
        corres_idx0 = corres01_idx0[mutual_filter]
        corres_idx1 = corres01_idx1[mutual_filter]

        return corres_idx0, corres_idx1
    
    def FindCorrespondences(self, feats0, feats1, pcd0, pcd1, mutual_filter=True):
        corres_idx0, corres_idx1 = self.CorrespondenceIndices(feats0, feats1, mutual_filter)
        corr0 = self.PCDPoints(pcd0)[corres_idx0, :] # np array of size 3 by num_corrs
        corr1 = self.PCDPoints(pcd1)[corres_idx1, :] # np array of size 3 by num_corrs
        
        num_corrs = np.shape(corr0)[0]
        print(f"----- FPFH generates {num_corrs} putative correspondences -----")

        # Point clouds together with feature correspondences
        points = np.concatenate((corr0, corr1), axis=0)
        lines = []
        for i in range(num_corrs):
            lines.append([i, i + num_corrs])
        print(f"\nlines = {lines}")
        colors = [np.array([0, 1, 0]) for i in range(len(lines))] # Draw green lines
        line_set = o3d.geometry.LineSet(points = o3d.utility.Vector3dVector(points), lines = o3d.utility.Vector2iVector(lines))
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
        
    def FPFHGlobalRegistration(self, source, target, source_fpfh, target_fpfh, voxel_size):
        distance_threshold = voxel_size * 1.5
        # distance_threshold = voxel_size * 10
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source, target, source_fpfh, target_fpfh, True,
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            3, [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                    0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    distance_threshold)
            ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
        return result
    
    def FastGlobalRegistration(self, source, target, source_fpfh, target_fpfh, voxel_size):
        distance_threshold = voxel_size * 1.5
        result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
            source, target, source_fpfh, target_fpfh,
            o3d.pipelines.registration.FastGlobalRegistrationOption(
                maximum_correspondence_distance=distance_threshold))
        return result