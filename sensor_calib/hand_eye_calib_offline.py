import csv
import numpy as np
import cv2 as cv
# from utils import *
from tmr_utils import TMRUtils
tmr = TMRUtils()

DIR_datalog = "/home/rmml01/sup_tms/tmr_ws/datalog/hand_eye_calib"

'''
D405 calib
'''
# date = "/240910"
# device_type = "d405"
# poses_data_name = "/d405_sub_for_calib_poses-2024_09_10-20_16_24.csv"

'''
D435 calib
'''
date = "/250408"
device_type = "d435"
poses_data_name = "/hand_eye_calib_record_2025-04-08_16-36-31.csv"

path_rgb = DIR_datalog + "/calib_caps" + date + "/caps_eih_" + device_type + "/rgb_eih_" + device_type
path_poses = DIR_datalog + poses_data_name

print(f"\npath_rgb = {path_rgb}")
print(f"\npath_poses = {path_poses}")

class EMPTY_CLASS:
    pass

GLOBAL = EMPTY_CLASS()

GLOBAL.chessboard = EMPTY_CLASS()

GLOBAL.chessboard.img_h = 480
GLOBAL.chessboard.img_w = 640

'''
Don't mess up with heigh and width. It'll cause the wrong result!!!
'''
# Chessboard lying down
# GLOBAL.chessboard.pattern_h = 8 # row
# GLOBAL.chessboard.pattern_w = 6 # column

# Chessboard standing up
GLOBAL.chessboard.pattern_h = 6 # row
GLOBAL.chessboard.pattern_w = 8 # column

GLOBAL.chessboard.grid_len = 25 # [mm]

r2d = 180 / np.pi
d2r = 1 / r2d
mm2m = 1 / 1000
m2mm = 1000

def FrameToImage(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2RGB)

def ReadImage(path):
    return FrameToImage(cv.imread(path))

def FindCornerPoints(imgs):
    per_obj_points = np.empty(
        (GLOBAL.chessboard.pattern_h * GLOBAL.chessboard.pattern_w, 3),
        dtype=np.float32)
    per_obj_points[:, :2] = \
        np.mgrid[:GLOBAL.chessboard.pattern_h, :GLOBAL.chessboard.pattern_w] \
        .transpose().reshape((-1, 2)) * GLOBAL.chessboard.grid_len
    per_obj_points[:, 2] = 0
    obj_points = list()
    img_points = list()
    for img in imgs:
        img = img.copy()
        gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)

        ret, corners = cv.findChessboardCorners(
            gray,
            (GLOBAL.chessboard.pattern_h, GLOBAL.chessboard.pattern_w),
            None)

        if not ret:
            continue

        obj_points.append(per_obj_points)

        corners = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1),
            (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 40, 0.001)).reshape((-1, 2))

        img = cv.drawChessboardCorners(
            img, (GLOBAL.chessboard.pattern_h, GLOBAL.chessboard.pattern_w),
            corners, ret)

        cv.imshow("checkerboard img", img)
        cv.waitKey(0)

        img_points.append(corners)

    obj_points = np.stack(obj_points, axis=0).astype(np.float64)
    img_points = np.stack(img_points, axis=0).astype(np.float64)

    return obj_points, img_points

def EIHCalib(camera_mat, camera_distort, Ts_b_f, imgs):
    obj_points, img_points = FindCornerPoints(imgs)

    Ts_cam_obj = list()

    for T_b_f, img, cur_obj_points, cur_img_points \
    in zip(Ts_b_f, imgs, obj_points, img_points):
        success, rvec, tvec = cv.solvePnP(
            objectPoints = cur_obj_points,
            imagePoints = cur_img_points[:, None, :],
            cameraMatrix = camera_mat,
            distCoeffs = camera_distort,
            flags = cv.SOLVEPNP_EPNP)

        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv.Rodrigues(rvec)[0].reshape((3, 3)), tvec.reshape(-1)
        Ts_cam_obj.append(T)

    Ts_cam_obj = np.stack(Ts_cam_obj, axis=0)

    R, t = cv.calibrateHandEye(
        R_gripper2base=Ts_b_f[:, :3, :3],
        t_gripper2base=Ts_b_f[:, :3, 3],
        R_target2cam=Ts_cam_obj[:, :3, :3],
        t_target2cam=Ts_cam_obj[:, :3, 3],
        # method=cv.CALIB_HAND_EYE_TSAI
        # method=cv.CALIB_HAND_EYE_PARK
        method=cv.CALIB_HAND_EYE_HORAUD
        # method=cv.CALIB_HAND_EYE_ANDREFF
        # method=cv.CALIB_HAND_EYE_DANIILIDIS
    )

    T_f_cam = np.eye(4)
    T_f_cam[:3, :3], T_f_cam[:3, 3] = R,  t.reshape(-1)

    return T_f_cam

def compute_pose_f_cam(camera_mat, camera_distort, Ts_b_f, imgs):
    return EIHCalib(camera_mat, camera_distort, Ts_b_f, imgs)

def main():
    if device_type == "d435":
        '''
        D435
        serial_no = "140122078628"
        '''
        fx, fy, cx, cy = 604.913, 604.633, 317.603, 242.478
        camera_mat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        camera_distort = np.zeros((1, 5))
        
    # elif device_type == "d405":
    #     '''
    #     D405
    #     serial_no = "128422270894"
    #     '''
    #     fx, fy, cx, cy = 428.099, 427.559, 319.289, 242.144
    #     camera_mat = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    #     camera_distort = np.zeros((1, 5))

    print(f"\ncamera_mat = {camera_mat}")
    print(f"\ncamera_distort = {camera_distort}")

    # Calibration poses
    reader = csv.reader(open(path_poses, "rt"), delimiter=",")
    csv_data = list(reader)
    csv_data = [item[1:] for item in csv_data]
    pose_b_f = np.array(csv_data[1:]).astype("float")
    print(f"\npose_b_f = \n {pose_b_f}")
    
    img_num = len(pose_b_f)
    Ts_b_f = list()
    imgs = list()

    for i in range(img_num):
        # if i == 3:
        #     continue
        
        if i > 10:
            break
        
        imgs.append(ReadImage(f"{path_rgb}/rgb_eih_{device_type}_{i}.png"))
        pose = pose_b_f[i]
        Ts_b_f.append(tmr.R6Pose2SE3(pose))

    Ts_b_f = np.stack(Ts_b_f, axis=0)

    T_f_cam = EIHCalib(camera_mat, camera_distort,
                       Ts_b_f,
                       imgs,
                      )

    ''' Hand-eye calibration result '''
    print(f"\nT_f_cam = \n {T_f_cam}")
    
    # Convert to other representations
    zyxEuler_f_cam = tmr.Rot2zyxEuler(T_f_cam[:3, :3])    
    
    p_f_cam = T_f_cam[:3, 3]

    pose_f_cam = np.array([p_f_cam[0], p_f_cam[1], p_f_cam[2], zyxEuler_f_cam[2], zyxEuler_f_cam[1], zyxEuler_f_cam[0]])
    pose_f_cam_meter_rad = pose_f_cam.copy()
    pose_f_cam_meter_rad[0:3] *= mm2m
    pose_f_cam_meter_rad[3:6] *= d2r
    
    pos_quat_f_cam = tmr.R6Pose2PosQuat(pose_f_cam)
    pos_quat_f_cam_meter = pos_quat_f_cam.copy()
    pos_quat_f_cam_meter[0:3] *= mm2m

    print(f"\npose_f_cam [mm, deg] = \n {pose_f_cam.tolist()}")
    print(f"\npose_f_cam [m, rad] = \n {pose_f_cam_meter_rad.tolist()}")
    print(f"\npos_quat_f_cam [m, quat] = \n {pos_quat_f_cam_meter.tolist()}")
    
if __name__ == "__main__":
    main()