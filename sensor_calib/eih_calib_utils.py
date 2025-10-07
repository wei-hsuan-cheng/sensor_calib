import numpy as np
import cv2 as cv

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

        # cv.imshow("checkerboard img", img)
        # cv.waitKey(0)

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