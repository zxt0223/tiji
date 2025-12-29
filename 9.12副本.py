# -*- coding: utf-8 -*-
"""
9.12 最终版：反投影 + 用绿色条纹 Z 值生成薄层底面
author: you
date  : 2025-11-24
"""
import numpy as np
import cv2
from pathlib import Path

# ---------------- 参数 ----------------
CAMERA_PARAMS_FILE = 'camera_full_params.npz'
POINTS_2D_FILE     = 'points_2d.txt'
GREEN_FILE         = 'di-3d-points.txt'   # 绿色条纹
OUT_CAM            = 'sanwei-point-camera-new.txt'
OUT_WORLD          = 'sanwei-point-world.txt'
# ------------------------------------

def main():
    # 1. 相机参数
    with np.load(CAMERA_PARAMS_FILE) as data:
        K = data['K']
        D = data['D']
        R_list = data['R_list']
        tvecs = data['tvecs']

    # 2. 二维像素点（指定 utf-8，跳过表头）
    pts2d = np.loadtxt(POINTS_2D_FILE, skiprows=7, encoding='utf-8')[:, 1:3].astype(np.float32)

    # 3. 用绿色条纹定深度薄层
    stripe = np.loadtxt(GREEN_FILE)                 # 绿色条纹
    z_min  = stripe[:, 2].min() - 0.5               # 比绿色最低再低 0.5 mm
    z_max  = stripe[:, 2].min() + 0.5               # 薄层 1 mm
    depth_z_mm = np.random.uniform(z_min, z_max)    # 单点可同，可每点不同

    # 4. 畸变校正
    pts_und = cv2.undistortPoints(pts2d, K, D).reshape(-1, 2)

    # 5. 反投影（相机坐标系）
    pts3d_cam = np.zeros((len(pts_und), 3), np.float32)
    pts3d_cam[:, :2] = depth_z_mm * pts_und
    pts3d_cam[:, 2]  = depth_z_mm

    # 6. 验证
    print('新生成红色 Z 前5:', pts3d_cam[:5, 2])
    print('新生成红色 Z min/max:', pts3d_cam[:, 2].min(), pts3d_cam[:, 2].max())

    # 7. 保存相机坐标系
    np.savetxt(OUT_CAM, pts3d_cam, fmt='%.4f')
    print(f'相机系三维点已保存 → {OUT_CAM}')

    # 8. （可选）世界坐标系
    if len(R_list) > 0 and len(tvecs) > 0:
        R, t = R_list[0], tvecs[0].ravel()
        T = np.hstack([R, t.reshape(3, 1)])
        pts3d_world = (T @ np.hstack([pts3d_cam, np.ones((len(pts3d_cam), 1))]).T).T[:, :3]
        np.savetxt(OUT_WORLD, pts3d_world, fmt='%.4f')
        print(f'世界系三维点已保存 → {OUT_WORLD}')

    print('--- 反投影完成，Z 层位已对齐绿色条纹 ---')

if __name__ == '__main__':
    main()