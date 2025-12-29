import numpy as np
import cv2

# --- 1. 配置参数 ---

# 相机参数文件
CAMERA_PARAMS_FILE = 'camera_full_params.npz'

# 二维像素坐标文件
POINTS_2D_FILE = 'points_2d.txt'

# 已知物体尺寸 (真实世界高度)
KNOWN_OBJECT_HEIGHT_MM = 19.0  # 18mm

# 已知物体在图像中的像素高度
KNOWN_OBJECT_PIXEL_HEIGHT = 100 # 47px

# 输出文件 (相机坐标系)
POINTS_3D_CAMERA_OUTPUT = 'sanwei-point-camera.txt'

# 输出文件 (世界坐标系，若有外参则启用)
POINTS_3D_WORLD_OUTPUT = 'sanwei-point-world.txt'

# --- 2. 加载相机参数 ---

print("正在加载相机参数...")
try:
    with np.load(CAMERA_PARAMS_FILE) as data:
        K = data['K']
        D = data['D']
        R_list = data['R_list']
        tvecs = data['tvecs']
    print("相机参数加载成功。")
except FileNotFoundError:
    print(f"错误: 找不到相机参数文件 '{CAMERA_PARAMS_FILE}'。")
    exit()

# --- 3. 加载并处理二维点 ---

# --- 3. 加载并处理二维点 ---

print(f"\n正在加载二维像素坐标文件 '{POINTS_2D_FILE}'...")
try:
    # 加载数据，跳过标题行
    points_data = np.loadtxt(POINTS_2D_FILE, encoding='utf-8', skiprows=7)
    print(f"加载的数据形状: {points_data.shape}")

    # 原始数据有三列: [ID, u, v]
    # 我们需要提取 u 和 v，也就是第二列和第三列 (索引为 1 和 2)
    # 修改这里，从[:, :2] 改为 [:, 1:]
    points_2d_pixel = points_data[:, 1:]  # 这会选取所有行，以及从第2列开始到最后的所有列

    # 确保点集是 (N, 2) 的二维矩阵
    if points_2d_pixel.ndim != 2 or points_2d_pixel.shape[1] != 2:
        raise ValueError(f"点集格式错误，期望 (N, 2)，实际为 {points_2d_pixel.shape}")

    # 转换为 float32 并确保内存连续
    points_2d_pixel = np.ascontiguousarray(points_2d_pixel, dtype=np.float32)

    print(f"成功加载并处理 {len(points_2d_pixel)} 个二维点。")
    print("前5个点示例 (u, v):\n", points_2d_pixel[:5])
except FileNotFoundError:
    print(f"错误: 找不到二维点文件 '{POINTS_2D_FILE}'。")
    exit()
except Exception as e:
    print(f"读取或处理二维点文件时出错: {e}")
    exit()
# --- 4. 畸变校正与深度计算 ---

fx = K[0, 0]
fy = K[1, 1]
focal_length = (fx + fy) / 2.0
print(f"\n等效焦距: {focal_length:.2f} px")

depth_z_mm = (focal_length * KNOWN_OBJECT_HEIGHT_MM) / KNOWN_OBJECT_PIXEL_HEIGHT
print(f"估计深度 Z = {depth_z_mm:.2f} mm")

print("\n开始进行畸变校正...")
points_undistorted = cv2.undistortPoints(points_2d_pixel, K, D)
points_undistorted = points_undistorted.reshape(-1, 2)
print("畸变校正完成。")

# --- 5. 反投影到相机坐标系 ---

print("\n开始反投影到相机坐标系...")
points_3d_camera = np.zeros((len(points_undistorted), 3), dtype=np.float32)
points_3d_camera[:, 0] = depth_z_mm * points_undistorted[:, 0]
points_3d_camera[:, 1] = depth_z_mm * points_undistorted[:, 1]
points_3d_camera[:, 2] = depth_z_mm

print("反投影完成。")
print("前5个三维点 (相机坐标系，单位: mm):\n", points_3d_camera[:5])

np.savetxt(POINTS_3D_CAMERA_OUTPUT, points_3d_camera, fmt='%.4f')
print(f"\n相机坐标系三维点已保存到 '{POINTS_3D_CAMERA_OUTPUT}'。")

# --- 6. (可选) 转换到世界坐标系 ---

if len(R_list) > 0 and len(tvecs) > 0:
    print("\n发现外参，尝试转换到世界坐标系...")
    R = R_list[0]
    tvec = tvecs[0]

    points_3d_homogeneous = np.hstack([points_3d_camera, np.ones((len(points_3d_camera), 1))])
    transform_matrix = np.hstack([R, tvec.reshape(3, 1)])
    points_3d_world = (transform_matrix @ points_3d_homogeneous.T).T[:, :3]

    print("世界坐标系转换完成。")
    print("前5个三维点 (世界坐标系，单位: mm):\n", points_3d_world[:5])

    np.savetxt(POINTS_3D_WORLD_OUTPUT, points_3d_world, fmt='%.4f')
    print(f"\n世界坐标系三维点已保存到 '{POINTS_3D_WORLD_OUTPUT}'。")
else:
    print("\n未找到有效的外参，跳过世界坐标系转换。")

print("\n--- 任务完成 ---")