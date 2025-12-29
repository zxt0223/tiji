import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd
import cv2
import os
from mpl_toolkits.mplot3d import Axes3D
#

def load_camera_params(params_path):
    """加载相机标定参数"""
    data = np.load(params_path)

    camera_matrix = data['K']  # 内参矩阵
    dist_coeffs = data['D']  # 畸变系数
    R_list = data['R_list']  # 旋转矩阵列表
    tvecs = data['tvecs']  # 平移向量列表

    # 将旋转矩阵转换为旋转向量
    rvecs = []
    for R in R_list:
        rvec, _ = cv2.Rodrigues(R)
        rvecs.append(rvec)
    rvecs = np.array(rvecs)

    print(f"相机内参矩阵形状: {camera_matrix.shape}")
    print(f"畸变系数形状: {dist_coeffs.shape}")
    print(f"旋转向量形状: {rvecs.shape}")
    print(f"平移向量形状: {tvecs.shape}")

    return camera_matrix, dist_coeffs, rvecs, tvecs


def load_stripe_centers_with_debug(base_path, num_poses=7, num_stripes=14):
    """加载所有条纹中心点数据，包含详细调试信息"""
    stripe_centers = []

    for pose_idx in range(1, num_poses + 1):
        pose_centers = []
        folder_path = os.path.join(base_path, f"stripes_manual_extraction{pose_idx}")

        print(f"\n=== 检查位姿 {pose_idx} ===")
        print(f"文件夹路径: {folder_path}")

        if not os.path.exists(folder_path):
            print(f"❌ 错误: 文件夹不存在!")
            for _ in range(num_stripes):
                pose_centers.append(np.array([]))
        else:
            print(f"✅ 文件夹存在")
            # 列出文件夹内容
            subdirs = [d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))]
            print(f"子文件夹: {sorted(subdirs)}")

            for stripe_idx in range(1, num_stripes + 1):
                stripe_folder = os.path.join(folder_path, f"stripe_{stripe_idx:02d}")
                center_file = os.path.join(stripe_folder, "centers.npy")

                if os.path.exists(center_file):
                    try:
                        centers = np.load(center_file)
                        print(f"✅ 条纹 {stripe_idx:2d}: 成功加载 {len(centers)} 个点")
                        pose_centers.append(centers)
                    except Exception as e:
                        print(f"❌ 条纹 {stripe_idx:2d}: 加载失败 - {e}")
                        pose_centers.append(np.array([]))
                else:
                    print(f"❌ 条纹 {stripe_idx:2d}: 文件不存在 - {center_file}")
                    pose_centers.append(np.array([]))

        stripe_centers.append(pose_centers)

    return stripe_centers


def undistort_points(points, camera_matrix, dist_coeffs):
    """对点进行去畸变"""
    if len(points) == 0:
        return points

    try:
        points = points.reshape(-1, 1, 2).astype(np.float32)
        undistorted_points = cv2.undistortPoints(points, camera_matrix, dist_coeffs, P=camera_matrix)
        return undistorted_points.reshape(-1, 2)
    except Exception as e:
        print(f"去畸变失败: {e}")
        return points


def pixel_to_world_coordinates_safe(pixel_points, camera_matrix, rvec, tvec, plane_z=0):
    """
    安全地将像素坐标转换到世界坐标系（标定板坐标系）
    """
    if len(pixel_points) == 0:
        return np.array([])

    try:
        # 将旋转向量转换为旋转矩阵
        R, _ = cv2.Rodrigues(rvec)

        # 计算投影矩阵
        P = camera_matrix @ np.hstack([R, tvec])

        world_points = []

        for pixel_point in pixel_points:
            u, v = pixel_point

            # 构建线性方程组
            A = np.array([
                [P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]
            ])

            b = np.array([
                u * P[2, 3] - P[0, 3],
                v * P[2, 3] - P[1, 3]
            ])

            try:
                # 求解 X, Y
                XY = np.linalg.solve(A, b)
                world_point = np.array([XY[0], XY[1], plane_z])
                world_points.append(world_point)
            except np.linalg.LinAlgError:
                continue

        return np.array(world_points)

    except Exception as e:
        print(f"坐标转换失败: {e}")
        return np.array([])


def world_to_camera_coordinates(world_points, rvec, tvec):
    """将世界坐标转换到相机坐标"""
    if len(world_points) == 0:
        return np.array([])

    try:
        R, _ = cv2.Rodrigues(rvec)
        camera_points = (R @ world_points.T + tvec).T
        return camera_points
    except Exception as e:
        print(f"相机坐标转换失败: {e}")
        return np.array([])


def fit_plane_svd(points):
    """使用SVD拟合平面"""
    if len(points) < 3:
        return None

    try:
        # 中心化点云
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid

        # SVD分解
        U, s, Vt = svd(centered_points)

        # 平面法向量是V的最后一列
        normal = Vt[2, :]

        # 归一化
        normal = normal / np.linalg.norm(normal)

        # 平面方程: normal · (x - centroid) = 0
        d = -np.dot(normal, centroid)

        return normal, d, centroid
    except Exception as e:
        print(f"平面拟合失败: {e}")
        return None


def main():
    # 参数设置
    camera_params_path = "camera_full_params.npz"
    stripes_base_path = "."  # 根据实际情况调整路径
    num_poses = 7
    num_stripes = 14

    print("=== 多线结构光平面标定（使用centers.npy） ===\n")

    # 1. 加载相机参数
    print("1. 加载相机参数...")
    camera_matrix, dist_coeffs, rvecs, tvecs = load_camera_params(camera_params_path)

    # 2. 加载条纹中心点（带详细调试）
    print("\n2. 加载条纹中心点...")
    stripe_centers = load_stripe_centers_with_debug(stripes_base_path, num_poses, num_stripes)

    # 3. 统计每个位姿的点数
    print("\n3. 数据统计:")
    for pose_idx in range(num_poses):
        total_points = sum(len(centers) for centers in stripe_centers[pose_idx])
        print(f"位姿 {pose_idx + 1}: 总点数 = {total_points}")

        # 显示每个条纹的点数
        for stripe_idx in range(num_stripes):
            points_count = len(stripe_centers[pose_idx][stripe_idx])
            if points_count > 0:
                print(f"  - 条纹 {stripe_idx + 1}: {points_count} 点")

    # 4. 为每个条纹收集3D点
    print("\n4. 坐标转换和3D点收集...")
    stripe_3d_points = [[] for _ in range(num_stripes)]

    # 只使用前7个位姿
    used_poses = min(num_poses, len(rvecs))

    successful_conversions = 0

    for pose_idx in range(used_poses):
        print(f"\n处理位姿 {pose_idx + 1}/{used_poses}:")

        rvec = rvecs[pose_idx]
        tvec = tvecs[pose_idx]

        pose_success_count = 0

        for stripe_idx in range(num_stripes):
            centers = stripe_centers[pose_idx][stripe_idx]

            if len(centers) > 0:
                # 去畸变
                undistorted_centers = undistort_points(centers, camera_matrix, dist_coeffs)

                if len(undistorted_centers) > 0:
                    # 像素坐标 → 世界坐标
                    world_points = pixel_to_world_coordinates_safe(undistorted_centers, camera_matrix, rvec, tvec)

                    if len(world_points) > 0:
                        # 世界坐标 → 相机坐标
                        camera_points = world_to_camera_coordinates(world_points, rvec, tvec)

                        if len(camera_points) > 0:
                            stripe_3d_points[stripe_idx].extend(camera_points)
                            pose_success_count += 1
                            print(f"✅ 条纹 {stripe_idx + 1:2d}: {len(camera_points)} 个3D点")
                        else:
                            print(f"❌ 条纹 {stripe_idx + 1:2d}: 相机坐标转换失败")
                    else:
                        print(f"❌ 条纹 {stripe_idx + 1:2d}: 世界坐标转换失败")
                else:
                    print(f"❌ 条纹 {stripe_idx + 1:2d}: 去畸变失败")
            else:
                print(f"❌ 条纹 {stripe_idx + 1:2d}: 无数据点")

        successful_conversions += pose_success_count
        print(f"位姿 {pose_idx + 1}: 成功转换 {pose_success_count}/{num_stripes} 个条纹")

    # 5. 统计3D点云
    print("\n5. 3D点云统计:")
    total_3d_points = 0
    valid_stripes = 0

    for i in range(num_stripes):
        points = stripe_3d_points[i]
        if len(points) > 0:
            stripe_3d_points[i] = np.array(points)
            total_3d_points += len(points)
            valid_stripes += 1
            print(f"条纹 {i + 1:2d}: {len(points):4d} 个3D点")
        else:
            stripe_3d_points[i] = np.array([])
            print(f"条纹 {i + 1:2d}: 无3D点")

    print(f"总计: {valid_stripes} 个有效条纹, {total_3d_points} 个3D点")

    if total_3d_points < 3:
        print("❌ 错误: 3D点数量不足，无法拟合平面")
        return

    # 6. 为每个条纹拟合光平面
    print("\n6. 拟合光平面方程...")
    plane_equations = []

    for stripe_idx in range(num_stripes):
        points = stripe_3d_points[stripe_idx]

        if len(points) >= 3:
            plane_params = fit_plane_svd(points)

            if plane_params is not None:
                normal, d, centroid = plane_params

                plane_info = {
                    'stripe_id': stripe_idx + 1,
                    'normal': normal,
                    'd': d,
                    'centroid': centroid,
                    'points': points,
                    'num_points': len(points),
                    'equation': f"{normal[0]:.6f}x + {normal[1]:.6f}y + {normal[2]:.6f}z + {d:.6f} = 0"
                }
                plane_equations.append(plane_info)

                print(f"✅ 条纹 {stripe_idx + 1:2d}: {plane_info['equation']}")
            else:
                print(f"❌ 条纹 {stripe_idx + 1:2d}: 平面拟合失败")
                plane_equations.append(None)
        else:
            print(f"❌ 条纹 {stripe_idx + 1:2d}: 点数不足 ({len(points)})")
            plane_equations.append(None)

    # 7. 显示最终结果
    print("\n" + "=" * 80)
    print("最终光平面方程结果:")
    print("=" * 80)

    valid_planes = [p for p in plane_equations if p is not None]
    print(f"成功拟合 {len(valid_planes)}/{num_stripes} 个光平面")

    for plane in valid_planes:
        print(f"条纹 {plane['stripe_id']:2d}: {plane['equation']}")

    # 8. 可视化
    if len(valid_planes) > 0:
        print("\n7. 生成可视化...")
        visualize_results(valid_planes, stripe_3d_points)

        # 保存结果
        save_results(valid_planes, camera_matrix, dist_coeffs)
    else:
        print("❌ 没有有效的平面可可视化和保存")


def visualize_results(planes, stripe_3d_points):
    """可视化结果：点用浅色，平面用同色系深色"""
    fig = plt.figure(figsize=(18, 12))

    # 1. 3D点云和拟合平面
    ax1 = fig.add_subplot(111, projection='3d')
    # 生成基础颜色（使用tab20色板，确保颜色区分度）
    base_colors = plt.cm.tab20(np.linspace(0, 1, len(planes)))

    for i, plane in enumerate(planes):
        points = plane['points']
        base_color = base_colors[i]  # 基础颜色（RGBA格式）

        # 为点创建浅色（降低饱和度和亮度）
        point_color = base_color.copy()
        point_color[0] = min(1.0, point_color[0] * 1.2)  # 稍微提高红色分量（可选）
        point_color[1] = min(1.0, point_color[1] * 1.2)  # 稍微提高绿色分量（可选）
        point_color[2] = min(1.0, point_color[2] * 1.2)  # 稍微提高蓝色分量（可选）
        point_color[3] = 0.7  # 点的透明度（0.7较浅）

        # 为平面创建深色（降低亮度，提高饱和度）
        plane_color = base_color.copy()
        plane_color[0] = max(0.0, plane_color[0] * 0.8)  # 降低红色分量
        plane_color[1] = max(0.0, plane_color[1] * 0.8)  # 降低绿色分量
        plane_color[2] = max(0.0, plane_color[2] * 0.8)  # 降低蓝色分量
        plane_color[3] = 0.5  # 平面的透明度（0.5较深）

        # 绘制点云（浅色）
        ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                    c=[point_color], label=f'Stripe {plane["stripe_id"]}', s=10, alpha=0.7)

        # 绘制平面（同色系深色）
        normal, d, centroid = plane['normal'], plane['d'], plane['centroid']

        # 动态调整平面网格范围（根据点云分布）
        x_range = np.max(points[:, 0]) - np.min(points[:, 0]) if len(points) > 1 else 0.04
        y_range = np.max(points[:, 1]) - np.min(points[:, 1]) if len(points) > 1 else 0.04
        xx, yy = np.meshgrid(
            [centroid[0] - x_range/2, centroid[0] + x_range/2],
            [centroid[1] - y_range/2, centroid[1] + y_range/2]
        )
        zz = (-normal[0] * xx - normal[1] * yy - d) / normal[2]

        ax1.plot_surface(xx, yy, zz, alpha=0.5, color=plane_color)

    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.set_title('3D point clouds (light) and fitted planes (dark)')
    ax1.legend()

    plt.tight_layout()
    plt.show()

def save_results(planes, camera_matrix, dist_coeffs):
    """保存结果"""
    # 保存为NPZ文件
    output_data = {
        'planes': planes,
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs
    }

    np.savez('light_planes_from_centers.npz', **output_data)

    # 保存为文本文件
    with open('light_planes_from_centers.txt', 'w') as f:
        f.write("光平面标定结果（使用center.npy）\n")
        f.write("=" * 50 + "\n\n")

        for plane in planes:
            f.write(f"条纹 {plane['stripe_id']}:\n")
            f.write(f"  平面方程: {plane['equation']}\n")
            f.write(f"  法向量: [{plane['normal'][0]:.8f}, {plane['normal'][1]:.8f}, {plane['normal'][2]:.8f}]\n")
            f.write(f"  中心点: [{plane['centroid'][0]:.6f}, {plane['centroid'][1]:.6f}, {plane['centroid'][2]:.6f}]\n")
            f.write(f"  点数: {plane['num_points']}\n\n")

    print("✅ 结果已保存到:")
    print("  - light_planes_from_centers.npz")
    print("  - light_planes_from_centers.txt")


if __name__ == "__main__":
    main()