import numpy as np
import cv2


def load_camera_params(npz_file_path):
    """
    从.npz文件加载相机参数

    参数:
        npz_file_path: .npz文件路径

    返回:
        camera_params: 包含相机参数的字典
    """
    try:
        # 加载.npz文件
        data = np.load(npz_file_path)

        # 打印文件中包含的所有键名，方便查看
        print("文件中包含的参数:")
        for key in data.files:
            print(f"  {key}: {data[key].shape}")

        # 构建参数字典
        camera_params = {}

        # 常见的相机参数键名
        if 'mtx' in data:
            camera_params['camera_matrix'] = data['mtx']
        elif 'camera_matrix' in data:
            camera_params['camera_matrix'] = data['camera_matrix']
        elif 'K' in data:
            camera_params['camera_matrix'] = data['K']

        if 'dist' in data:
            camera_params['dist_coeffs'] = data['dist']
        elif 'dist_coeffs' in data:
            camera_params['dist_coeffs'] = data['dist_coeffs']
        elif 'distortion_coefficients' in data:
            camera_params['dist_coeffs'] = data['distortion_coefficients']

        # 其他可能的参数
        for key in ['rvecs', 'tvecs', 'newcameramtx', 'roi']:
            if key in data:
                camera_params[key] = data[key]

        return camera_params, data

    except Exception as e:
        print(f"加载相机参数失败: {e}")
        return None, None


def pixel_to_3d_with_npz(pixel_point, npz_file_path, plane_equation):
    """
    使用.npz文件中的相机参数将像素坐标转换为三维坐标

    参数:
        pixel_point: 像素坐标 (u, v)
        npz_file_path: 相机参数文件路径
        plane_equation: 光平面方程系数 [A, B, C, D]

    返回:
        point_3d: 三维坐标 (x, y, z)
    """
    # 1. 加载相机参数
    camera_params, data = load_camera_params(npz_file_path)
    if camera_params is None:
        raise ValueError("无法加载相机参数")

    # 2. 获取相机矩阵和畸变系数
    camera_matrix = camera_params.get('camera_matrix')
    dist_coeffs = camera_params.get('dist_coeffs')

    if camera_matrix is None:
        raise ValueError("文件中未找到相机内参矩阵")

    print(f"相机内参矩阵:\n{camera_matrix}")
    if dist_coeffs is not None:
        print(f"畸变系数: {dist_coeffs.flatten()}")

    # 3. 像素坐标转换
    u, v = pixel_point

    # 如果有畸变系数，先进行去畸变
    if dist_coeffs is not None:
        pixel_points = np.array([[u, v]], dtype=np.float32)
        undistorted_points = cv2.undistortPoints(pixel_points, camera_matrix, dist_coeffs, P=camera_matrix)
        u_undist, v_undist = undistorted_points[0][0]
        print(f"原始像素坐标: ({u}, {v})")
        print(f"去畸变后坐标: ({u_undist:.2f}, {v_undist:.2f})")
        u, v = u_undist, v_undist

    # 4. 转换为归一化相机坐标
    pixel_homogeneous = np.array([u, v, 1.0])
    point_normalized = np.linalg.inv(camera_matrix) @ pixel_homogeneous

    # 5. 构建相机射线并求解与光平面的交点
    ray_direction = point_normalized / np.linalg.norm(point_normalized)

    A, B, C, D = plane_equation
    denominator = A * ray_direction[0] + B * ray_direction[1] + C * ray_direction[2]

    if abs(denominator) < 1e-10:
        raise ValueError("射线与平面平行，无交点")

    t = -D / denominator
    point_3d = t * ray_direction

    return point_3d


# ------------------- 使用示例 -------------------
if __name__ == "__main__":
    # 你的文件路径
    npz_file_path = "camera_full_params.npz"  # 替换为你的实际路径

    # 像素坐标
    pixel_point = (700, 700)

    # 光平面方程 (替换为你的实际参数)
    plane_equation = [0.05, -0.8, -1.0, 250.0]  # [A, B, C, D]

    print("=" * 60)
    print("从NPZ文件读取相机参数并计算三维坐标")
    print("=" * 60)

    try:
        # 方法1: 先查看文件内容
        print("1. 查看相机参数文件内容:")
        camera_params, data = load_camera_params(npz_file_path)

        if camera_params:
            print("\n2. 计算三维坐标:")
            point_3d = pixel_to_3d_with_npz(pixel_point, npz_file_path, plane_equation)

            print(f"\n计算结果:")
            print(f"像素坐标: {pixel_point}")
            print(f"三维坐标: X={point_3d[0]:.2f}mm, Y={point_3d[1]:.2f}mm, Z={point_3d[2]:.2f}mm")

            # 验证平面方程
            A, B, C, D = plane_equation
            error = A * point_3d[0] + B * point_3d[1] + C * point_3d[2] + D
            print(f"平面方程验证误差: {error:.6f}")

        # 方法2: 直接读取所有数据
        print("\n" + "=" * 40)
        print("直接读取NPZ文件的所有数据:")
        data = np.load(npz_file_path)
        for key in data.files:
            print(f"{key}:")
            print(data[key])
            print()

    except Exception as e:
        print(f"错误: {e}")


# ------------------- 批量处理版本 -------------------
def batch_pixels_to_3d(pixel_points, npz_file_path, plane_equation):
    """
    批量将像素坐标转换为三维坐标
    """
    # 加载相机参数
    camera_params, _ = load_camera_params(npz_file_path)
    if camera_params is None:
        raise ValueError("无法加载相机参数")

    camera_matrix = camera_params['camera_matrix']
    dist_coeffs = camera_params.get('dist_coeffs')

    results = []

    for pixel in pixel_points:
        try:
            u, v = pixel

            # 去畸变
            if dist_coeffs is not None:
                pixel_array = np.array([[u, v]], dtype=np.float32)
                undistorted_points = cv2.undistortPoints(pixel_array, camera_matrix, dist_coeffs, P=camera_matrix)
                u, v = undistorted_points[0][0]

            # 计算三维坐标
            pixel_homogeneous = np.array([u, v, 1.0])
            point_normalized = np.linalg.inv(camera_matrix) @ pixel_homogeneous
            ray_direction = point_normalized / np.linalg.norm(point_normalized)

            A, B, C, D = plane_equation
            denominator = A * ray_direction[0] + B * ray_direction[1] + C * ray_direction[2]

            if abs(denominator) < 1e-10:
                results.append((pixel, None, "射线与平面平行"))
                continue

            t = -D / denominator
            point_3d = t * ray_direction

            results.append((pixel, point_3d, "成功"))

        except Exception as e:
            results.append((pixel, None, f"错误: {e}"))

    return results


# 批量处理示例
if __name__ == "__main__":
    # 批量测试
    test_pixels = [
        (700, 700),
        (710, 705),
    ]

    print("\n" + "=" * 60)
    print("批量处理测试")
    print("=" * 60)

    batch_results = batch_pixels_to_3d(test_pixels, npz_file_path, plane_equation)

    for original_pixel, point_3d, status in batch_results:
        if point_3d is not None:
            print(f"像素{original_pixel} -> 三维({point_3d[0]:.2f}, {point_3d[1]:.2f}, {point_3d[2]:.2f}) - {status}")
        else:
            print(f"像素{original_pixel} -> 转换失败 - {status}")