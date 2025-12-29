import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
import os
from scipy.optimize import least_squares
from sklearn.decomposition import PCA
#对已经提取的中心点进行3D空间的光平面标定

class LightPlaneCalibrator:
    def __init__(self, camera_params_path):
        """初始化相机参数"""
        self.load_camera_params(camera_params_path)

    def load_camera_params(self, camera_params_path):
        """加载相机标定参数"""
        data = np.load(camera_params_path)
        print(f"文件中的键: {list(data.keys())}")

        # 使用正确的键名
        self.camera_matrix = data['K']  # 相机内参矩阵
        self.dist_coeffs = data['D'].flatten()  # 畸变系数，展平为1D数组
        self.R_list = data['R_list']  # 旋转矩阵列表 (20, 3, 3)
        self.tvecs = data['tvecs']  # 平移向量列表 (20, 3, 1)

        print(f"相机内参矩阵:\n{self.camera_matrix}")
        print(f"畸变系数: {self.dist_coeffs}")
        print(f"成功加载相机参数: {len(self.R_list)} 个位姿")

    def load_stripe_centers(self, base_dirs_prefix, num_stripes=14, num_poses=7):
        """加载所有条纹在所有位姿下的中心点数据"""
        self.stripe_centers = {}  # stripe_id -> list of (pose_id, centers_2d)

        for stripe_id in range(1, num_stripes + 1):
            self.stripe_centers[stripe_id] = []

            for pose_id in range(1, num_poses + 1):
                # 构建目录路径：stripes_manual_extraction1, stripes_manual_extraction2, ...
                stripe_dir = f"{base_dirs_prefix}{pose_id}/stripe_{stripe_id:02d}"
                centers_path = os.path.join(stripe_dir, "centers.npy")

                if os.path.exists(centers_path):
                    centers_2d = np.load(centers_path)
                    self.stripe_centers[stripe_id].append((pose_id, centers_2d))
                    print(f"加载: 条纹{stripe_id}, 位姿{pose_id}, 点数: {len(centers_2d)}")
                else:
                    print(f"警告: 未找到 {centers_path}")

    def triangulate_points(self, points_2d, pose_idx):
        """使用三角化方法计算3D点坐标"""
        try:
            # 去畸变
            points_2d_undistorted = cv2.undistortPoints(
                points_2d.reshape(-1, 1, 2),
                self.camera_matrix,
                self.dist_coeffs,
                P=self.camera_matrix
            ).reshape(-1, 2)

            # 获取当前位姿的投影矩阵
            if pose_idx <= len(self.R_list):
                R = self.R_list[pose_idx - 1]  # 旋转矩阵
                tvec = self.tvecs[pose_idx - 1].flatten()  # 平移向量
            else:
                print(f"警告: 位姿索引 {pose_idx} 超出范围，使用第一个位姿")
                R = self.R_list[0]
                tvec = self.tvecs[0].flatten()

            # 构造投影矩阵 P = K [R|t]
            RT = np.hstack([R, tvec.reshape(-1, 1)])
            P = self.camera_matrix @ RT

            # 对于每个2D点，我们需要找到它在空间中的3D位置
            # 由于我们只有一个视图，我们需要额外的约束
            # 这里我们假设点在世界坐标系中的Z坐标是未知的，但满足某种约束

            points_3d = []
            for point_2d in points_2d_undistorted:
                # 构造线性系统: s * [u, v, 1]^T = P * [X, Y, Z, 1]^T
                u, v = point_2d

                # 构造系数矩阵
                A = np.array([
                    [P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1], P[0, 2] - u * P[2, 2]],
                    [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1], P[1, 2] - v * P[2, 2]]
                ])

                b = np.array([
                    [u * P[2, 3] - P[0, 3]],
                    [v * P[2, 3] - P[1, 3]]
                ])

                # 求解最小二乘解
                try:
                    point_3d = np.linalg.lstsq(A, b, rcond=None)[0].flatten()

                    # 验证结果
                    if np.all(np.isfinite(point_3d)) and np.linalg.norm(point_3d) < 10:  # 合理范围检查
                        points_3d.append(point_3d)
                    else:
                        continue

                except np.linalg.LinAlgError:
                    continue

            points_3d = np.array(points_3d)

            if len(points_3d) == 0:
                raise ValueError("没有有效的3D点被计算")

            print(f"  三角化得到 {len(points_3d)} 个3D点，坐标范围: "
                  f"X[{np.min(points_3d[:, 0]):.3f}, {np.max(points_3d[:, 0]):.3f}], "
                  f"Y[{np.min(points_3d[:, 1]):.3f}, {np.max(points_3d[:, 1]):.3f}], "
                  f"Z[{np.min(points_3d[:, 2]):.3f}, {np.max(points_3d[:, 2]):.3f}]")

            return points_3d

        except Exception as e:
            print(f"三角化失败 (位姿 {pose_idx}): {e}")
            raise

    def back_project_using_plane_constraint(self, points_2d, pose_idx, plane_normal, plane_d):
        """使用已知平面约束进行反投影"""
        try:
            # 去畸变
            points_2d_undistorted = cv2.undistortPoints(
                points_2d.reshape(-1, 1, 2),
                self.camera_matrix,
                self.dist_coeffs,
                P=self.camera_matrix
            ).reshape(-1, 2)

            # 获取当前位姿的变换矩阵
            if pose_idx <= len(self.R_list):
                R = self.R_list[pose_idx - 1]
                tvec = self.tvecs[pose_idx - 1].flatten()
            else:
                R = self.R_list[0]
                tvec = self.tvecs[0].flatten()

            # 构造投影矩阵
            RT = np.hstack([R, tvec.reshape(-1, 1)])
            P = self.camera_matrix @ RT

            points_3d = []
            for point_2d in points_2d_undistorted:
                u, v = point_2d

                # 射线方程: s * [u, v, 1]^T = P * [X, Y, Z, 1]^T
                # 平面方程: n·[X, Y, Z] + d = 0

                # 构造线性系统
                A = np.vstack([
                    [P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1], P[0, 2] - u * P[2, 2]],
                    [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1], P[1, 2] - v * P[2, 2]],
                    plane_normal
                ])

                b = np.array([
                    [u * P[2, 3] - P[0, 3]],
                    [v * P[2, 3] - P[1, 3]],
                    [-plane_d]
                ])

                try:
                    point_3d = np.linalg.solve(A, b).flatten()
                    if np.all(np.isfinite(point_3d)):
                        points_3d.append(point_3d)
                except np.linalg.LinAlgError:
                    continue

            return np.array(points_3d)

        except Exception as e:
            print(f"平面约束反投影失败: {e}")
            raise

    def fit_plane_svd(self, points_3d):
        """使用SVD拟合平面方程"""
        # 中心化点云
        centroid = np.mean(points_3d, axis=0)
        points_centered = points_3d - centroid

        # SVD分解
        U, S, Vt = np.linalg.svd(points_centered)

        # 最小特征值对应的特征向量即为法向量
        normal = Vt[2, :]
        normal = normal / np.linalg.norm(normal)  # 归一化

        # 平面方程: n·(x - centroid) = 0 => n·x - n·centroid = 0
        d = -np.dot(normal, centroid)

        return normal, d, centroid

    def calibrate_light_planes_iterative(self, base_dirs_prefix, num_stripes=14, num_poses=7, max_iterations=5):
        """迭代标定光平面"""
        print("开始迭代标定光平面...")

        # 加载条纹数据
        self.load_stripe_centers(base_dirs_prefix, num_stripes, num_poses)

        self.light_planes = {}
        self.plane_points_3d = {}

        # 第一阶段：使用三角化获取初始3D点
        print("\n第一阶段：初始三角化...")
        initial_3d_points = {}

        for stripe_id in range(1, num_stripes + 1):
            print(f"\n处理条纹 {stripe_id}...")

            all_points_3d = []
            for pose_id, centers_2d in self.stripe_centers[stripe_id]:
                try:
                    points_3d = self.triangulate_points(centers_2d, pose_id)
                    all_points_3d.extend(points_3d)
                except Exception as e:
                    print(f"  位姿 {pose_id} 三角化失败: {e}")
                    continue

            if len(all_points_3d) < 10:
                print(f"警告: 条纹 {stripe_id} 的3D点不足")
                continue

            initial_3d_points[stripe_id] = np.array(all_points_3d)
            print(f"  条纹 {stripe_id}: 收集到 {len(all_points_3d)} 个初始3D点")

        # 第二阶段：迭代优化
        print("\n第二阶段：迭代优化...")
        for stripe_id, initial_points in initial_3d_points.items():
            print(f"\n迭代优化条纹 {stripe_id}...")

            current_points = initial_points.copy()

            for iteration in range(max_iterations):
                print(f"  迭代 {iteration + 1}/{max_iterations}")

                # 拟合平面
                normal, d, centroid = self.fit_plane_svd(current_points)
                fit_quality = self.evaluate_plane_fit(current_points, normal, d)

                print(f"    当前平面: {normal[0]:.4f}x + {normal[1]:.4f}y + {normal[2]:.4f}z + {d:.4f} = 0")
                print(f"    拟合质量: {fit_quality:.6f} m")

                # 使用平面约束重新计算3D点
                refined_points = []
                for pose_id, centers_2d in self.stripe_centers[stripe_id]:
                    try:
                        new_points = self.back_project_using_plane_constraint(
                            centers_2d, pose_id, normal, d)
                        refined_points.extend(new_points)
                    except Exception as e:
                        continue

                if len(refined_points) < 10:
                    print(f"    警告: 迭代 {iteration + 1} 得到的点不足")
                    break

                refined_points = np.array(refined_points)
                new_fit_quality = self.evaluate_plane_fit(refined_points, normal, d)

                print(f"    精化后点数: {len(refined_points)}, 新拟合质量: {new_fit_quality:.6f} m")

                # 检查收敛
                if abs(fit_quality - new_fit_quality) < 1e-6:
                    print(f"    在第 {iteration + 1} 次迭代收敛")
                    break

                current_points = refined_points

            # 保存最终结果
            self.light_planes[stripe_id] = {
                'normal': normal,
                'd': d,
                'centroid': centroid,
                'equation': f"{normal[0]:.6f}x + {normal[1]:.6f}y + {normal[2]:.6f}z + {d:.6f} = 0",
                'num_points': len(current_points),
                'fit_quality': fit_quality
            }

            self.plane_points_3d[stripe_id] = current_points

            print(f"✅ 条纹 {stripe_id} 最终平面: {self.light_planes[stripe_id]['equation']}")

    def evaluate_plane_fit(self, points_3d, normal, d):
        """评估平面拟合质量"""
        distances = np.abs(points_3d @ normal + d)
        return np.mean(distances)

    def visualize_light_planes(self, save_path="light_planes_3d_corrected.png"):
        """可视化光平面"""
        if not self.light_planes:
            print("没有光平面数据可可视化")
            return

        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111, projection='3d')

        colors = plt.cm.tab20(np.linspace(0, 1, len(self.light_planes)))

        for i, (stripe_id, plane_data) in enumerate(self.light_planes.items()):
            color = colors[i]
            normal = plane_data['normal']
            centroid = plane_data['centroid']

            # 创建平面网格
            xx, yy = np.meshgrid(
                np.linspace(-0.5, 0.5, 5),
                np.linspace(-0.5, 0.5, 5)
            )

            if abs(normal[2]) > 1e-10:
                zz = (-normal[0] * xx - normal[1] * yy - plane_data['d']) / normal[2]
            else:
                zz = np.zeros_like(xx)

            # 平移平面到质心附近
            xx += centroid[0]
            yy += centroid[1]
            zz += centroid[2]

            ax.plot_surface(xx, yy, zz, alpha=0.3, color=color)
            ax.text(centroid[0], centroid[1], centroid[2],
                    f'{stripe_id}', fontsize=12, color='black', weight='bold')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Corrected Light Planes Visualization')
        plt.show()


# --------------------- 主程序 ---------------------
if __name__ == "__main__":
    try:
        calibrator = LightPlaneCalibrator("camera_full_params.npz")

        # 使用迭代方法标定光平面
        base_dirs_prefix = "stripes_manual_extraction"
        calibrator.calibrate_light_planes_iterative(base_dirs_prefix, num_stripes=14, num_poses=7)

        # 打印结果
        print("\n" + "=" * 60)
        print("修正后的光平面标定结果")
        print("=" * 60)

        for stripe_id, plane_data in calibrator.light_planes.items():
            print(f"条纹 {stripe_id:2d}: {plane_data['equation']}")
            print(f"        拟合质量: {plane_data['fit_quality']:.6f} m")

        # 可视化
        calibrator.visualize_light_planes()

    except Exception as e:
        print(f"错误: {e}")
        import traceback

        traceback.print_exc()