import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
import os
from scipy.linalg import svd  # 新增SVD拟合依赖

#用单应性矩阵将像素点转换成相机坐标下的3d点+聚合多级位姿的3d点云 + 过滤异常点后应SVD拟合平面
class LightPlaneCalibrator:
    def __init__(self, camera_params_path):
        """初始化相机参数"""
        self.load_camera_params(camera_params_path)
        self.stripe_3d_points = None  # 存储所有条纹的3D点云

    def load_camera_params(self, camera_params_path):
        """加载相机标定参数（兼容6.py的参数格式）"""
        data = np.load(camera_params_path)
        self.camera_matrix = data['K']
        self.dist_coeffs = data['D'].flatten()
        self.R_list = data['R_list']  # 旋转矩阵
        # 关键修复：假设外参平移向量存储单位为毫米，转换为米
        self.tvecs = data['tvecs']   # 平移向量#现在是mm


        # 新增：将旋转矩阵转换为旋转向量（复用6.py的逻辑）
        self.rvecs = []
        for R in self.R_list:
            rvec, _ = cv2.Rodrigues(R)
            self.rvecs.append(rvec)
        self.rvecs = np.array(self.rvecs)
        print("相机内参：\n", self.camera_matrix)
        print(f"成功加载相机参数: {len(self.R_list)} 个位姿")

    def load_stripe_centers(self, base_dirs_prefix, num_stripes=14, num_poses=6):
        """加载条纹中心点（替代原load_stripe_data，复用6.py的加载逻辑）"""
        self.stripe_centers = []  # 结构：[pose_idx][stripe_idx] = 点集

        for pose_idx in range(num_poses):
            pose_centers = []
            folder_path = f"{base_dirs_prefix}{pose_idx + 1}"  # 位姿文件夹路径

            if not os.path.exists(folder_path):
                print(f"警告: 位姿{pose_idx + 1}文件夹不存在: {folder_path}")
                for _ in range(num_stripes):
                    pose_centers.append(np.array([]))
                self.stripe_centers.append(pose_centers)
                continue

            for stripe_idx in range(1, num_stripes + 1):
                stripe_folder = os.path.join(folder_path, f"stripe_{stripe_idx:02d}")
                center_file = os.path.join(stripe_folder, "centers.npy")

                if os.path.exists(center_file):
                    try:
                        centers = np.load(center_file)
                        pose_centers.append(centers)
                        print(f"加载: 位姿{pose_idx + 1}, 条纹{stripe_idx}, {len(centers)}个点")
                    except Exception as e:
                        print(f"加载失败: 位姿{pose_idx + 1}, 条纹{stripe_idx}: {e}")
                        pose_centers.append(np.array([]))
                else:
                    print(f"未找到文件: {center_file}")
                    pose_centers.append(np.array([]))

            self.stripe_centers.append(pose_centers)

    def undistort_points(self, points):
        """点去畸变（复用6.py逻辑）"""
        if len(points) == 0:
            return points
            # 确保输入格式正确（Nx1x2）
        points = points.reshape(-1, 1, 2).astype(np.float32)
        # 去畸变时需指定新相机矩阵（通常与原矩阵相同）
        undistorted = cv2.undistortPoints(
            points, self.camera_matrix, self.dist_coeffs,
            P=self.camera_matrix  # 输出点的新相机矩阵
        )
        return undistorted.reshape(-1, 2)

    def pixel_to_camera_coords(self, pixel_points, pose_idx):
        """像素坐标→相机坐标（基于单应性矩阵的坐标转换，复用6.py逻辑）"""
        if len(pixel_points) == 0:
            return np.array([])

        rvec = self.rvecs[pose_idx]
        tvec = self.tvecs[pose_idx].flatten()
        R, _ = cv2.Rodrigues(rvec)  # 旋转矩阵（3x3）
        fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
        cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]

        undistorted = self.undistort_points(pixel_points)
        camera_points = []

        for (u, v) in undistorted:
            # 提取旋转矩阵和平移向量元素
            r11, r12, r13 = R[0]  # 旋转矩阵第1行
            r21, r22, r23 = R[1]  # 旋转矩阵第2行
            r31, r32, r33 = R[2]  # 旋转矩阵第3行
            tx, ty, tz = tvec  # 平移向量

            # 正确构建方程组：基于 u = (fx*X_cam + cx*Z_cam) / Z_cam
            # 其中 X_cam = r11*X + r12*Y + tx，Z_cam = r31*X + r32*Y + tz
            A = np.array([
                [fx * r11 - (u - cx) * r31,  # 第1个方程系数（X项）
                 fx * r12 - (u - cx) * r32],  # 第1个方程系数（Y项）
                [fy * r21 - (v - cy) * r31,  # 第2个方程系数（X项）
                 fy * r22 - (v - cy) * r32]  # 第2个方程系数（Y项）
            ])
            b = np.array([
                (u - cx) * tz - fx * tx,  # 第1个方程常数项
                (v - cy) * tz - fy * ty  # 第2个方程常数项
            ])

            # 最小二乘求解（避免矩阵奇异）
            xy, residuals, _, _ = np.linalg.lstsq(A, b, rcond=None)
            if residuals.size > 0 and residuals[0] > 1e-6:
                continue  # 跳过残差过大的点

            X, Y = xy
            world_point = np.array([X, Y, 0.0])  # 世界坐标（Z=0）
            camera_point = R @ world_point + tvec  # 转换到相机坐标
            camera_points.append(camera_point)

        return np.array(camera_points)

    def fit_plane_svd(self, points):
        """SVD拟合平面（复用6.py逻辑）"""
        """带异常点过滤的平面拟合"""
        if len(points) < 3:
            return None

        # 初始拟合平面
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        _, _, Vt = svd(centered)
        normal = Vt[2, :] / np.linalg.norm(Vt[2, :])

        # 计算所有点到平面的距离
        distances = np.abs(np.dot(centered, normal))
        # 3σ准则过滤异常点（保留99.7%的正常点）
        threshold = 3 * np.std(distances)
        mask = distances < threshold
        filtered_points = points[mask]

        # 用过滤后的点重新拟合平面
        if len(filtered_points) < 3:
            return None  # 过滤后点数不足
        centroid_filtered = np.mean(filtered_points, axis=0)
        centered_filtered = filtered_points - centroid_filtered
        _, _, Vt_filtered = svd(centered_filtered)
        normal_filtered = Vt_filtered[2, :] / np.linalg.norm(Vt_filtered[2, :])
        d_filtered = -np.dot(normal_filtered, centroid_filtered)

        return normal_filtered, d_filtered, centroid_filtered

    def calibrate_light_planes(self, base_dirs_prefix, num_stripes=14, num_poses=7):
        """标定光平面（核心逻辑修改为：点云聚合 + SVD拟合）"""
        print("开始标定光平面（单应性矩阵 + 点云拟合）...")

        # 1. 加载条纹中心点
        self.load_stripe_centers(base_dirs_prefix, num_stripes, num_poses)

        # 2. 聚合所有位姿的3D点
        self.stripe_3d_points = [[] for _ in range(num_stripes)]
        for pose_idx in range(num_poses):
            print(f"\n处理位姿 {pose_idx + 1}/{num_poses}")
            for stripe_idx in range(num_stripes):
                # 获取当前条纹的像素点
                pixel_points = self.stripe_centers[pose_idx][stripe_idx]
                if len(pixel_points) == 0:
                    continue
                # 转换为相机坐标下的3D点
                camera_points = self.pixel_to_camera_coords(pixel_points, pose_idx)
                if len(camera_points) > 0:
                    self.stripe_3d_points[stripe_idx].extend(camera_points)
                    print(f"  条纹{stripe_idx + 1}: 新增{len(camera_points)}个3D点")

        # 3. 拟合平面+ 4. 新增：距离分布验证
        self.light_planes = {}
        self.distance_stats_all = {}  # 存储所有条纹的距离统计结果
        for stripe_idx in range(num_stripes):
            points = np.array(self.stripe_3d_points[stripe_idx])
            if len(points) < 3:
                print(f"条纹{stripe_idx + 1}: 有效点不足（{len(points)}个），跳过")
                continue

            # SVD拟合平面
            plane_params = self.fit_plane_svd(points)
            if plane_params is None:
                print(f"条纹{stripe_idx + 1}: 平面拟合失败")
                continue

            normal, d, centroid = plane_params
            self.light_planes[stripe_idx + 1] = {
                'normal': normal,
                'd': d,
                'centroid': centroid,
                'num_points': len(points),
                'equation': f"{normal[0]:.6f}x + {normal[1]:.6f}y + {normal[2]:.6f}z + {d:.6f} = 0"
            }
            # 新增：计算点到平面的距离分布并统计
            distance_stats = self.calculate_point_to_plane_distances(points, normal, d)
            self.distance_stats_all[stripe_idx + 1] = distance_stats
            print(f"✅ 条纹{stripe_idx + 1}: {self.light_planes[stripe_idx + 1]['equation']}")
            print( f"   距离统计：均值={distance_stats['mean']:.6f}mm, 标准差={distance_stats['std']:.6f}mm, 最大={distance_stats['max']:.6f}mm")
            # 新增：打印所有条纹的整体统计（便于对比）
        print("\n" + "=" * 80)
        print("所有条纹的距离分布整体统计（验证标定精度）")
        print("=" * 80)
        all_means = [self.distance_stats_all[s]['mean'] for s in self.distance_stats_all]
        all_stds = [self.distance_stats_all[s]['std'] for s in self.distance_stats_all]
        all_maxs = [self.distance_stats_all[s]['max'] for s in self.distance_stats_all]
        print(f"整体均值：{np.mean(all_means):.6f}mm（越接近0越好）")
        print(f"整体标准差：{np.mean(all_stds):.6f}mm（越小越准）")
        print(f"最大距离峰值：{np.max(all_maxs):.6f}mm（无异常点时应<0.001m，即1mm）")
    def visualize_light_planes(self, save_path="light_planes_point_cloud.png"):
        """可视化点云和平面（复用6.py的点云+平面显示逻辑）"""
        if not self.light_planes or self.stripe_3d_points is None:
            print("无数据可可视化")
            return

        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')
        colors = plt.cm.tab20(np.linspace(0, 1, len(self.light_planes)))

        for i, (stripe_id, plane) in enumerate(self.light_planes.items()):
            color = colors[i]
            points = np.array(self.stripe_3d_points[stripe_id - 1])  # 获取当前条纹的点云

            # 绘制点云（浅色）
            ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                       color=color, alpha=0.5, s=10, label=f'Stripe {stripe_id}')

            # 绘制平面（同色系深色）
            normal, d, centroid = plane['normal'], plane['d'], plane['centroid']
            # 根据点云范围动态生成平面网格
            x_min, x_max = points[:, 0].min(), points[:, 0].max()
            y_min, y_max = points[:, 1].min(), points[:, 1].max()
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 5), np.linspace(y_min, y_max, 5))
            zz = (-normal[0] * xx - normal[1] * yy - d) / normal[2]  # 由平面方程计算z
            ax.plot_surface(xx, yy, zz, color=color, alpha=0.3)

            # 绘制法向量
            ax.quiver(centroid[0], centroid[1], centroid[2],
                      normal[0] * 0.1, normal[1] * 0.1, normal[2] * 0.1,
                      color=color, linewidth=2)

        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title('3D Point Clouds and Fitted Light Planes')
        ax.legend()
        plt.savefig(save_path, dpi=300)
        plt.show()
        print(f"可视化已保存: {save_path}")

    def save_results(self):
        """保存结果（包含点云数据）"""
        if not self.light_planes:
            print("无数据可保存")
            return

        # 提取数据
        stripe_ids = list(self.light_planes.keys())
        normals = [self.light_planes[i]['normal'] for i in stripe_ids]
        ds = [self.light_planes[i]['d'] for i in stripe_ids]
        centroids = [self.light_planes[i]['centroid'] for i in stripe_ids]
        point_clouds = [self.stripe_3d_points[i - 1] for i in stripe_ids]  # 对应条纹的点云

        np.savez("light_planes_point_cloud.npz",
                 stripe_ids=stripe_ids,
                 normals=np.array(normals),
                 ds=np.array(ds),
                 centroids=np.array(centroids),
                 point_clouds=point_clouds,  # 保存点云
                 camera_matrix=self.camera_matrix,
                 dist_coeffs=self.dist_coeffs)

        # 文本文件
        with open("light_planes_point_cloud.txt", "w") as f:
            for stripe_id in stripe_ids:
                plane = self.light_planes[stripe_id]
                f.write(f"条纹 {stripe_id}:\n")
                f.write(f"  方程: {plane['equation']}\n")
                f.write(f"  法向量: {plane['normal']}\n")
                f.write(f"  点数量: {plane['num_points']}\n\n")

        print("结果已保存到: light_planes_point_cloud.npz 和 .txt")

    def calculate_point_to_plane_distances(self, points, normal, d):
        """计算3D点云到拟合平面的距离分布"""
        if len(points) == 0:
            return None

        # 平面方程：a*x + b*y + c*z + d = 0（normal=[a,b,c]）
        a, b, c = normal
        numerator = np.abs(a * points[:, 0] + b * points[:, 1] + c * points[:, 2] + d)
        denominator = np.sqrt(a ** 2 + b ** 2 + c ** 2)  # 法向量模长（确保距离单位统一）
        distances = numerator / denominator  # 每个点到平面的距离

        # 统计特征
        distance_stats = {
            'mean': np.mean(distances),  # 均值（越接近0越好）
            'std': np.std(distances),  # 标准差（越小越集中）
            'max': np.max(distances),  # 最大距离（无异常点时应较小）
            'min': np.min(distances),  # 最小距离
            'median': np.median(distances),  # 中位数（抗异常点干扰）
            'distances': distances  # 所有点的距离（用于后续绘图）
        }
        return distance_stats

    def verify_coordinate_transform(self, pose_idx, test_pixel=None):
        """验证像素坐标到相机坐标的转换逻辑"""
        if pose_idx < 0 or pose_idx >= len(self.R_list):
            print(f"无效位姿索引: {pose_idx}（有效范围0~{len(self.R_list) - 1}）")
            return

        # 1. 验证外参有效性
        R = self.R_list[pose_idx]
        tvec = self.tvecs[pose_idx].flatten()
        # 检查旋转矩阵正交性（R·R^T 应接近单位矩阵）
        RRT = R @ R.T
        ortho_error = np.linalg.norm(RRT - np.eye(3))
        print(f"\n位姿{pose_idx + 1}外参验证:")
        print(f"  旋转矩阵正交性误差: {ortho_error:.6f}（应接近0）")
        print(f"  平移向量: {tvec}（单位: m，需符合实际物理距离）")

        # 2. 手动指定测试像素点（默认取图像中心附近）
        if test_pixel is None:
            # 假设图像分辨率为640x480（可根据实际修改）
            test_pixel = np.array([[320, 240]], dtype=np.float32)  # 图像中心
        print(f"  测试像素点: {test_pixel[0]}")

        # 3. 执行坐标转换
        camera_points = self.pixel_to_camera_coords(test_pixel, pose_idx)
        if len(camera_points) == 0:
            print("  坐标转换失败！")
            return

        # 4. 反向验证：相机坐标→像素坐标（检查是否与输入一致）
        cam_point = camera_points[0]
        # 相机坐标→世界坐标（世界坐标系下Z=0）
        #R_inv = np.linalg.inv(R)
        #world_point = (R_inv @ (cam_point - tvec)).T
        #print(f"  转换后的世界坐标 (X,Y,0): {world_point[:2]}")
        #
        # 相机坐标→像素坐标：需用内参K投影
        cam_point_homo = np.hstack([cam_point, 1.0])  # 齐次化（x,y,z,1）
        proj_homo = self.camera_matrix @ cam_point_homo[:3]  # 内参投影（忽略齐次项1）
        proj_pixel = proj_homo[:2] / proj_homo[2]  # 透视除法
        print(f"  反向投影像素点: {proj_pixel}")
        print(f"  投影误差 (像素): {np.linalg.norm(proj_pixel - test_pixel[0])}")

# 主程序
if __name__ == "__main__":
    try:
        calibrator = LightPlaneCalibrator("camera_full_params.npz")
        # 新增：验证坐标转换（测试位姿0，可修改为其他位姿）
        calibrator.verify_coordinate_transform(pose_idx=0)
        calibrator.calibrate_light_planes(
            base_dirs_prefix="stripes_manual_extraction",  # 中心点文件所在路径前缀
            num_stripes=14,
            num_poses=7
        )
        calibrator.visualize_light_planes()
        calibrator.save_results()
        print(f"成功标定 {len(calibrator.light_planes)} 个光平面！")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()