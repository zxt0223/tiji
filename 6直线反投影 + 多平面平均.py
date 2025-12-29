import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
import os
from scipy.optimize import least_squares

#核心是基于输入数据（直线方程）和对条纹整体特征的利用，通过 “直线反投影 + 多平面平均” 实现光平面标定
#图像直线 → 空间射线 → 平面方程 → 多机位姿的平面平均
class LightPlaneCalibrator:
    def __init__(self, camera_params_path):
        """初始化相机参数"""
        self.load_camera_params(camera_params_path)

    def load_camera_params(self, camera_params_path):
        """加载相机标定参数"""
        data = np.load(camera_params_path)

        self.camera_matrix = data['K']
        self.dist_coeffs = data['D'].flatten()
        self.R_list = data['R_list']  # 旋转矩阵
        self.tvecs = data['tvecs']  # 平移向量

        print(f"成功加载相机参数: {len(self.R_list)} 个位姿")

    def load_stripe_data(self, base_dirs_prefix, num_stripes=14, num_poses=7):
        """加载条纹数据"""
        self.stripe_lines = {}  # stripe_id -> list of (pose_id, k, b)

        for stripe_id in range(1, num_stripes + 1):
            self.stripe_lines[stripe_id] = []

            for pose_id in range(1, num_poses + 1):
                stripe_dir = f"{base_dirs_prefix}{pose_id}/stripe_{stripe_id:02d}"
                equation_path = os.path.join(stripe_dir, "equation.csv")

                if os.path.exists(equation_path):
                    # 读取直线方程参数
                    with open(equation_path, 'r') as f:
                        lines = f.readlines()
                        # 跳过标题行，读取k和b
                        k = float(lines[1].split(',')[1])
                        b = float(lines[2].split(',')[1])

                    self.stripe_lines[stripe_id].append((pose_id, k, b))
                    print(f"加载: 条纹{stripe_id}, 位姿{pose_id}, 方程: y = {k:.4f}x + {b:.4f}")
                else:
                    print(f"警告: 未找到 {equation_path}")

    def image_line_to_plane_equation(self, pose_id, k, b):
        """将图像中的直线转换为相机坐标系中的平面方程"""
        # 获取当前位姿的外参
        R = self.R_list[pose_id - 1]
        tvec = self.tvecs[pose_id - 1].flatten()

        # 相机光心在世界坐标系中的位置
        camera_center_world = -R.T @ tvec

        # 图像直线上的两个点（在图像坐标系中）
        x1, x2 = 0, self.camera_matrix[0, 2] * 2  # 使用图像宽度范围
        y1, y2 = k * x1 + b, k * x2 + b

        # 将图像点反投影到相机坐标系中的射线
        points_2d = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
        points_2d_undistorted = cv2.undistortPoints(
            points_2d.reshape(-1, 1, 2),
            self.camera_matrix,
            self.dist_coeffs,
            P=self.camera_matrix
        ).reshape(-1, 2)

        # 转换为齐次坐标
        points_2d_homo = np.hstack([points_2d_undistorted, np.ones((2, 1))])

        # 反投影射线方向（在相机坐标系中）
        ray_dirs = np.linalg.inv(self.camera_matrix) @ points_2d_homo.T
        ray_dirs = ray_dirs.T

        # 将射线转换到世界坐标系
        ray_dirs_world = (R.T @ ray_dirs.T).T

        # 射线起点（相机光心）
        ray_origin = camera_center_world

        # 两条射线定义了一个平面
        # 平面法向量 = (ray1 - origin) × (ray2 - origin)
        v1 = ray_dirs_world[0]
        v2 = ray_dirs_world[1]
        normal_world = np.cross(v1, v2)
        normal_world = normal_world / np.linalg.norm(normal_world)

        # 平面方程: n·(X - origin) = 0
        d_world = -np.dot(normal_world, ray_origin)

        # 将平面转换到相机坐标系
        # 在相机坐标系中，法向量 = R @ normal_world
        normal_camera = R @ normal_world
        # 平面到原点的距离保持不变
        d_camera = d_world

        return normal_camera, d_camera

    def calibrate_light_planes(self, base_dirs_prefix, num_stripes=14, num_poses=7):
        """标定光平面"""
        print("开始标定光平面...")

        # 加载条纹数据
        self.load_stripe_data(base_dirs_prefix, num_stripes, num_poses)

        self.light_planes = {}

        for stripe_id in range(1, num_stripes + 1):
            print(f"\n处理条纹 {stripe_id}...")

            all_planes = []  # 存储该条纹在所有位姿下对应的平面

            for pose_id, k, b in self.stripe_lines[stripe_id]:
                try:
                    normal, d = self.image_line_to_plane_equation(pose_id, k, b)
                    all_planes.append((normal, d))
                    print(f"  位姿 {pose_id}: 平面法向量 [{normal[0]:.4f}, {normal[1]:.4f}, {normal[2]:.4f}]")
                except Exception as e:
                    print(f"  位姿 {pose_id} 计算失败: {e}")
                    continue

            if len(all_planes) < 3:
                print(f"警告: 条纹 {stripe_id} 的有效平面不足")
                continue

            # 对所有位姿的平面进行平均，得到最终的光平面
            avg_normal = np.mean([p[0] for p in all_planes], axis=0)
            avg_d = np.mean([p[1] for p in all_planes], axis=0)

            # 归一化
            avg_normal = avg_normal / np.linalg.norm(avg_normal)

            self.light_planes[stripe_id] = {
                'normal': avg_normal,
                'd': avg_d,
                'equation': f"{avg_normal[0]:.6f}x + {avg_normal[1]:.6f}y + {avg_normal[2]:.6f}z + {avg_d:.6f} = 0",
                'num_poses': len(all_planes)
            }

            print(f"✅ 条纹 {stripe_id} 光平面方程: {self.light_planes[stripe_id]['equation']}")

    def visualize_light_planes(self, save_path="light_planes_final.png"):
        """可视化光平面"""
        if not self.light_planes:
            print("没有光平面数据可可视化")
            return

        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')

        colors = plt.cm.tab20(np.linspace(0, 1, len(self.light_planes)))

        # 创建统一的显示范围
        x_range = np.linspace(-0.5, 0.5, 5)
        y_range = np.linspace(-0.5, 0.5, 5)
        xx, yy = np.meshgrid(x_range, y_range)

        for i, (stripe_id, plane_data) in enumerate(self.light_planes.items()):
            color = colors[i]
            normal = plane_data['normal']
            d = plane_data['d']

            # 计算平面上的点
            if abs(normal[2]) > 1e-10:
                zz = (-normal[0] * xx - normal[1] * yy - d) / normal[2]
            else:
                zz = np.zeros_like(xx)

            # 绘制平面
            ax.plot_surface(xx, yy, zz, alpha=0.3, color=color,
                            label=f'Plane {stripe_id}')

            # 计算质心用于标注
            centroid = np.array([0, 0, -d / normal[2] if normal[2] != 0 else 0])

            # 绘制法向量
            ax.quiver(centroid[0], centroid[1], centroid[2],
                      normal[0] * 0.1, normal[1] * 0.1, normal[2] * 0.1,
                      color=color, linewidth=2, arrow_length_ratio=0.1)

            # 标注条纹编号
            ax.text(centroid[0], centroid[1], centroid[2],
                    f'{stripe_id}', fontsize=12, color='black', weight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7))

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'3D Light Planes Visualization\n{len(self.light_planes)} Planes')

        # 设置合适的视角
        ax.view_init(elev=20, azim=45)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"3D可视化已保存: {save_path}")

    def save_results(self):
        """保存结果"""
        if not self.light_planes:
            print("没有数据可保存")
            return

        # 保存NPZ文件
        stripe_ids = list(self.light_planes.keys())
        plane_normals = [self.light_planes[i]['normal'] for i in stripe_ids]
        plane_ds = [self.light_planes[i]['d'] for i in stripe_ids]
        plane_equations = [self.light_planes[i]['equation'] for i in stripe_ids]

        np.savez("light_planes_final.npz",
                 stripe_ids=stripe_ids,
                 plane_normals=np.array(plane_normals),
                 plane_ds=np.array(plane_ds),
                 plane_equations=np.array(plane_equations),
                 camera_matrix=self.camera_matrix,
                 dist_coeffs=self.dist_coeffs)

        # 保存文本文件
        with open("light_planes_final.txt", "w") as f:
            f.write("Final Light Plane Equations\n")
            f.write("===========================\n\n")

            for stripe_id, plane_data in self.light_planes.items():
                f.write(f"Stripe {stripe_id}:\n")
                f.write(f"  Equation: {plane_data['equation']}\n")
                f.write(
                    f"  Normal: [{plane_data['normal'][0]:.6f}, {plane_data['normal'][1]:.6f}, {plane_data['normal'][2]:.6f}]\n")
                f.write(f"  d: {plane_data['d']:.6f}\n")
                f.write(f"  Used poses: {plane_data['num_poses']}\n\n")

        print("结果已保存到: light_planes_final.npz 和 light_planes_final.txt")


# --------------------- 主程序 ---------------------
if __name__ == "__main__":
    try:
        calibrator = LightPlaneCalibrator("camera_full_params.npz")

        # 标定光平面
        base_dirs_prefix = "stripes_manual_extraction"
        calibrator.calibrate_light_planes(base_dirs_prefix, num_stripes=14, num_poses=7)

        # 打印结果
        print("\n" + "=" * 60)
        print("最终光平面标定结果")
        print("=" * 60)

        for stripe_id, plane_data in calibrator.light_planes.items():
            print(f"条纹 {stripe_id:2d}: {plane_data['equation']}")

        # 可视化
        calibrator.visualize_light_planes()

        # 保存结果
        calibrator.save_results()

        print(f"\n🎉 成功标定 {len(calibrator.light_planes)} 个光平面！")

    except Exception as e:
        print(f"错误: {e}")
        import traceback

        traceback.print_exc()