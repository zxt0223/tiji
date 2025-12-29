import open3d as o3d
import numpy as np

# --- 1. 配置文件路径 ---

# 你的三维点文件
FILE_PATH_1 = 'sanwei-point-camera.txt'
FILE_PATH_2 = 'di-3d-points.txt'

# 输出的网格文件路径 (可选)
OUTPUT_MESH_FILE = 'reconstructed_mesh.ply'

# --- 2. 加载并合并点云 ---

print("正在加载点云文件...")

# 定义一个函数来加载点云
def load_point_cloud(file_path):
    # 从txt文件加载点，假设格式为 x y z
    points = np.loadtxt(file_path, delimiter=' ', dtype=np.float32)
    # 创建Open3D点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd

# 加载两个点云
pcd1 = load_point_cloud(FILE_PATH_1)
pcd2 = load_point_cloud(FILE_PATH_2)

# 合并点云
combined_pcd = pcd1 + pcd2

print(f"合并后的点云包含 {len(combined_pcd.points)} 个点。")

# --- 3. (可选) 点云下采样 ---
# 如果点云非常密集，重建会很慢。可以使用voxel_down_sample来减少点数。
# voxel_size 决定了体素的大小，值越大，点越少。
# 你可以根据需要调整这个值。
# combined_pcd = combined_pcd.voxel_down_sample(voxel_size=1.0) # 例如，体素大小为1.0mm
# print(f"下采样后的点云包含 {len(combined_pcd.points)} 个点。")

# --- 4. 估计法向量 ---
# 泊松重建需要点云的法向量信息。
print("正在估计点云法向量...")
# 使用KDTree来查找邻近点
combined_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=5.0, max_nn=30))
# 将法向量方向统一指向相机（或外部），这有助于获得更好的重建效果
combined_pcd.orient_normals_towards_camera_location()

# --- 5. 执行泊松重建 ---
print("开始泊松重建...")
# 使用o3d.geometry.TriangleMesh.create_from_point_cloud_poisson
# depth 参数控制重建的深度，值越大，细节越多，但计算时间和内存消耗也越大。
# 通常从5到10开始尝试。
with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        combined_pcd, depth=8, width=0, scale=1.1, linear_fit=False
    )

print("重建完成。")

# --- 6. (可选) 提取并清理网格 ---
# 泊松重建可能会生成一些低密度的“噪声”几何。我们可以根据密度过滤掉这些部分。
# densities 是一个与每个顶点相关联的值，表示该顶点处的重建置信度。
# 我们可以设置一个阈值，只保留密度高于该阈值的顶点和三角形。
vertices_to_remove = densities < np.quantile(densities, 0.01)
mesh.remove_vertices_by_mask(vertices_to_remove)
print("已根据密度清理网格。")

# --- 7. 显示结果 ---
print("正在显示结果...")
# 创建一个可视化窗口
vis = o3d.visualization.Visualizer()
vis.create_window(window_name="泊松重建结果", width=800, height=600)

# 添加网格到窗口
vis.add_geometry(mesh)

# 为了更好地观察，可以添加坐标系
axis_pcd = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20.0) # size 是坐标轴的长度
vis.add_geometry(axis_pcd)

# 重置视图
vis.reset_view_point(True)

# 运行可视化循环
vis.run()
vis.destroy_window()

# --- 8. (可选) 保存重建的网格 ---
if OUTPUT_MESH_FILE:
    o3d.io.write_triangle_mesh(OUTPUT_MESH_FILE, mesh)
    print(f"重建的网格已保存到: {OUTPUT_MESH_FILE}")

print("程序结束。")