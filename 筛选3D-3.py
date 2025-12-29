# -*- coding: utf-8 -*-
"""
完整可运行脚本：底面边缘 + 表面条纹 → 闭合曲面 → 切片轮廓 + OBB
author: you
date  : 2025-11-24
"""
import numpy as np
import open3d as o3d
import scipy.spatial as spa
import matplotlib.pyplot as plt
from pathlib import Path

# ================== 参数 ==================
EDGE_FILE   = 'sanwei-point-camera-new.txt'   # 新红色（363 mm）
STRIPE_FILE = 'di-3d-points.txt'            # 绿色条纹
VOXEL       = 0.001          # 降采样粒度（m）
POISSON_DEPTH = 11           # 重建精细度
SLICE_H     = None           # None=中值切片
# ========================================

def load(fn: str):
    assert Path(fn).exists(), f'{fn} 不存在'
    pts = np.loadtxt(fn)
    assert pts.shape[1] == 3, f'{fn} 不是 N×3'
    return pts

def main():
    # 1. 读点 + 当场验证文件
    edge  = load(EDGE_FILE)
    stripe= load(STRIPE_FILE)
    print('=== 文件加载检查 ===')
    print('加载文件:', EDGE_FILE)
    print('文件存在？', Path(EDGE_FILE).exists())
    print('加载后红色 Z min/max:', edge[:, 2].min(), edge[:, 2].max())

    # 2. 层位检测（必须在任何平移/归零之前）
    print('=== 层位检测（平移前）===')
    print('绿色 Z min/max :', stripe[:, 2].min(), stripe[:, 2].max())
    print('红色 Z  min/max :', edge[:, 2].min(), edge[:, 2].max())

    # 3. 可选：整体平移到「台面 = 0」
    offset_z = stripe[:, 2].min()
    edge[:, 2]   -= offset_z
    stripe[:, 2] -= offset_z

    # 4. 中心差 & 自动平移（仅用于可视化同框）
    pcd_e = o3d.geometry.PointCloud()
    pcd_e.points = o3d.utility.Vector3dVector(edge)
    pcd_s = o3d.geometry.PointCloud()
    pcd_s.points = o3d.utility.Vector3dVector(stripe)
    center_e = edge.mean(axis=0)
    center_s = stripe.mean(axis=0)
    if np.linalg.norm(center_e - center_s) > 0.1:
        offset = center_s - center_e
        pcd_e.translate(offset)
        edge = np.asarray(pcd_e.points)  # 更新

    # 5. 分色可视化（顺序弹窗）
    pcd_e.paint_uniform_color([1, 0, 0])   # 红
    pcd_s.paint_uniform_color([0, 1, 0])   # 绿
    vis1 = o3d.visualization.Visualizer()
    vis1.create_window(window_name='1. 红=底面 绿=条纹', width=800, height=600)
    vis1.add_geometry(pcd_e)
    vis1.add_geometry(pcd_s)
    vis1.run()          # 阻塞直到你关窗
    vis1.destroy_window()

    # 6. 预处理：降采样（无上采样）
    pcd_e = pcd_e.voxel_down_sample(voxel_size=VOXEL)
    pcd_s = pcd_s.voxel_down_sample(voxel_size=VOXEL)
    print('预处理后条纹点:', len(pcd_s.points))

    # 7. 底面补盖子（Delaunay）
    z_bot = np.asarray(pcd_e.points)[:, 2].mean()
    xy  = np.asarray(pcd_e.points)[:, :2]
    tri = spa.Delaunay(xy)
    bot_v = np.hstack([xy, np.full((len(xy), 1), z_bot)])
    bot_mesh = o3d.geometry.TriangleMesh()
    bot_mesh.vertices = o3d.utility.Vector3dVector(bot_v)
    bot_mesh.triangles = o3d.utility.Vector3iVector(tri.simplices)
    bot_mesh.paint_uniform_color([0.7, 0.7, 0.7])

    # 8. 合并点云 + 法向估计
    pcd_all = pcd_e + pcd_s
    pcd_all.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL*3, max_nn=50))
    pcd_all.orient_normals_consistent_tangent_plane(100)

    # 9. Poisson 重建
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_all, depth=POISSON_DEPTH, width=0, scale=1.1, linear_fit=False)
    # 去飞面
    z_min_m = np.asarray(pcd_all.points)[:, 2].min() - 0.005
    mesh.remove_vertices_by_mask(np.asarray(mesh.vertices)[:, 2] < z_min_m - 1e-3)
    # 拼底盖
    mesh += bot_mesh
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    print('是否水密：', mesh.is_watertight())

    # 10. 切片（老版本兼容）
    if SLICE_H is None:
        slice_z = (np.asarray(mesh.vertices)[:, 2].min() +
                   np.asarray(mesh.vertices)[:, 2].max()) / 2
    else:
        slice_z = float(SLICE_H)
    print('切片高度：', slice_z)
    cropped = mesh.crop(
        o3d.geometry.AxisAlignedBoundingBox(
            min_bound=[-np.inf, -np.inf, slice_z],
            max_bound=[np.inf, np.inf, np.inf]))
    # 老版本无 extract_boundary_loop() → 用 extract_edges()
    edges = cropped.extract_edges()
    lines = o3d.geometry.LineSet()
    lines.points = edges.points
    lines.lines  = edges.lines
    print('提取边界线完成（老版本无环拆分）')

    # 11. 可视化（顺序弹窗）
    mesh.paint_uniform_color([0.85, 0.85, 0.85])
    lines.paint_uniform_color([1, 0, 0])   # 红色边界
    vis2 = o3d.visualization.Visualizer()
    vis2.create_window(window_name='2. 闭合网格+边界', width=800, height=600)
    vis2.add_geometry(mesh)
    vis2.add_geometry(lines)
    vis2.run()          # 阻塞直到你关窗
    vis2.destroy_window()

    # 12. 2D 俯视图（用边界点）
    pts_b = np.asarray(lines.points)
    plt.figure()
    plt.scatter(pts_b[:, 0], pts_b[:, 1], s=1, c='r')
    plt.gca().set_aspect('equal')
    plt.title(f'Boundary at z = {slice_z:.4f} m')
    plt.xlabel('X / m'); plt.ylabel('Y / m'); plt.grid(True)
    plt.tight_layout()
    plt.savefig('slice_contour.png', dpi=150)
    plt.show()

    # 13. 保存
    o3d.io.write_triangle_mesh('reconstructed_mesh.ply', mesh)
    if len(pts_b) > 0:
        np.savetxt('slice_contour_xyz.txt', pts_b, header='x y z')
    print('已保存：reconstructed_mesh.ply | slice_contour.png | slice_contour_xyz.txt')

    # 14. 等效椭球（长/中/短轴）
    vertices = np.asarray(mesh.vertices)
    cov = np.cov(vertices.T)  # 3×3 协方差
    eigvals, eigvecs = np.linalg.eigh(cov)  # 特征值/向量
    # 半轴长 = sqrt(特征值) ×2 → mm
    semi_axes = np.sqrt(eigvals) * 2.0 * 1000  # mm
    long, mid, short = np.sort(semi_axes)[::-1]  # 长>中>短
    print('\n=== 等效椭球 ===')
    print('长轴 (mm):', long)
    print('中轴 (mm):', mid)
    print('短轴 (mm):', short)
    print('主轴方向 (特征向量):', eigvecs)

    # 15. 可视化椭球（老版本兼容：用 LineSet 画三轴）
    center = vertices.mean(axis=0)
    axes = eigvecs.T * semi_axes / 1000.0  # 缩放回米
    lines = [[center, center + axes[i]] for i in range(3)]
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector([center, center + axes[0], center + axes[1], center + axes[2]])
    line_set.lines = o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3]])
    line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # 红绿蓝

    # 16. 可视化（顺序弹窗）
    mesh.paint_uniform_color([0.85, 0.85, 0.85])
    vis4 = o3d.visualization.Visualizer()
    vis4.create_window(window_name='4. 网格 + 等效椭球轴', width=800, height=600)
    vis4.add_geometry(mesh)
    vis4.add_geometry(line_set)
    vis4.run()  # 阻塞直到你关窗
    vis4.destroy_window()




if __name__ == '__main__':
    main()