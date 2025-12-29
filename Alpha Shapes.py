# -*- coding: utf-8 -*-
"""
完整脚本：底面边缘 + 表面条纹 → 闭合曲面 → 切片轮廓
author: you
date  : 2025-11-24
"""
import numpy as np
import open3d as o3d
import scipy.spatial as spa
import matplotlib.pyplot as plt
from pathlib import Path

# ========== 参数 ==========
EDGE_FILE   = 'sanwei-point-camera.txt'      # 底面边缘（已三维化）
STRIPE_FILE = 'di-3d-points.txt'   # 表面条纹
VOXEL       = 0.001          # 统一降采样/上采样粒度（m）
POISSON_DEPTH = 11           # 重建精细度（9~12）
SLICE_H     = None           # None=中值，或给具体高度（m）
# ==========================

def load(fn: str):
    assert Path(fn).exists(), f'{fn} 不存在'
    pts = np.loadtxt(fn)
    assert pts.shape[1] == 3, f'{fn} 不是 N×3'
    return pts

def main():
    # 1. 读点 & 分色可视化
    edge  = load(EDGE_FILE)
    stripe= load(STRIPE_FILE)
    pcd_e = o3d.geometry.PointCloud()
    pcd_e.points = o3d.utility.Vector3dVector(edge)
    pcd_e.paint_uniform_color([1, 0, 0])          # 红：底面
    pcd_s = o3d.geometry.PointCloud()
    pcd_s.points = o3d.utility.Vector3dVector(stripe)
    pcd_s.paint_uniform_color([0, 1, 0])          # 绿：条纹
    print('底面点:', len(edge), '条纹点:', len(stripe))
    o3d.visualization.draw_geometries([pcd_e, pcd_s],
                                      window_name='1. 原始分布（红=底面）')

    # 2. 预处理：降采样 + 条纹上采样
    pcd_e = pcd_e.voxel_down_sample(voxel_size=VOXEL)
    pcd_s = pcd_s.voxel_down_sample(voxel_size=VOXEL)
    # Loop 细分两次 → 稠密面
    pcd_s = pcd_s.subdivide_loop(number_of_iterations=2)
    print('上采样后条纹点:', len(pcd_s.points))

    # 3. 底面补“盖子”：Delaunay 三角化
    z_bot = np.asarray(pcd_e.points)[:, 2].mean()
    xy = np.asarray(pcd_e.points)[:, :2]
    tri = spa.Delaunay(xy)
    bot_v = np.hstack([xy, np.full((len(xy), 1), z_bot)])
    bot_mesh = o3d.geometry.TriangleMesh()
    bot_mesh.vertices = o3d.utility.Vector3dVector(bot_v)
    bot_mesh.triangles = o3d.utility.Vector3iVector(tri.simplices)
    bot_mesh.paint_uniform_color([0.7, 0.7, 0.7])

    # 4. 合并所有点并统一法向
    pcd_all = pcd_e + pcd_s
    pcd_all.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL*3, max_nn=50))
    pcd_all.orient_normals_consistent_tangent_plane(100)

    # 5. Poisson 重建
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_all, depth=POISSON_DEPTH, width=0, scale=1.1, linear_fit=False)
    # 去掉飞面
    z_min = np.asarray(pcd_all.points)[:, 2].min()
    mesh.remove_vertices_by_mask(np.asarray(mesh.vertices)[:, 2] < z_min - 1e-3)
    # 拼底盖
    mesh += bot_mesh
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    print('是否水密：', mesh.is_watertight())

    # 6. 切片（老版本兼容）（用 crop_by_plane 等价）
    if SLICE_H is None:
        slice_z = (np.asarray(mesh.vertices)[:, 2].min() +
                   np.asarray(mesh.vertices)[:, 2].max()) / 2
    else:
        slice_z = float(SLICE_H)
    print('切片高度：', slice_z)

    # 6.1 先切：保留 z ≥ slice_z 部分
    cropped = mesh.crop(
        o3d.geometry.AxisAlignedBoundingBox(
            min_bound=[-np.inf, -np.inf, slice_z],
            max_bound=[np.inf, np.inf, np.inf]))
    # 6.2 提取边界环
    boundary = cropped.extract_boundary_loop()
    loops = [np.asarray(cropped.vertices)[loop] for loop in boundary]
    print('提取闭合轮廓数：', len(loops))

    # 7. 可视化
    # 7.1 3D
    mesh.paint_uniform_color([0.85, 0.85, 0.85])
    cropped.paint_uniform_color([1, 0, 0])
    o3d.visualization.draw_geometries([mesh, cropped],
                                      window_name='2. 闭合网格+切片')
    # 7.2 2D 俯视图
    plt.figure()
    for loop in loops:
        plt.plot(loop[:, 0], loop[:, 1], lw=2)
    plt.gca().set_aspect('equal')
    plt.title(f'Slice at z = {slice_z:.4f} m')
    plt.xlabel('X / m'); plt.ylabel('Y / m'); plt.grid(True)
    plt.tight_layout()
    plt.savefig('slice_contour.png', dpi=150)
    plt.show()

    # 8. 保存
    o3d.io.write_triangle_mesh('reconstructed_mesh.ply', mesh)
    if loops:
        np.savetxt('slice_contour_xyz.txt', loops[0], header='x y z')
    print('已保存：reconstructed_mesh.ply | slice_contour.png | slice_contour_xyz.txt')

if __name__ == '__main__':
    main()