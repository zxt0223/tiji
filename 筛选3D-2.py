# -*- coding: utf-8 -*-
"""
单独显示最小包围球
author: you
date: 2025-11-24
"""
import numpy as np
import open3d as o3d
from pathlib import Path
from scipy.spatial import distance


def calculate_minimum_bounding_sphere(points):
    """
    计算最小包围球（Welzl算法简化版）
    """
    # 方法1: 简单方法 - 找到最远点对
    dist_matrix = distance.cdist(points, points)
    max_dist_idx = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
    point_a = points[max_dist_idx[0]]
    point_b = points[max_dist_idx[1]]

    # 球心为两点中点，半径为距离的一半
    sphere_center = (point_a + point_b) / 2
    sphere_radius = np.linalg.norm(point_a - point_b) / 2

    # 方法2: 迭代优化，确保所有点都在球内
    for point in points:
        dist_to_center = np.linalg.norm(point - sphere_center)
        if dist_to_center > sphere_radius:
            # 如果有点在球外，调整球半径
            sphere_radius = dist_to_center

    return sphere_center, sphere_radius


def create_transparent_sphere(center, radius, resolution=30):
    """创建半透明球体"""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    sphere.translate(center)
    return sphere


def visualize_minimum_bounding_sphere_only(points, sphere_center, sphere_radius):
    """
    单独显示最小包围球
    """
    # 创建点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.6, 0.6, 0.8])  # 蓝色点云

    # 创建最小包围球（半透明）
    sphere = create_transparent_sphere(sphere_center, sphere_radius)
    sphere.paint_uniform_color([0, 1, 0])  # 绿色球体
    sphere.compute_vertex_normals()

    # 设置透明度
    sphere = sphere.sample_points_uniformly(number_of_points=1000)  # 转换为点云以便更好显示
    # 或者保持网格但调整视觉效果

    # 创建球心标记点
    center_marker = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius * 0.05)
    center_marker.translate(sphere_center)
    center_marker.paint_uniform_color([1, 0, 0])  # 红色球心

    # 创建坐标轴（可选）
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=sphere_radius * 0.3, origin=sphere_center)

    print(f"最小包围球信息:")
    print(f"球心坐标: ({sphere_center[0]:.1f}, {sphere_center[1]:.1f}, {sphere_center[2]:.1f}) mm")
    print(f"球体半径: {sphere_radius:.1f} mm")
    print(f"球体直径: {sphere_radius * 2:.1f} mm")
    print(f"球体体积: {(4 / 3) * np.pi * (sphere_radius ** 3):.1f} mm³")

    # 验证所有点是否在球内
    max_distance = 0
    for point in points:
        dist = np.linalg.norm(point - sphere_center)
        if dist > max_distance:
            max_distance = dist

    print(f"最远点距离球心: {max_distance:.1f} mm")
    print(f"包围有效性: {'是' if max_distance <= sphere_radius else '否'}")

    # 可视化
    o3d.visualization.draw_geometries([pcd, sphere, center_marker, coordinate_frame],
                                      window_name='最小包围球',
                                      width=1000,
                                      height=800)


def visualize_minimum_bounding_sphere_with_obb(points, sphere_center, sphere_radius, obb):
    """
    显示最小包围球与OBB的对比
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])  # 灰色点云

    # 创建最小包围球
    sphere = create_transparent_sphere(sphere_center, sphere_radius)
    sphere.paint_uniform_color([0, 1, 0])  # 绿色球体
    sphere.compute_vertex_normals()

    # 设置OBB
    obb.color = [1, 0, 0]  # 红色OBB

    # 球心标记
    center_marker = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius * 0.03)
    center_marker.translate(sphere_center)
    center_marker.paint_uniform_color([1, 0, 0])  # 红色球心

    print("\n对比分析:")
    obb_extent = np.array(obb.extent) * 2
    long, mid, short = np.sort(obb_extent)[::-1]
    obb_volume = long * mid * short
    sphere_volume = (4 / 3) * np.pi * (sphere_radius ** 3)

    print(f"OBB体积: {obb_volume:.1f} mm³")
    print(f"球体体积: {sphere_volume:.1f} mm³")
    print(f"体积比 (球/OBB): {sphere_volume / obb_volume:.3f}")

    o3d.visualization.draw_geometries([pcd, sphere, obb, center_marker],
                                      window_name='最小包围球 vs OBB')


def main():
    # 加载数据
    edge_file = 'sanwei-point-camera-new.txt'
    stripe_file = 'di-3d-points.txt'

    if not (Path(edge_file).exists() and Path(stripe_file).exists()):
        print("错误：找不到输入文件！")
        return

    edge_points = np.loadtxt(edge_file)
    stripe_points = np.loadtxt(stripe_file)
    all_points = np.vstack([edge_points, stripe_points])

    print("=== 数据统计 ===")
    print(f"总点数: {len(all_points)}")
    print(f"点云范围 X: {all_points[:, 0].min():.1f} ~ {all_points[:, 0].max():.1f} mm")
    print(f"点云范围 Y: {all_points[:, 1].min():.1f} ~ {all_points[:, 1].max():.1f} mm")
    print(f"点云范围 Z: {all_points[:, 2].min():.1f} ~ {all_points[:, 2].max():.1f} mm")

    # 计算最小包围球
    sphere_center, sphere_radius = calculate_minimum_bounding_sphere(all_points)

    # 计算OBB用于对比
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    obb = pcd.get_oriented_bounding_box()

    # 单独显示最小包围球
    print("\n" + "=" * 50)
    print("单独显示最小包围球")
    print("=" * 50)
    visualize_minimum_bounding_sphere_only(all_points, sphere_center, sphere_radius)

    # 显示与OBB的对比
    print("\n" + "=" * 50)
    print("最小包围球与OBB对比")
    print("=" * 50)
    visualize_minimum_bounding_sphere_with_obb(all_points, sphere_center, sphere_radius, obb)

    # 保存最小包围球结果
    sphere_data = {
        'sphere_center': sphere_center,
        'sphere_radius': sphere_radius,
        'sphere_diameter': sphere_radius * 2,
        'sphere_volume': (4 / 3) * np.pi * (sphere_radius ** 3),
        'point_cloud': all_points
    }

    #np.savez('minimum_bounding_sphere.npz', **sphere_data)

    # 保存球体为PLY文件
    sphere_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius, resolution=50)
    sphere_mesh.translate(sphere_center)
   # o3d.io.write_triangle_mesh('minimum_bounding_sphere.ply', sphere_mesh)

    print(f"\n=== 结果保存 ===")
    print("最小包围球数据: minimum_bounding_sphere.npz")
    print("最小包围球模型: minimum_bounding_sphere.ply")


if __name__ == '__main__':
    main()