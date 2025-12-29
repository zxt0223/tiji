import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA


def read_points_from_file(filename, target_regions=[27, 32, 33]):
    """从文件中读取指定第一列数值的点，使用第3、4、5列作为坐标"""
    points = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 5:
                try:
                    region = int(parts[0])
                    if region in target_regions:
                        # 使用第3、4、5列作为x,y,z坐标
                        x, y, z = map(float, parts[2:5])
                        points.append([x, y, z])
                except ValueError:
                    continue
    return np.array(points)


def compute_obb(points):
    """计算三维点的OBB和主轴尺寸"""
    # 计算质心
    centroid = np.mean(points, axis=0)

    # 使用PCA找到主方向
    pca = PCA(n_components=3)
    pca.fit(points)

    # 主成分（坐标轴方向）
    axes = pca.components_

    # 将点转换到新的坐标系
    transformed_points = (points - centroid) @ axes.T

    # 在新坐标系中找到边界
    min_vals = np.min(transformed_points, axis=0)
    max_vals = np.max(transformed_points, axis=0)

    # 计算尺寸（长、中、短轴）
    dimensions = max_vals - min_vals

    # 按尺寸排序：长 > 中 > 短
    sorted_indices = np.argsort(dimensions)[::-1]
    dimensions_sorted = dimensions[sorted_indices]
    axes_sorted = axes[sorted_indices]

    # 计算OBB的8个角点
    corners_local = np.array([
        [min_vals[0], min_vals[1], min_vals[2]],
        [max_vals[0], min_vals[1], min_vals[2]],
        [max_vals[0], max_vals[1], min_vals[2]],
        [min_vals[0], max_vals[1], min_vals[2]],
        [min_vals[0], min_vals[1], max_vals[2]],
        [max_vals[0], min_vals[1], max_vals[2]],
        [max_vals[0], max_vals[1], max_vals[2]],
        [min_vals[0], max_vals[1], max_vals[2]]
    ])

    # 转换回世界坐标系
    corners_world = corners_local @ axes + centroid

    return {
        'centroid': centroid,
        'axes': axes_sorted,
        'dimensions': dimensions_sorted,
        'corners': corners_world,
        'long_axis': dimensions_sorted[0],
        'medium_axis': dimensions_sorted[1],
        'short_axis': dimensions_sorted[2]
    }


def visualize_points_and_obb(points, obb_result):
    """可视化点云和OBB"""
    # 创建图形
    fig = plt.figure(figsize=(16, 12))

    # 1. 3D视图
    ax1 = fig.add_subplot(221, projection='3d')

    # 绘制点云
    ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                c='blue', alpha=0.6, s=2, label='点云')

    # 绘制OBB
    corners = obb_result['corners']
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]  # 侧面
    ]

    for edge in edges:
        ax1.plot3D(*zip(corners[edge[0]], corners[edge[1]]),
                   'red', linewidth=3, label='OBB' if edge == [0, 1] else "")

    # 绘制主轴
    centroid = obb_result['centroid']
    axes = obb_result['axes']
    dimensions = obb_result['dimensions']

    colors = ['red', 'green', 'blue']
    labels = ['长轴', '中轴', '短轴']

    for i, (axis, color, label) in enumerate(zip(axes, colors, labels)):
        end_point = centroid + axis * dimensions[i] / 2
        ax1.quiver(centroid[0], centroid[1], centroid[2],
                   end_point[0] - centroid[0], end_point[1] - centroid[1], end_point[2] - centroid[2],
                   color=color, linewidth=2, arrow_length_ratio=0.1, label=label)

    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.set_title('3D点云和OBB包围盒 (第一列: 27,32,33)')
    ax1.legend()

    # 2. XY平面投影
    ax2 = fig.add_subplot(222)
    ax2.scatter(points[:, 0], points[:, 1], c='blue', alpha=0.6, s=1)
    # 绘制OBB在XY平面的投影
    for edge in edges:
        ax2.plot([corners[edge[0]][0], corners[edge[1]][0]],
                 [corners[edge[0]][1], corners[edge[1]][1]], 'red', linewidth=2)
    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_title('XY平面投影')
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    # 3. XZ平面投影
    ax3 = fig.add_subplot(223)
    ax3.scatter(points[:, 0], points[:, 2], c='blue', alpha=0.6, s=1)
    # 绘制OBB在XZ平面的投影
    for edge in edges:
        ax3.plot([corners[edge[0]][0], corners[edge[1]][0]],
                 [corners[edge[0]][2], corners[edge[1]][2]], 'red', linewidth=2)
    ax3.set_xlabel('X (mm)')
    ax3.set_ylabel('Z (mm)')
    ax3.set_title('XZ平面投影')
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')

    # 4. YZ平面投影
    ax4 = fig.add_subplot(224)
    ax4.scatter(points[:, 1], points[:, 2], c='blue', alpha=0.6, s=1)
    # 绘制OBB在YZ平面的投影
    for edge in edges:
        ax4.plot([corners[edge[0]][1], corners[edge[1]][1]],
                 [corners[edge[0]][2], corners[edge[1]][2]], 'red', linewidth=2)
    ax4.set_xlabel('Y (mm)')
    ax4.set_ylabel('Z (mm)')
    ax4.set_title('YZ平面投影')
    ax4.grid(True, alpha=0.3)
    ax4.set_aspect('equal')

    plt.tight_layout()
    plt.show()

    # 单独显示尺寸信息
    print("\n=== 可视化说明 ===")
    print("• 红色框: OBB包围盒")
    print("• 红色箭头: 长轴方向")
    print("• 绿色箭头: 中轴方向")
    print("• 蓝色箭头: 短轴方向")
    print("• 蓝色点: 原始点云数据")


def create_sample_data():
    """创建示例数据用于测试"""
    # 生成一些示例点数据
    np.random.seed(42)
    n_points = 200

    # 创建一个椭球形状的点云
    theta = np.random.uniform(0, 2 * np.pi, n_points)
    phi = np.random.uniform(0, np.pi, n_points)

    # 设置不同的轴长来模拟石头形状
    a, b, c = 50, 30, 20  # 长、中、短轴

    x = a * np.sin(phi) * np.cos(theta) + np.random.normal(0, 2, n_points)
    y = b * np.sin(phi) * np.sin(theta) + np.random.normal(0, 2, n_points)
    z = c * np.cos(phi) + np.random.normal(0, 2, n_points)

    points = np.column_stack([x, y, z])
    return points


def main():
    filename = '3d_points_zhongxinxian.txt'

    try:
        # 读取点数据
        points = read_points_from_file(filename)

        if len(points) == 0:
            print("未找到符合条件的点数据，使用示例数据...")
            points = create_sample_data()
            print("使用示例数据进行演示")

        print(f"找到 {len(points)} 个点")
        print(f"点云范围:")
        print(f"X: {np.min(points[:, 0]):.2f} ~ {np.max(points[:, 0]):.2f} mm")
        print(f"Y: {np.min(points[:, 1]):.2f} ~ {np.max(points[:, 1]):.2f} mm")
        print(f"Z: {np.min(points[:, 2]):.2f} ~ {np.max(points[:, 2]):.2f} mm")

        # 计算OBB
        obb_result = compute_obb(points)

        # 输出结果
        print("\n" + "=" * 50)
        print("OBB 计算结果")
        print("=" * 50)
        print(
            f"质心坐标: ({obb_result['centroid'][0]:.3f}, {obb_result['centroid'][1]:.3f}, {obb_result['centroid'][2]:.3f}) mm")
        print(f"长轴尺寸: {obb_result['long_axis']:.3f} mm")
        print(f"中轴尺寸: {obb_result['medium_axis']:.3f} mm")
        print(f"短轴尺寸: {obb_result['short_axis']:.3f} mm")
        print(f"体积(近似): {np.prod(obb_result['dimensions']):.3f} mm³")

        print("\n主轴方向向量:")
        for i, axis in enumerate(['长轴', '中轴', '短轴']):
            print(
                f"{axis}: ({obb_result['axes'][i][0]:.3f}, {obb_result['axes'][i][1]:.3f}, {obb_result['axes'][i][2]:.3f})")

        # 计算长宽比
        length_ratio = obb_result['long_axis'] / obb_result['medium_axis']
        width_ratio = obb_result['medium_axis'] / obb_result['short_axis']
        print(f"\n长宽比: {length_ratio:.3f}")
        print(f"宽厚比: {width_ratio:.3f}")

        # 可视化
        print("\n生成可视化图形...")
        visualize_points_and_obb(points, obb_result)

    except FileNotFoundError:
        print(f"文件 {filename} 未找到")
        print("请确保文件路径正确")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

    print("开始计算石头轮廓的OBB和尺寸...")
    print("筛选条件: 第一列为27、32、33的点")
    print("坐标列: 第3、4、5列作为X,Y,Z坐标")
    print("-" * 60)

    main()