import json
import numpy as np
import os


def extract_points_from_json(json_file_path):
    """
    从标注JSON文件中提取所有点的二维坐标
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    points_list = []

    # 处理多边形标注
    if 'shapes' in data:
        for shape in data['shapes']:
            if shape['shape_type'] in ['polygon', 'point', 'rectangle', 'circle'] and 'points' in shape:
                points_list.extend(shape['points'])

    # 处理标注点直接存储在根目录的情况
    elif 'points' in data:
        points_list = data['points']

    return np.array(points_list)


def save_points_to_txt(json_file_path, output_txt_path, format_type="simple"):
    """
    将JSON中的点坐标保存为txt文件

    参数:
        json_file_path: JSON文件路径
        output_txt_path: 输出txt文件路径
        format_type: 格式类型
            - "simple": 简单格式 x,y
            - "detailed": 详细格式，带序号
            - "matrix": 矩阵格式
    """

    points = extract_points_from_json(json_file_path)

    with open(output_txt_path, 'w', encoding='utf-8') as f:
        # 写入文件头
        f.write(f"# 从 {os.path.basename(json_file_path)} 提取的二维点坐标\n")
        f.write(f"# 总共 {len(points)} 个点\n")
        f.write(f"# 格式: {format_type}\n")
        f.write("# " + "=" * 50 + "\n\n")

        if format_type == "simple":
            # 简单格式: x,y
            for point in points:
                f.write(f"{point[0]},{point[1]}\n")

        elif format_type == "detailed":
            # 详细格式: 序号 x y
            f.write("ID\tX\tY\n")
            f.write("-" * 20 + "\n")
            for i, point in enumerate(points):
                f.write(f"{i + 1}\t{point[0]:.2f}\t{point[1]:.2f}\n")

        elif format_type == "matrix":
            # 矩阵格式: [x, y]
            f.write("points = [\n")
            for i, point in enumerate(points):
                if i == len(points) - 1:
                    f.write(f"    [{point[0]}, {point[1]}]\n")
                else:
                    f.write(f"    [{point[0]}, {point[1]}],\n")
            f.write("]\n")

    print(f"成功提取 {len(points)} 个点坐标到: {output_txt_path}")
    return points


# 使用示例
json_file = "image_20250630202712.json"
output_file = "points_2d.txt"

points = save_points_to_txt(json_file, output_file, format_type="detailed")