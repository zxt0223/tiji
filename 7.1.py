import cv2
import numpy as np
from scipy.spatial import distance
import csv
import random  # 新增这行，导入random模块
from scipy.signal import savgol_filter   # 新增

#提取基地的14条平行线的中心线并标号
# 读取二值图（确保目标为白色，背景黑色）
img = cv2.imread('2627merged_white_regions.png', cv2.IMREAD_GRAYSCALE)

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)  # 确保二值化

# 1. 去除小面积白像素（噪点）
# 查找所有轮廓
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# 创建空白掩码用于保留大面积区域
mask = np.zeros_like(binary)
min_area = 50  # 最小面积阈值（根据实际情况调整）
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > min_area:  # 只保留面积大于阈值的区域
        cv2.drawContours(mask, [cnt], -1, 255, -1)
# 用掩码过滤原图，去除小面积噪点
binary_clean = cv2.bitwise_and(binary, binary, mask=mask)

# 转换为RGB图像用于可视化
vis_img = cv2.cvtColor(binary_clean, cv2.COLOR_GRAY2BGR)

# 重新查找处理后的轮廓
contours, _ = cv2.findContours(binary_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


# 生成随机颜色（用于区分不同条纹）
def get_random_color():
    return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))


# 按倾斜方向排序目标
contour_info = []
for i, cnt in enumerate(contours):
    rect = cv2.minAreaRect(cnt)
    (cx, cy), (w, h), angle = rect
    contour_info.append((i, cx, cy, angle, cnt))

# 按角度排序（可根据实际调整排序逻辑）
sorted_contours = sorted(contour_info, key=lambda x: (x[3], x[1], x[2]))

# 提取中心线并处理（去除前后50个点）
centerlines = []
for label, (_, cx, cy, angle, cnt) in enumerate(sorted_contours, 1):
    color = get_random_color()

    # 创建目标掩码
    mask = np.zeros_like(binary_clean)
    cv2.drawContours(mask, [cnt], -1, 255, -1)

    # 改用距离变换 + 灰度重心法提取单根中心线
    # ----------------------------------------------------------
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)  # mask 已是 0/255
    # 判断条纹主方向：看最小外接矩形的长边
    if w > h:  # 长边水平 → 逐列扫描
        scan_dim = 'x'
    else:  # 长边竖直   → 逐行扫描
        scan_dim = 'y'

    pts = []
    if scan_dim == 'x':  # 逐列
        for x in range(mask.shape[1]):
            col = dist[:, x]
            if col.sum() < 1e-3:
                continue
            y_arr = np.arange(mask.shape[0])
            yc = np.sum(y_arr * col) / np.sum(col)
            pts.append((x, int(yc)))
    else:  # 逐行
        for y in range(mask.shape[0]):
            row = dist[y, :]
            if row.sum() < 1e-3:
                continue
            x_arr = np.arange(mask.shape[1])
            xc = np.sum(x_arr * row) / np.sum(row)
            pts.append((int(xc), y))

    # 转成 ndarray 方便平滑
    if len(pts) < 3:  # 保险，避免 Savitzky-Golay 报错
        centerline_coords = pts
    else:
        pts = np.array(pts)
        # 按主坐标排序，保证从头到尾
        order_idx = np.argsort(pts[:, 0] if scan_dim == 'x' else pts[:, 1])
        pts = pts[order_idx]
        # 1D 平滑
        window = min(11, len(pts) // 2 * 2 + 1)  # 窗口不超过点数

        pts[:, 1 if scan_dim == 'x' else 0] = savgol_filter(
            pts[:, 1 if scan_dim == 'x' else 0], window, 3).astype(int)
        centerline_coords = pts.tolist()
    centerlines.append(centerline_coords)  # 新增这一行
    # 可视化
    # 绘制条纹轮廓
    cv2.drawContours(vis_img, [cnt], -1, (200, 200, 200), 1)
    # 绘制中心线
    for (x_coord, y_coord) in centerline_coords:
        cv2.circle(vis_img, (x_coord, y_coord), 1, color, -1)
    # 绘制标号
    cv2.putText(
        vis_img,
        f'#{label}',
        (int(cx) - 10, int(cy)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )
    # 绘制中心点
    cv2.circle(vis_img, (int(cx), int(cy)), 3, (255, 255, 255), -1)

# 保存结果到CSV
with open('centerlines.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['label', 'centerline_coordinates'])
    # 用enumerate生成label（从1开始），与条纹编号对应
    for label, coords in enumerate(centerlines, 1):
        coords_str = ';'.join([f'({x},{y})' for x, y in coords])
        writer.writerow([label, coords_str])




# 在第一个文件（shengchengzhongxindianwenjian.py）中添加
# 保存基准条纹数据（用于后续匹配）
def save_reference_stripes(centerlines, contour_info, output_path="reference_stripes.npz"):
    reference_data = {}
    for idx, (i, cx, cy, angle, cnt) in enumerate(sorted_contours, 1):
        # 这里的 label 应该使用当前的 idx，因为前面是按 label 从1开始枚举的
        reference_data[f"stripe_{idx}"] = {
            "centerline": np.array(centerlines[idx - 1]),  # 中心线坐标
            "centroid": (cx, cy),  # 条纹质心
            "angle": angle  # 条纹方向角（度）
        }
    np.savez(output_path, **reference_data)
    print(f"基准条纹数据已保存至 {output_path}")

# 在原代码的"完成！结果已保存..."之前调用
save_reference_stripes(centerlines, contour_info)
print("完成！结果已保存至centerlines.csv和centerlines_visualization.png")