import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ========== 第一部分：条纹中心提取（复用并优化2center-line.py逻辑） ==========
# ------------ 参数设置 ------------
#original_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/stone-p/image_20250630202627.jpg"
stripe_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/stone-p/stone-xingbian-naoguang75/image_20250630202712.jpg"
num_calibrated_stripes = 14  # 已标定的条纹数量
# HSV阈值（可根据实际图像微调）
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])
lower_green = np.array([40, 100, 50])
upper_green = np.array([70, 255, 255])

# 读取图像并转换为HSV
stripe = cv2.imread(stripe_path)
stripe_hsv = cv2.cvtColor(stripe, cv2.COLOR_BGR2HSV)
stripe_gray = cv2.cvtColor(stripe, cv2.COLOR_BGR2GRAY)

# 提取红、绿条纹掩码并优化
mask_red = cv2.bitwise_or(
    cv2.inRange(stripe_hsv, lower_red1, upper_red1),
    cv2.inRange(stripe_hsv, lower_red2, upper_red2)
)
mask_green = cv2.inRange(stripe_hsv, lower_green, upper_green)
mask_all = cv2.bitwise_or(mask_red, mask_green)

# 掩码去噪（优化核大小，提升条纹连续性）
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask_clean = cv2.morphologyEx(mask_all, cv2.MORPH_OPEN, kernel, iterations=1)
mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=1)

# 骨架提取（保留条纹中心轴线）
skeleton = cv2.ximgproc.thinning(mask_clean)


# 亚像素中心提取（复用原函数，优化边界判断）
def subpixel_centers(skeleton, gray_img, window_size=5):
    subpixel_centers = []
    y_indices, x_indices = np.where(skeleton == 255)
    h, w = gray_img.shape
    half_win = window_size // 2
    for x, y in zip(x_indices, y_indices):
        # 优化窗口范围，避免越界
        x_start = max(0, x - half_win)
        x_end = min(w, x + half_win + 1)
        y_start = max(0, y - half_win)
        y_end = min(h, y + half_win + 1)
        window = gray_img[y_start:y_end, x_start:x_end]
        if window.size == 0 or np.sum(window) == 0:
            continue
        # 计算亚像素偏移
        x_offsets = np.arange(x_start, x_end) - x
        y_offsets = np.arange(y_start, y_end) - y
        y_offsets_2d = y_offsets.reshape(-1, 1)
        dx = np.sum(window * x_offsets) / np.sum(window)
        dy = np.sum(window * y_offsets_2d) / np.sum(window)
        subpixel_centers.append((x + dx, y + dy))
    return np.array(subpixel_centers, dtype=np.float32)


# 提取所有条纹的亚像素中心
all_centers = subpixel_centers(skeleton, stripe_gray)
print(f"提取到 {len(all_centers)} 个条纹亚像素中心")


# ========== 第二部分：条纹匹配（与14条标定条纹关联） ==========
def fit_stripe_direction(points):
    """拟合单条条纹的主方向（返回方向角，单位：弧度）"""
    if len(points) < 2:
        return 0.0
    # 最小二乘拟合直线：y = kx + b
    x = points[:, 0].reshape(-1, 1)
    y = points[:, 1]
    k, b = np.polyfit(x.flatten(), y, deg=1)
    # 方向角：与X轴的夹角（k = tanθ → θ = arctan(k)）
    direction_angle = np.arctan(k)
    return direction_angle


def match_non_axial_stripes(all_centers, num_calibrated=14):
    """非水平/垂直条纹匹配：按主方向+垂直投影聚类"""
    if len(all_centers) < num_calibrated * 3:  # 每条条纹至少3个点
        raise ValueError("提取的中心点数不足，无法稳定匹配")

    # 步骤1：粗拟合所有条纹的整体主方向（取多数点的拟合方向）
    # 先按粗略距离分组，拟合每组方向
    temp_kmeans = KMeans(n_clusters=num_calibrated, random_state=42, n_init=10)
    temp_labels = temp_kmeans.fit_predict(all_centers)

    direction_angles = []
    for label in range(num_calibrated):
        cluster_points = all_centers[temp_labels == label]
        if len(cluster_points) >= 3:
            angle = fit_stripe_direction(cluster_points)
            direction_angles.append(angle)

    # 整体主方向：取中位数（抗异常值）
    overall_direction = np.median(direction_angles) if direction_angles else 0.0
    print(f"条纹整体主方向：{np.degrees(overall_direction):.1f}°")

    # 步骤2：计算所有点在“垂直于主方向”上的投影坐标
    # 垂直于主方向的单位向量：(sinθ, -cosθ)（θ为主方向角）
    vertical_dir = np.array([np.sin(overall_direction), -np.cos(overall_direction)])
    # 投影坐标 = 点坐标 · 垂直方向单位向量（所有点沿该方向排序）
    projection_coords = np.dot(all_centers, vertical_dir).reshape(-1, 1)

    # 步骤3：按投影坐标聚类（对应14条条纹）
    scaler = StandardScaler()
    projection_scaled = scaler.fit_transform(projection_coords)
    kmeans = KMeans(n_clusters=num_calibrated, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(projection_scaled)

    # 步骤4：分配条纹编号（按投影坐标排序）
    cluster_projections = []
    for label in range(num_calibrated):
        cluster_points = all_centers[cluster_labels == label]
        if len(cluster_points) == 0:
            continue
        # 聚类中心的投影坐标
        cluster_proj = np.mean(np.dot(cluster_points, vertical_dir))
        cluster_projections.append((cluster_proj, label))

    # 按投影坐标排序，分配编号1~14
    cluster_projections.sort(key=lambda x: x[0])
    label_to_stripe_id = {old_label: new_id + 1 for new_id, (_, old_label) in enumerate(cluster_projections)}

    # 整理匹配结果
    matched_stripes = {sid: [] for sid in range(1, num_calibrated + 1)}
    for center, label in zip(all_centers, cluster_labels):
        if label in label_to_stripe_id:
            stripe_id = label_to_stripe_id[label]
            matched_stripes[stripe_id].append(center)

    # 过滤空条纹，转换为numpy数组
    matched_stripes = {
        sid: np.array(points) for sid, points in matched_stripes.items() if len(points) > 2
    }
    return matched_stripes, overall_direction
matched_stripes, stripe_direction = match_non_axial_stripes(all_centers, num_calibrated_stripes)
print(f"成功匹配 {len(matched_stripes)}/{num_calibrated_stripes} 条条纹")
def visualize_matched_stripes(stripe_img, matched_stripes):
    """可视化匹配后的所有条纹"""
    vis_img = cv2.cvtColor(stripe_img, cv2.COLOR_BGR2RGB)
    colors = plt.cm.tab20(np.linspace(0, 1, len(matched_stripes)))
    for i, (sid, points) in enumerate(matched_stripes.items()):
        color = (int(colors[i][0]*255), int(colors[i][1]*255), int(colors[i][2]*255))
        for (x, y) in points:
            cv2.circle(vis_img, (int(round(x)), int(round(y))), 2, color, -1)
        cv2.putText(vis_img, f"Stripe {sid}", (int(np.mean(points[:,0])), int(np.mean(points[:,1]))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return vis_img

# 生成匹配条纹的可视化图像
vis_img = visualize_matched_stripes(stripe, matched_stripes)






def load_reference_stripes(reference_path="reference_stripes.npz"):
    """加载无变形参考条纹（14条）"""
    reference_data = np.load(reference_path)
    reference_stripes = {
        int(key): reference_data[key] for key in reference_data.files
    }
    return reference_stripes

def filter_deformed_stripes(matched_stripes, reference_stripes, deform_threshold=3.0):
    """筛选发生形变的条纹：对比参考条纹的坐标偏移"""
    deformed_stripes = {}

    for stripe_id in matched_stripes.keys():
        if stripe_id not in reference_stripes:
            continue

        # 当前条纹中心与参考条纹中心的匹配（按索引对应，假设条纹长度一致）
        current_points = matched_stripes[stripe_id]
        ref_points = reference_stripes[stripe_id]

        # 取较短的点集长度，避免索引越界
        min_len = min(len(current_points), len(ref_points))
        if min_len < 3:
            continue

        # 计算对应点的欧氏距离（偏移量）
        offsets = np.linalg.norm(current_points[:min_len] - ref_points[:min_len], axis=1)
        avg_offset = np.mean(offsets)

        # 平均偏移超过阈值，视为形变条纹
        if avg_offset > deform_threshold:
            deformed_stripes[stripe_id] = current_points
            print(f"条纹 {stripe_id}: 平均偏移 {avg_offset:.2f}px（视为形变）")
        else:
            print(f"条纹 {stripe_id}: 平均偏移 {avg_offset:.2f}px（无明显形变）")

    return deformed_stripes
reference_stripes = load_reference_stripes("reference_stripes.npz")  # 提前准备
deformed_stripes = filter_deformed_stripes(matched_stripes, reference_stripes, deform_threshold=3.0)
print(f"筛选出 {len(deformed_stripes)} 条形变条纹")

# ========== 第三部分：结果可视化与保存 ==========
# ========== 形变条纹可视化与保存 ==========
def visualize_deformed_stripes(stripe_img, deformed_stripes):
    """可视化形变条纹（红色标记）"""
    vis_img = cv2.cvtColor(stripe_img, cv2.COLOR_BGR2RGB)
    colors = plt.cm.tab20(np.linspace(0, 1, len(deformed_stripes)))
    for i, (sid, points) in enumerate(deformed_stripes.items()):
        color = (int(colors[i][0]*255), int(colors[i][1]*255), int(colors[i][2]*255))
        for (x, y) in points:
            cv2.circle(vis_img, (int(round(x)), int(round(y))), 2, color, -1)
        cv2.putText(vis_img, f"Deformed {sid}", (int(np.mean(points[:,0])), int(np.mean(points[:,1]))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    return vis_img

# 保存形变条纹结果
if deformed_stripes:
    deformed_stripes = {str(key): value for key, value in deformed_stripes.items()}
    np.savez("deformed_stripes.npz", **deformed_stripes)
    vis_deformed = visualize_deformed_stripes(stripe, deformed_stripes)
    cv2.imwrite("deformed_stripes_visual.png", cv2.cvtColor(vis_deformed, cv2.COLOR_RGB2BGR))
    print("形变条纹已保存：deformed_stripes.npz 和 deformed_stripes_visual.png")

# 显示结果
plt.figure(figsize=(18, 8))
plt.subplot(131), plt.imshow(cv2.cvtColor(stripe, cv2.COLOR_BGR2RGB)), plt.title("原始条纹图")
plt.subplot(132), plt.imshow(vis_img), plt.title(f"匹配后条纹（方向：{np.degrees(stripe_direction):.1f}°）")
plt.subplot(133), plt.imshow(vis_deformed), plt.title("形变条纹（红色标记）")
plt.tight_layout()
plt.show()