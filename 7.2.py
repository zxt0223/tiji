import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance
from scipy.optimize import linear_sum_assignment


# ========== 核心工具函数（补充缺失定义） ==========
def fit_stripe_direction(points):
    """通过最小二乘法拟合条纹方向，返回弧度制角度"""
    x = points[:, 0]
    y = points[:, 1]
    # 拟合直线 y = kx + b
    A = np.vstack([x, np.ones(len(x))]).T
    k, b = np.linalg.lstsq(A, y, rcond=None)[0]
    # 计算角度（弧度）
    return np.arctan(k)


def match_non_axial_stripes(all_centers, num_stripes):
    """使用KMeans聚类将中心点分组为指定数量的条纹"""
    if len(all_centers) < num_stripes:
        raise ValueError("提取的中心点数量少于预期条纹数")

    # 标准化特征
    scaler = StandardScaler()
    centers_scaled = scaler.fit_transform(all_centers)

    # KMeans聚类（显式设置n_init消除警告）
    kmeans = KMeans(n_clusters=num_stripes, random_state=42, n_init=10)
    labels = kmeans.fit_predict(centers_scaled)

    # 按聚类标签分组
    matched = {}
    directions = {}
    for label in range(num_stripes):
        mask = labels == label
        stripe_points = all_centers[mask]
        matched[label] = stripe_points
        # 计算每个条纹的方向
        directions[label] = fit_stripe_direction(stripe_points)

    return matched, directions


# ========== 第一部分：条纹中心提取 ==========
# ------------ 参数设置 ------------
num_calibrated_stripes = 14  # 已标定的条纹数量
# 图像路径（使用相对路径更灵活）
stripe_dir = os.path.join("stone-p", "stone-xingbian-naoguang75")
stripe_path = os.path.join(stripe_dir, "image_20250630202712.jpg")

# HSV阈值（可根据实际图像微调）
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])
lower_green = np.array([40, 100, 50])
upper_green = np.array([70, 255, 255])

# 读取图像（添加异常处理）
try:
    stripe = cv2.imread(stripe_path)
    if stripe is None:
        raise FileNotFoundError(f"无法读取图像文件: {stripe_path}")
except Exception as e:
    print(f"图像读取错误: {e}")
    exit(1)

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


# ========== 可视化工具（验证各步骤结果） ==========
def visualize_subpixel_centers(original_img, subpixel_points):
    """可视化亚像素中心提取结果"""
    vis_img = original_img.copy()
    for (x, y) in subpixel_points:
        cv2.circle(vis_img, (int(round(x)), int(round(y))), 1, (0, 255, 0), -1)  # 绿色点
    cv2.imwrite("subpixel_centers.png", vis_img)
    print("亚像素中心提取结果已保存：subpixel_centers.png")
    return vis_img


def visualize_clusters(original_img, clusters):
    """可视化初步聚类结果"""
    vis_img = original_img.copy()
    # 生成14种不同颜色
    colors = [(np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255)) for _ in clusters]
    for label, points in clusters.items():
        color = colors[label]
        for (x, y) in points:
            cv2.circle(vis_img, (int(round(x)), int(round(y))), 2, color, -1)
        # 标记聚类编号
        centroid = np.mean(points, axis=0)
        cv2.putText(vis_img, f"Cls {label}", (int(centroid[0]), int(centroid[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.imwrite("cluster_result.png", vis_img)
    print("初步聚类结果已保存：cluster_result.png")
    return vis_img


def visualize_reference_stripes(original_img, reference_stripes):
    """可视化基准条纹数据"""
    vis_img = original_img.copy()
    for sid, ref in reference_stripes.items():
        # 绘制基准条纹中心线
        for (x, y) in ref["centerline"]:
            cv2.circle(vis_img, (int(x), int(y)), 1, (255, 0, 0), -1)  # 蓝色点
        # 标记基准编号
        cv2.putText(vis_img, f"Ref {sid}", (int(ref["centroid"][0]), int(ref["centroid"][1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    cv2.imwrite("reference_stripes_vis.png", vis_img)
    print("基准条纹可视化已保存：reference_stripes_vis.png")
    return vis_img


# ========== 第二部分：基准条纹匹配与标号对应 ==========
def load_reference_stripes(reference_path="reference_stripes.npz"):
    """加载基准条纹数据（修正键名解析）"""
    try:
        ref_data = np.load(reference_path, allow_pickle=True)
    except FileNotFoundError:
        print(f"错误: 未找到基准条纹数据文件 {reference_path}")
        exit(1)

    reference = {}
    for key in ref_data.files:
        # 从"stripe_1"中提取数字部分作为条纹ID
        try:
            stripe_id = int(key.split("_")[1])
        except (IndexError, ValueError):
            print(f"警告: 无效的基准键名格式 {key}，已跳过")
            continue

        data = ref_data[key].item() if hasattr(ref_data[key], 'item') else ref_data[key]
        reference[stripe_id] = {
            "centerline": data["centerline"],
            "centroid": data["centroid"],
            "angle": data["angle"]
        }
    return reference


def match_with_reference(matched_stripes, reference_stripes):
    """将形变条纹与基准条纹标号精确对应"""
    # 1. 预处理：计算每个候选条纹的质心和方向角
    candidate_info = []
    for cand_id, points in matched_stripes.items():
        if len(points) < 5:  # 过滤点数太少的条纹
            continue
        # 计算质心
        centroid = np.mean(points, axis=0)
        # 计算方向角（弧度转度）
        angle = np.degrees(fit_stripe_direction(points))
        candidate_info.append({
            "id": cand_id,
            "points": points,
            "centroid": centroid,
            "angle": angle
        })

    # 2. 与基准条纹一对一匹配（最小代价匹配）
    ref_ids = list(reference_stripes.keys())
    cand_ids = [c["id"] for c in candidate_info]
    cost_matrix = np.zeros((len(ref_ids), len(cand_ids)))

    for i, ref_id in enumerate(ref_ids):
        ref = reference_stripes[ref_id]
        for j, cand in enumerate(candidate_info):
            # 方向角差异（权重0.3）
            angle_diff = abs(cand["angle"] - ref["angle"])
            # 质心距离（权重0.7，归一化）
            centroid_dist = distance.euclidean(cand["centroid"], ref["centroid"])
            # 归一化距离（假设最大可能距离为图像对角线的1/10）
            max_dist = np.sqrt(stripe.shape[0] ** 2 + stripe.shape[1] ** 2) / 10
            norm_dist = centroid_dist / max_dist if max_dist != 0 else 0
            # 总代价（越小越匹配）
            cost_matrix[i, j] = 0.3 * (angle_diff / 180) + 0.7 * norm_dist

    # 3. 匈牙利算法求解最优匹配
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # 4. 整理匹配结果
    matched_result = {}
    for r, c in zip(row_ind, col_ind):
        ref_id = ref_ids[r]
        cand = candidate_info[c]
        matched_result[ref_id] = cand["points"]
    return matched_result, cost_matrix, ref_ids, cand_ids


def visualize_matching_process(stripe_img, reference_stripes, candidate_info, cost_matrix, ref_ids, cand_ids):
    """可视化匹配过程"""
    vis_img = stripe_img.copy()

    # 绘制基准条纹（蓝色）
    for ref_id, ref in reference_stripes.items():
        ref_centroid = ref["centroid"].astype(int)
        cv2.circle(vis_img, (ref_centroid[0], ref_centroid[1]), 5, (255, 0, 0), -1)
        cv2.putText(vis_img, f"Ref {ref_id}", (ref_centroid[0] + 5, ref_centroid[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # 绘制候选条纹（绿色）
    for cand in candidate_info:
        cand_centroid = cand["centroid"].astype(int)
        cv2.circle(vis_img, (cand_centroid[0], cand_centroid[1]), 5, (0, 255, 0), -1)
        cv2.putText(vis_img, f"Cand {cand['id']}", (cand_centroid[0] + 5, cand_centroid[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 绘制最优匹配线（红色）
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    for r, c in zip(row_ind, col_ind):
        ref_id = ref_ids[r]
        cand = candidate_info[c]
        ref_centroid = reference_stripes[ref_id]["centroid"].astype(int)
        cand_centroid = cand["centroid"].astype(int)
        cv2.line(vis_img, (ref_centroid[0], ref_centroid[1]),
                 (cand_centroid[0], cand_centroid[1]), (0, 0, 255), 2)

    return vis_img


# ========== 第三部分：形变判断与结果可视化 ==========
def filter_deformed_stripes(matched_with_ref, reference_stripes, deform_threshold=3.0):
    """基于基准标号判断形变"""
    deformed_stripes = {}
    for ref_id in matched_with_ref.keys():
        if ref_id not in reference_stripes:
            continue
        current_points = matched_with_ref[ref_id]
        ref_points = reference_stripes[ref_id]["centerline"]

        # 插值使点数一致
        from scipy.interpolate import interp1d
        def resample_points(points, num=50):
            if len(points) < 2:
                return np.array([])
            x = points[:, 0]
            y = points[:, 1]
            t = np.linspace(0, 1, len(points))
            f_x = interp1d(t, x, kind='linear')
            f_y = interp1d(t, y, kind='linear')
            t_new = np.linspace(0, 1, num)
            return np.column_stack((f_x(t_new), f_y(t_new)))

        current_resampled = resample_points(current_points)
        ref_resampled = resample_points(ref_points)
        if len(current_resampled) == 0 or len(ref_resampled) == 0:
            continue

        # 计算偏移量
        offsets = np.linalg.norm(current_resampled - ref_resampled, axis=1)
        avg_offset = np.mean(offsets)
        if avg_offset > deform_threshold:
            deformed_stripes[ref_id] = current_points
            print(f"基准条纹 {ref_id}: 平均偏移 {avg_offset:.2f}px（形变）")
    return deformed_stripes


def visualize_final_result(stripe_img, matched_with_ref, deformed_stripes, reference_stripes):
    """可视化最终结果"""
    # 1. 绘制所有匹配的条纹（基准标号）
    vis_all = cv2.cvtColor(stripe_img, cv2.COLOR_BGR2RGB)
    for sid, points in matched_with_ref.items():
        color = (0, 255, 0) if sid not in deformed_stripes else (255, 0, 0)
        for (x, y) in points:
            cv2.circle(vis_all, (int(round(x)), int(round(y))), 2, color, -1)
        cv2.putText(vis_all, f"#{sid}",
                    (int(np.mean(points[:, 0])), int(np.mean(points[:, 1]))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 2. 绘制形变条纹与基准的对比
    vis_diff = vis_all.copy()
    for sid, points in deformed_stripes.items():
        ref_points = reference_stripes[sid]["centerline"]
        if len(ref_points) < 2:
            continue
        # 绘制基准条纹（灰色）
        for (x, y) in ref_points[:50]:
            cv2.circle(vis_diff, (int(x), int(y)), 1, (100, 100, 100), -1)
        # 绘制形变条纹（红色）
        for (x, y) in points[:50]:
            cv2.circle(vis_diff, (int(round(x)), int(round(y))), 1, (255, 0, 0), -1)

    return vis_all, vis_diff


# ========== 主流程执行 ==========
if __name__ == "__main__":
    # 1. 可视化亚像素中心提取结果
    subpixel_vis = visualize_subpixel_centers(stripe, all_centers)

    # 2. 初步聚类（获取候选条纹）
    try:
        matched_stripes, stripe_direction = match_non_axial_stripes(all_centers, num_calibrated_stripes)
    except Exception as e:
        print(f"聚类过程出错: {e}")
        exit(1)
    print(f"初步聚类得到 {len(matched_stripes)} 条候选条纹")

    # 可视化聚类结果
    cluster_vis = visualize_clusters(stripe, matched_stripes)

    # 3. 加载基准条纹数据
    reference_stripes = load_reference_stripes("reference_stripes.npz")
    print(f"加载到 {len(reference_stripes)} 条基准条纹")

    # 可视化基准条纹
    ref_vis = visualize_reference_stripes(stripe, reference_stripes)

    # 4. 与基准条纹匹配，得到基准标号
    candidate_info = [
        {
            "id": cand_id,
            "points": points,
            "centroid": np.mean(points, axis=0),
            "angle": np.degrees(fit_stripe_direction(points))
        }
        for cand_id, points in matched_stripes.items() if len(points) >= 5
    ]

    try:
        matched_with_ref, cost_matrix, ref_ids, cand_ids = match_with_reference(matched_stripes, reference_stripes)
    except Exception as e:
        print(f"匹配过程出错: {e}")
        exit(1)
    print(f"与基准匹配成功 {len(matched_with_ref)}/{len(reference_stripes)} 条条纹（标号对应基准）")

    # 5. 可视化匹配过程
    matching_vis = visualize_matching_process(stripe, reference_stripes, candidate_info, cost_matrix, ref_ids, cand_ids)
    cv2.imwrite("matching_process.png", matching_vis)
    print("匹配过程可视化已保存：matching_process.png")

    # 6. 筛选形变条纹
    deformed_stripes = filter_deformed_stripes(matched_with_ref, reference_stripes, deform_threshold=3.0)

    # 7. 可视化最终结果
    vis_all, vis_diff = visualize_final_result(stripe, matched_with_ref, deformed_stripes, reference_stripes)
    cv2.imwrite("matched_stripes_with_ref_ids.png", cv2.cvtColor(vis_all, cv2.COLOR_RGB2BGR))
    cv2.imwrite("deformation_comparison.png", cv2.cvtColor(vis_diff, cv2.COLOR_RGB2BGR))
    print("最终结果已保存：带基准标号的条纹和形变对比图")

    # 8. 显示所有可视化结果
    plt.figure(figsize=(20, 15))
    plt.subplot(321), plt.imshow(cv2.cvtColor(stripe, cv2.COLOR_BGR2RGB)), plt.title("原始图像")
    plt.subplot(322), plt.imshow(cv2.cvtColor(subpixel_vis, cv2.COLOR_BGR2RGB)), plt.title("亚像素中心提取结果")
    plt.subplot(323), plt.imshow(cv2.cvtColor(cluster_vis, cv2.COLOR_BGR2RGB)), plt.title("初步聚类结果")
    plt.subplot(324), plt.imshow(cv2.cvtColor(ref_vis, cv2.COLOR_BGR2RGB)), plt.title("基准条纹可视化")
    plt.subplot(325), plt.imshow(cv2.cvtColor(matching_vis, cv2.COLOR_BGR2RGB)), plt.title(
        "匹配过程（蓝：基准，绿：候选，红：匹配线）")
    plt.subplot(326), plt.imshow(vis_diff), plt.title("形变对比（灰：基准，红：形变）")
    plt.tight_layout()
    plt.show()

    # 9. 保存带基准标号的结果
    np.savez("matched_with_ref_ids.npz", **{str(k): v for k, v in matched_with_ref.items()})
    np.savez("deformed_with_ref_ids.npz", **{str(k): v for k, v in deformed_stripes.items()})
    print("带基准标号的匹配结果已保存")