import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv


# ========== 新增的匹配函数 ==========
def match_points_to_stripes(deform_points, base_reference, max_distance=50):
    """
    将形变点匹配到最近的基准条纹
    """
    point_stripe_mapping = {}  # {点坐标: 条纹序号}

    for point in deform_points:
        px, py = point
        min_distance = float('inf')
        best_stripe_id = None

        # 在所有基准条纹中找最近的中心线点
        for stripe_id, ref_data in base_reference.items():
            centerline = ref_data["centerline"]

            # 计算点到该条纹中心线的最短距离
            for cx, cy in centerline:
                distance = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)
                if distance < min_distance and distance < max_distance:
                    min_distance = distance
                    best_stripe_id = stripe_id

        if best_stripe_id is not None:
            point_stripe_mapping[point] = best_stripe_id

    return point_stripe_mapping


def visualize_matching_result(deform_img, point_mapping, base_reference):
    """可视化匹配结果"""
    vis_img = deform_img.copy()

    # 为每个条纹分配不同颜色
    colors = plt.cm.tab10(np.linspace(0, 1, len(base_reference)))

    for point, stripe_id in point_mapping.items():
        color = (colors[stripe_id % len(colors)][:3] * 255).astype(int)
        cv2.circle(vis_img, point, 3, color.tolist(), -1)
        cv2.putText(vis_img, str(stripe_id), (point[0] + 5, point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color.tolist(), 1)

    cv2.imwrite("deform_points_matching.png", vis_img)
    print("匹配结果已保存: deform_points_matching.png")
    return vis_img


# ========== 你原有的核心函数 ==========
def load_reference_stripes(reference_path="reference_stripes.npz"):
    """加载基准条纹数据"""
    try:
        ref_data = np.load(reference_path, allow_pickle=True)
    except FileNotFoundError:
        print(f"错误: 未找到基准条纹数据文件 {reference_path}")
        exit(1)

    reference = {}
    for key in ref_data.files:
        try:
            stripe_id = int(key.split("_")[1])
        except (IndexError, ValueError):
            print(f"警告: 无效的基准键名格式 {key}，已跳过")
            continue

        data = ref_data[key].item() if hasattr(ref_data[key], 'item') else ref_data[key]
        reference[stripe_id] = {
            "centerline": data["centerline"],
            "centroid": np.array(data["centroid"]),
            "angle": data["angle"]
        }
    return reference


def get_stripe_mask_from_img(img, hsv_ranges):
    """从图像提取条纹掩码"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for (lower, upper) in hsv_ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

    return mask


def align_images(base_img, deform_img):
    """通过ORB特征对齐基准图和形变图"""
    try:
        base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
        deform_gray = cv2.cvtColor(deform_img, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, patchSize=31)
        kp1, des1 = orb.detectAndCompute(base_gray, None)
        kp2, des2 = orb.detectAndCompute(deform_gray, None)

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)[:100]

        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        h, w = deform_img.shape[:2]
        aligned_base_img = cv2.warpPerspective(base_img, H, (w, h))
        return aligned_base_img

    except Exception as e:
        print(f"警告: 图像对齐失败 - {e}，将使用原始基准图")
        return base_img


def extract_deform_region(base_img_path, deform_img_path, hsv_ranges):
    """通过图像差分提取形变区域"""
    base_img = cv2.imread(base_img_path)
    deform_img = cv2.imread(deform_img_path)
    if base_img is None or deform_img is None:
        raise FileNotFoundError("无法读取基准图或形变图")

    aligned_base_img = align_images(base_img, deform_img)
    base_mask = get_stripe_mask_from_img(aligned_base_img, hsv_ranges)
    deform_mask = get_stripe_mask_from_img(deform_img, hsv_ranges)

    diff_mask = cv2.bitwise_xor(deform_mask, base_mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(diff_mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 50:
            diff_mask[labels == i] = 0

    diff_vis = cv2.bitwise_and(deform_img, deform_img, mask=diff_mask)
    cv2.imwrite("deform_region.png", diff_vis)
    print("形变区域可视化已保存：deform_region.png")

    return diff_mask, aligned_base_img, deform_img


# ========== 主流程 ==========
if __name__ == "__main__":
    # 1. 配置参数
    base_dir = os.path.join("stone-p", "stone-xingbian-naoguang75")
    base_img_path = os.path.join(base_dir, "image_20250630202712-line.jpg")
    deform_img_path = os.path.join(base_dir, "image_20250630202712.jpg")
    reference_path = "reference_stripes.npz"

    hsv_ranges = [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([180, 255, 255])),
        (np.array([40, 100, 50]), np.array([70, 255, 255]))
    ]

    # 2. 检查文件是否存在
    for path in [base_img_path, deform_img_path, reference_path]:
        if not os.path.exists(path):
            print(f"错误：文件不存在 -> {os.path.abspath(path)}")
            exit(1)

    # 3. 加载基准数据
    base_reference = load_reference_stripes(reference_path)
    print(f"加载到 {len(base_reference)} 条基准条纹")

    # 4. 提取形变区域
    diff_mask, aligned_base_img, deform_img = extract_deform_region(
        base_img_path, deform_img_path, hsv_ranges
    )

    # 5. 【新增】提取所有形变点并匹配到条纹序号
    print("\n=== 开始形变点匹配 ===")

    # 提取形变点坐标
    deform_points = []
    y_coords, x_coords = np.where(diff_mask == 255)
    for x, y in zip(x_coords, y_coords):
        deform_points.append((x, y))

    print(f"检测到 {len(deform_points)} 个形变点")

    # 匹配到基准条纹序号
    point_mapping = match_points_to_stripes(deform_points, base_reference, max_distance=30)

    # 统计每个条纹的形变点数量
    stripe_deform_count = {}
    for point, stripe_id in point_mapping.items():
        stripe_deform_count[stripe_id] = stripe_deform_count.get(stripe_id, 0) + 1

    print("\n各条纹形变点统计:")
    for stripe_id, count in sorted(stripe_deform_count.items()):
        print(f"条纹 {stripe_id}: {count} 个形变点")

    # 6. 可视化匹配结果
    matched_img = visualize_matching_result(deform_img, point_mapping, base_reference)

    # 7. 保存匹配结果到CSV
    with open("deform_points_matching.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["条纹标号", "形变点数量", "形变点坐标示例"])
        for stripe_id, count in sorted(stripe_deform_count.items()):
            # 取前3个点作为示例
            example_points = [point for point, sid in point_mapping.items() if sid == stripe_id][:3]
            writer.writerow([stripe_id, count, str(example_points)])

    print("匹配结果已保存: deform_points_matching.csv")

    # 8. 显示最终结果
    plt.figure(figsize=(15, 10))
    plt.subplot(231), plt.imshow(cv2.cvtColor(aligned_base_img, cv2.COLOR_BGR2RGB)), plt.title("对齐后的基准图")
    plt.subplot(232), plt.imshow(cv2.cvtColor(deform_img, cv2.COLOR_BGR2RGB)), plt.title("形变图")
    plt.subplot(233), plt.imshow(diff_mask, cmap='gray'), plt.title("形变区域掩码")
    plt.subplot(234), plt.imshow(cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB)), plt.title("形变点匹配结果")
    plt.tight_layout()
    plt.show()

    print("\n程序执行完成！")