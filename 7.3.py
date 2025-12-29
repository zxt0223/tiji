import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv


# ========== 调试函数定义 ==========
def debug_stripe_detection(stripe_id, diff_mask, base_reference):
    """调试单个条纹的检测情况"""
    ref_data = base_reference[stripe_id]
    centerline = ref_data["centerline"].astype(int)
    centroid = np.array(ref_data["centroid"]).astype(int)
    h, w = diff_mask.shape

    # 检查中心线覆盖
    deform_points = []
    for (x, y) in centerline:
        if 0 <= x < w and 0 <= y < h and diff_mask[y, x] == 255:
            deform_points.append((x, y))

    # 检查ROI区域
    roi_size = 15
    roi = diff_mask[
          max(0, centroid[1] - roi_size):min(h, centroid[1] + roi_size),
          max(0, centroid[0] - roi_size):min(w, centroid[0] + roi_size)
          ]
    roi_area = np.sum(roi) // 255

    print(f"条纹{stripe_id}调试: 形变点数={len(deform_points)}/{len(centerline)}, "
          f"ROI面积={roi_area}, 质心位置={centroid}")

    # 可视化调试（可选）
    debug_img = np.zeros((h, w, 3), dtype=np.uint8)
    debug_img[diff_mask == 255] = [0, 255, 0]  # 形变区域绿色

    # 绘制中心线
    for i in range(len(centerline) - 1):
        (x1, y1) = centerline[i]
        (x2, y2) = centerline[i + 1]
        if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
            cv2.line(debug_img, (x1, y1), (x2, y2), (255, 0, 0), 1)  # 基准中心线蓝色

    # 绘制形变点
    for (x, y) in deform_points:
        cv2.circle(debug_img, (x, y), 2, (0, 0, 255), -1)  # 形变点红色

    # 绘制质心和ROI区域
    cv2.circle(debug_img, (centroid[0], centroid[1]), 3, (255, 255, 0), -1)  # 质心青色
    cv2.rectangle(debug_img,
                  (centroid[0] - roi_size, centroid[1] - roi_size),
                  (centroid[0] + roi_size, centroid[1] + roi_size),
                  (255, 255, 255), 1)  # ROI区域白色框

    cv2.imwrite(f"debug_stripe_{stripe_id}.png", debug_img)
    print(f"  调试图像已保存: debug_stripe_{stripe_id}.png")

    return len(deform_points), roi_area

# ========== 核心工具函数 ==========
def load_reference_stripes(reference_path="reference_stripes.npz"):
    """加载基准条纹数据（支持"stripe_1"格式的键名）"""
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
    """从图像提取条纹掩码（支持动态阈值调整）"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    # 提取所有指定颜色范围的条纹
    for (lower, upper) in hsv_ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

    # 形态学优化：填充缝隙，去除噪点（自适应核大小）
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

    return mask


def get_stripe_mask(img_path, hsv_ranges):
    """从图像路径提取条纹掩码"""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {img_path}")
    return get_stripe_mask_from_img(img, hsv_ranges), img


def align_images(base_img, deform_img):
    """通过ORB特征对齐基准图和形变图（消除拍摄偏移）"""
    try:
        # 转换为灰度图以提高特征匹配效率
        base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
        deform_gray = cv2.cvtColor(deform_img, cv2.COLOR_BGR2GRAY)

        # 初始化ORB特征检测器
        orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, patchSize=31)
        kp1, des1 = orb.detectAndCompute(base_gray, None)
        kp2, des2 = orb.detectAndCompute(deform_gray, None)

        # 匹配特征点（筛选优质匹配）
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)[:100]  # 取前100个最匹配的点

        # 计算单应性矩阵（RANSAC算法剔除异常值）
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        # 对基准图应用单应性矩阵，使其与形变图对齐
        h, w = deform_img.shape[:2]
        aligned_base_img = cv2.warpPerspective(base_img, H, (w, h))
        return aligned_base_img

    except Exception as e:
        print(f"警告: 图像对齐失败 - {e}，将使用原始基准图进行差分（可能导致轻微误判）")
        return base_img


def extract_deform_region(base_img_path, deform_img_path, hsv_ranges):
    """通过图像差分提取形变区域（含对齐步骤）"""
    # 读取原始图像
    base_img = cv2.imread(base_img_path)
    deform_img = cv2.imread(deform_img_path)
    if base_img is None or deform_img is None:
        raise FileNotFoundError("无法读取基准图或形变图")

    # 1. 对齐基准图和形变图
    aligned_base_img = align_images(base_img, deform_img)

    # 2. 提取对齐后的基准图掩码和形变图掩码
    base_mask = get_stripe_mask_from_img(aligned_base_img, hsv_ranges)
    deform_mask = get_stripe_mask_from_img(deform_img, hsv_ranges)

    # 3. 计算掩码差分（保留形变区域）
    diff_mask = cv2.bitwise_xor(deform_mask, base_mask)
    # 过滤小噪声（面积小于50的连通区域）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(diff_mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 50:
            diff_mask[labels == i] = 0

    # 4. 可视化差分区域
    diff_vis = cv2.bitwise_and(deform_img, deform_img, mask=diff_mask)
    cv2.imwrite("deform_region.png", diff_vis)
    print("形变区域可视化已保存：deform_region.png")

    return diff_mask, aligned_base_img, deform_img


def match_deform_to_base_optimized(diff_mask, base_reference,
                                   coverage_threshold=0.02,  # 大幅降低覆盖率阈值
                                   min_deform_points=3,  # 降低最小点数
                                   distance_threshold=20,  # 扩大检测范围
                                   area_threshold=5):  # 添加面积阈值
    deform_stripe_ids = []
    h, w = diff_mask.shape

    for stripe_id, ref_data in base_reference.items():
        centerline = ref_data["centerline"].astype(int)
        centroid = np.array(ref_data["centroid"]).astype(int)

        # 1. 统计中心线在差分区域内的点数
        deform_point_count = 0
        total_point_count = len(centerline)
        for (x, y) in centerline:
            if 0 <= x < w and 0 <= y < h and diff_mask[y, x] == 255:
                deform_point_count += 1

        # 2. ROI区域面积检测
        roi = diff_mask[
              max(0, centroid[1] - distance_threshold):min(h, centroid[1] + distance_threshold),
              max(0, centroid[0] - distance_threshold):min(w, centroid[0] + distance_threshold)
              ]
        roi_area = np.sum(roi) // 255

        # 3. 宽松的判断条件（满足任一条件即可）
        condition1 = (total_point_count > 0 and
                      deform_point_count / total_point_count >= coverage_threshold and
                      deform_point_count >= min_deform_points)

        condition2 = roi_area >= area_threshold

        # 调试输出
        if stripe_id in [5, 6, 7]:
            print(
                f"条纹{stripe_id}: 条件1={condition1}({deform_point_count}/{total_point_count}={deform_point_count / total_point_count:.3f}), "
                f"条件2={condition2}(面积={roi_area})")

        if condition1 or condition2:
            deform_stripe_ids.append(stripe_id)

    return sorted(deform_stripe_ids)

def match_deform_to_base(diff_mask, base_reference, coverage_threshold=0.05, min_deform_points=3, distance_threshold=10):
    """优化：双条件判断形变（覆盖面积+质心附近差异）"""
    # 6. 关联形变条纹与基准标号（使用优化版本）
    deform_stripe_ids = match_deform_to_base_optimized(
        diff_mask, base_reference,
        coverage_threshold=0.02,  # 2%覆盖率
        min_deform_points=3,  # 最少3个形变点
        distance_threshold=20,  # 扩大检测范围
        area_threshold=5  # 最小面积5像素
    )
    h, w = diff_mask.shape

    for stripe_id, ref_data in base_reference.items():
        centerline = ref_data["centerline"].astype(int)
        centroid = np.array(ref_data["centroid"]).astype(int)

        # 1. 统计中心线在差分区域内的点数
        deform_point_count = 0
        total_point_count = len(centerline)
        for (x, y) in centerline:
            if 0 <= x < w and 0 <= y < h and diff_mask[y, x] == 255:
                deform_point_count += 1

        # 2. 判断是否形变（双条件）
        is_deform = False
        # 条件1：覆盖面积达标且形变点数≥最小阈值
        if total_point_count > 0:
            coverage = deform_point_count / total_point_count
            if coverage >= coverage_threshold and deform_point_count >= min_deform_points:
                is_deform = True
        # 条件2：质心附近有明显差异（应对中心线断裂）
        if not is_deform:
            roi = diff_mask[
                max(0, centroid[1]-distance_threshold):min(h, centroid[1]+distance_threshold),
                max(0, centroid[0]-distance_threshold):min(w, centroid[0]+distance_threshold)
            ]
            if np.sum(roi) > 50:  # 阈值可调整（避免少量噪声）
                is_deform = True

        if is_deform:
            deform_stripe_ids.append(stripe_id)

    print(f"检测到形变的条纹标号：{sorted(deform_stripe_ids)}")
    return sorted(deform_stripe_ids)


def draw_deform_labels(deform_img, base_reference, deform_stripe_ids):
    """在形变图上标注形变条纹（醒目颜色+量化信息）"""
    vis_img = deform_img.copy()
    for stripe_id in deform_stripe_ids:
        ref_data = base_reference[stripe_id]
        centroid = ref_data["centroid"].astype(int)
        centerline = ref_data["centerline"].astype(int)

        # 1. 绘制基准条纹中心线（蓝色虚线，抗锯齿）
        for i in range(len(centerline)-1):
            (x1, y1) = centerline[i]
            (x2, y2) = centerline[i+1]
            if 0 <= x1 < vis_img.shape[1] and 0 <= y1 < vis_img.shape[0] and 0 <= x2 < vis_img.shape[1] and 0 <= y2 < vis_img.shape[0]:
                cv2.line(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 1, cv2.LINE_AA)

        # 2. 绘制条纹标号（红色加粗，带背景框）
        label_text = f"Stripe #{stripe_id}"
        text_pos = (centroid[0] + 10, centroid[1] - 10)
        # 绘制背景框
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(vis_img, (text_pos[0]-2, text_pos[1]-text_h-2), (text_pos[0]+text_w+2, text_pos[1]+2), (0, 0, 0), -1)
        # 绘制文字
        cv2.putText(vis_img, label_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        # 3. 绘制质心（红色圆点，标注坐标）
        cv2.circle(vis_img, (centroid[0], centroid[1]), 4, (0, 0, 255), -1)
        cv2.putText(vis_img, f"({centroid[0]},{centroid[1]})", (centroid[0] + 10, centroid[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite("deform_stripes_with_labels.png", vis_img)
    print("带标号的形变条纹已保存：deform_stripes_with_labels.png")
    return vis_img


def save_deform_quantization(deform_stripe_ids, base_reference, diff_mask):
    """保存形变量化结果（形变程度、面积等）到CSV"""
    with open("deform_quantization.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["条纹标号", "总点数", "形变点数", "形变程度(%)", "形变区域面积(像素)", "质心坐标"])
        h, w = diff_mask.shape

        for stripe_id in deform_stripe_ids:
            ref_data = base_reference[stripe_id]
            centerline = ref_data["centerline"].astype(int)
            centroid = np.array(ref_data["centroid"]).astype(int)

            # 计算量化指标
            total_points = len(centerline)
            deform_points = sum(1 for (x, y) in centerline if 0 <= x < w and 0 <= y < h and diff_mask[y, x] == 255)
            deform_ratio = (deform_points / total_points) * 100 if total_points > 0 else 0

            # 计算形变区域面积（质心附近20x20 ROI）
            roi = diff_mask[
                max(0, centroid[1]-20):min(h, centroid[1]+20),
                max(0, centroid[0]-20):min(w, centroid[0]+20)
            ]
            deform_area = np.sum(roi) // 255

            # 保存数据
            writer.writerow([
                stripe_id, total_points, deform_points, round(deform_ratio, 2),
                deform_area, f"({centroid[0]},{centroid[1]})"
            ])

    print("形变量化结果已保存：deform_quantization.csv")


# ========== 主流程 ==========
if __name__ == "__main__":
    # 1. 配置参数（支持相对路径/绝对路径）
    base_dir = os.path.join("stone-p", "stone-xingbian-naoguang75")
    base_img_path = os.path.join(base_dir, "image_20250630202712-line.jpg")  # 基准图（无骨料）
    deform_img_path = os.path.join(base_dir, "image_20250630202712.jpg")  # 形变图（有骨料）
    reference_path = "reference_stripes.npz"  # 基准条纹数据

    # HSV颜色范围（可根据实际条纹颜色微调）
    hsv_ranges = [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),    # 红色条纹1
        (np.array([170, 120, 70]), np.array([180, 255, 255])),  # 红色条纹2
        (np.array([40, 100, 50]), np.array([70, 255, 255]))     # 绿色条纹
    ]

    # 2. 检查文件是否存在
    for path in [base_img_path, deform_img_path, reference_path]:
        if not os.path.exists(path):
            print(f"错误：文件不存在 -> {os.path.abspath(path)}")
            exit(1)

    # 3. 加载基准数据
    base_reference = load_reference_stripes(reference_path)
    print(f"加载到 {len(base_reference)} 条基准条纹")

    # 4. 提取形变区域（含图像对齐）
    diff_mask, aligned_base_img, deform_img = extract_deform_region(
        base_img_path, deform_img_path, hsv_ranges
    )
    print("=== 调试567条纹情况 ===")
    for stripe_id in [5, 6, 7]:debug_stripe_detection(stripe_id, diff_mask, base_reference)

    # 5. 关联形变条纹与基准标号
    deform_stripe_ids = match_deform_to_base(
        diff_mask, base_reference,
        coverage_threshold=0.1,    # 形变覆盖面积阈值（10%）
        min_deform_points=5,       # 最小形变点数阈值
        distance_threshold=10      # 质心附近检测范围
    )

    # 6. 可视化标注结果
    labeled_img = draw_deform_labels(deform_img, base_reference, deform_stripe_ids)

    # 7. 保存形变量化结果
    if deform_stripe_ids:
        save_deform_quantization(deform_stripe_ids, base_reference, diff_mask)
    else:
        print("未检测到形变条纹，跳过量化结果保存")

    # 8. 显示最终结果（多窗口对比）
    plt.figure(figsize=(20, 15))
    plt.subplot(221), plt.imshow(cv2.cvtColor(aligned_base_img, cv2.COLOR_BGR2RGB)), plt.title("对齐后的基准图")
    plt.subplot(222), plt.imshow(cv2.cvtColor(deform_img, cv2.COLOR_BGR2RGB)), plt.title("形变图（有骨料）")
    plt.subplot(223), plt.imshow(cv2.cvtColor(cv2.imread("deform_region.png"), cv2.COLOR_BGR2RGB)), plt.title("形变区域")
    plt.subplot(224), plt.imshow(cv2.cvtColor(labeled_img, cv2.COLOR_BGR2RGB)), plt.title("形变条纹及标号（含量化信息）")
    plt.tight_layout()
    plt.show()

    print("\n程序执行完成！生成文件：")
    print("1. deform_region.png - 形变区域可视化")
    print("2. deform_stripes_with_labels.png - 带标号的形变条纹")
    print("3. deform_quantization.csv - 形变量化分析结果（若检测到形变）")