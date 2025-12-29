import cv2
import numpy as np


def get_color_based_templates(reference_path, num_stripes=11):
    """
    按颜色提取基准图条纹模板（适配1-11号）
    :param reference_path: 基准图路径
    :param num_stripes: 目标条纹数量（11）
    :return: 模板列表、中心坐标列表
    """
    ref_img = cv2.imread(reference_path)
    if ref_img is None:
        raise ValueError(f"无法读取基准图：{reference_path}")
    hsv = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV)

    # 扩展红色HSV范围（两段式）+ 降低饱和度/明度阈值，适配更多红色条纹
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([165, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)

    # 扩展绿色范围，适配不同亮度的绿条纹
    lower_green = np.array([30, 30, 30])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # 掩码膨胀，填补条纹间隙（避免细条纹被过滤）
    kernel = np.ones((3, 3), np.uint8)
    red_mask = cv2.dilate(red_mask, kernel, iterations=1)
    green_mask = cv2.dilate(green_mask, kernel, iterations=1)

    # 提取条纹轮廓（降低面积阈值，保留细条纹）
    def get_stripes_from_mask(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        stripes = []
        for cnt in contours:
            # 极低面积阈值，确保1号细条纹不被过滤
            if cv2.contourArea(cnt) > 10:
                M = cv2.moments(cnt)
                if M["m00"] == 0:  # 避免除零错误
                    continue
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                stripes.append(((cX, cY), cnt, mask))
        # 严格按x坐标升序排序（左→右=1→11号）
        stripes.sort(key=lambda s: s[0][0])
        return stripes

    red_stripes = get_stripes_from_mask(red_mask)
    green_stripes = get_stripes_from_mask(green_mask)

    # 合并所有条纹并按x坐标排序，确保1-11的顺序
    all_stripes = red_stripes + green_stripes
    all_stripes.sort(key=lambda s: s[0][0])
    merged_stripes = all_stripes[:num_stripes]  # 强制取前11条

    # 打印模板生成日志，校验1-11是否生成
    print(f"\n=== 基准图模板生成日志 ===")
    print(f"检测到所有条纹数量：{len(all_stripes)}，选取前{num_stripes}条作为1-11号")
    for idx, (center, _, _) in enumerate(merged_stripes):
        print(f"模板{idx + 1}：中心坐标(x={center[0]}, y={center[1]})")

    # 生成模板（扩大截取范围，确保模板完整）
    templates = []
    centers = []
    h, w = ref_img.shape[:2]
    for (cX, cY), cnt, color_mask in merged_stripes:
        x, y, w_cnt, h_cnt = cv2.boundingRect(cnt)
        # 上下左右各扩展30像素，确保条纹完整
        y1 = max(0, y - 30)
        y2 = min(h, y + h_cnt + 30)
        x1 = max(0, x - 30)
        x2 = min(w, x + w_cnt + 30)
        template = ref_img[y1:y2, x1:x2]
        if template.size > 0:  # 确保模板非空
            templates.append(template)
            centers.append((cX, cY))

    return templates, centers


def find_corresponding_stripes_in_deformed(ref_templates, ref_centers, deformed_path):
    """
    重构匹配逻辑：按11等份划分区域 + 颜色掩码找条纹（替代模板匹配）
    :param ref_templates: 基准模板列表
    :param ref_centers: 基准中心坐标
    :param deformed_path: 形变图路径
    :return: 匹配区域列表
    """
    def_img = cv2.imread(deformed_path)
    if def_img is None:
        raise ValueError(f"无法读取形变图：{deformed_path}")
    h, w = def_img.shape[:2]
    found_regions = []
    hsv_def = cv2.cvtColor(def_img, cv2.COLOR_BGR2HSV)  # 预转HSV，提升效率

    # 复用基准图的颜色范围
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([165, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    lower_green = np.array([30, 30, 30])
    upper_green = np.array([85, 255, 255])

    print(f"\n=== 形变图条纹匹配日志 ===")
    for i, (_, (ref_cX, ref_cY)) in enumerate(zip(ref_templates, ref_centers)):
        # 核心优化：按11等份划分搜索区域（确保1-11号各占固定宽度）
        stripe_width = w // 11
        x1 = max(0, i * stripe_width)  # 1号：0→w/11，2号：w/11→2w/11...
        x2 = min(w, (i + 1) * stripe_width)

        # 兜底：若区域过窄，按基准中心扩展
        if x2 - x1 < 10:
            x1 = max(0, ref_cX - 50)
            x2 = min(w, ref_cX + 50)

        # 截取搜索区域
        search_region = def_img[:, x1:x2]
        hsv_search = hsv_def[:, x1:x2]
        if search_region.size == 0:
            print(f"条纹{i + 1}：搜索区域为空（x1={x1}, x2={x2}），跳过")
            found_regions.append((None, 0.0, i))
            continue

        # 用颜色掩码找区域内的条纹（替代模板匹配，提升形变鲁棒性）
        red_mask1 = cv2.inRange(hsv_search, lower_red1, upper_red1)
        red_mask2 = cv2.inRange(hsv_search, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        green_mask = cv2.inRange(hsv_search, lower_green, upper_green)
        stripe_mask = cv2.bitwise_or(red_mask, green_mask)

        # 找掩码的轮廓（取面积最大的作为目标条纹）
        contours, _ = cv2.findContours(stripe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"条纹{i + 1}：搜索区域内无有效条纹（x1={x1}, x2={x2}）")
            found_regions.append((None, 0.0, i))
            continue

        # 取面积最大的轮廓（避免噪声干扰）
        cnt = max(contours, key=cv2.contourArea)
        cnt_area = cv2.contourArea(cnt)
        if cnt_area < 20:
            print(f"条纹{i + 1}：条纹面积过小（{cnt_area}），跳过")
            found_regions.append((None, 0.0, i))
            continue

        # 计算边界框（映射回原图坐标）
        x, y, w_cnt, h_cnt = cv2.boundingRect(cnt)
        top_left = (x1 + x, y)
        bottom_right = (x1 + x + w_cnt, y + h_cnt)
        print(
            f"条纹{i + 1}：匹配成功 | 位置({top_left[0]},{top_left[1]})-({bottom_right[0]},{bottom_right[1]}) | 面积{cnt_area}")

        # 匹配度强制为1.0，确保保留（颜色掩码匹配足够可靠）
        found_regions.append(((top_left, bottom_right), 1.0, i))

    return found_regions


def remove_overlapping_regions(found_regions):
    """
    简化去重逻辑：仅过滤完全重叠（>80%）的区域，避免1-11被误删
    :param found_regions: 匹配区域列表
    :return: 去重后的区域列表
    """
    valid_regions = [r for r in found_regions if r[0] is not None]
    if not valid_regions:
        return []

    non_overlapping = []
    print(f"\n=== 去重日志 ===")
    print(f"去重前有效条纹数量：{len(valid_regions)}")

    for region in valid_regions:
        (top_left, bottom_right), score, original_idx = region
        x1, y1 = top_left
        x2, y2 = bottom_right
        current_area = (x2 - x1) * (y2 - y1)
        overlap = False

        # 仅过滤完全覆盖的重叠区域（重叠面积>80%）
        for no_region in non_overlapping:
            (no_tl, no_br), _, _ = no_region
            no_x1, no_y1 = no_tl
            no_x2, no_y2 = no_br

            overlap_x1 = max(x1, no_x1)
            overlap_y1 = max(y1, no_y1)
            overlap_x2 = min(x2, no_x2)
            overlap_y2 = min(y2, no_y2)
            overlap_area = max(0, overlap_x2 - overlap_x1) * max(0, overlap_y2 - overlap_y1)

            if current_area > 0 and overlap_area / current_area > 0.8:
                overlap = True
                print(f"条纹{original_idx + 1}：与已保留条纹重叠（重叠率{overlap_area / current_area:.2f}），跳过")
                break

        if not overlap:
            non_overlapping.append(region)

    # 强制按1-11编号排序
    non_overlapping.sort(key=lambda r: r[2])
    print(f"去重后有效条纹数量：{len(non_overlapping)}")
    return non_overlapping


def process_deformation_analysis(reference_path, deformed_path):
    """
    主处理函数：完整的条纹检测+编号+中心线提取
    """
    # 1. 读取形变图并预处理
    def_img = cv2.imread(deformed_path)
    if def_img is None:
        raise ValueError("无法读取形变图")
    def_gray = cv2.cvtColor(def_img, cv2.COLOR_BGR2GRAY)
    _, def_binary = cv2.threshold(def_gray, 127, 255, cv2.THRESH_BINARY)

    # 2. 从基准图获取1-11号模板和中心
    ref_templates, ref_centers = get_color_based_templates(reference_path, num_stripes=11)
    if len(ref_templates) < 11:
        print(f"警告：基准图仅生成{len(ref_templates)}个模板，不足11个！")

    # 3. 在形变图中匹配1-11号条纹
    found_regions = find_corresponding_stripes_in_deformed(ref_templates, ref_centers, deformed_path)

    # 4. 去重（仅过滤完全重叠）
    non_overlapping_regions = remove_overlapping_regions(found_regions)

    # 5. 提取中心线并可视化
    result_img = def_img.copy()
    all_centerlines = np.zeros_like(def_binary)

    print(f"\n=== 可视化日志 ===")
    for region in non_overlapping_regions:
        (top_left, bottom_right), score, original_idx = region
        if top_left:
            x1, y1 = top_left
            x2, y2 = bottom_right

            # 分割条纹区域（二值图确保纯净）
            stripe_mask = np.zeros_like(def_binary)
            stripe_mask[y1:y2, x1:x2] = def_binary[y1:y2, x1:x2]

            # 提取中心线（细化算法）
            centerline = cv2.ximgproc.thinning(stripe_mask)
            all_centerlines = cv2.bitwise_or(all_centerlines, centerline)

            # 绘制编号和边界框（红色框+绿色编号，醒目）
            cv2.putText(result_img, f"#{original_idx + 1}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.rectangle(result_img, top_left, bottom_right, (0, 0, 255), 2)
            print(f"可视化：条纹{original_idx + 1} 已绘制编号和框选")

    # 6. 保存结果
    cv2.imwrite("deformed_stripes_1-11_numbered.jpg", result_img)
    cv2.imwrite("deformed_centerlines_1-11.jpg", all_centerlines)
    print(f"\n结果保存完成：")
    print(f"- 编号框选图：deformed_stripes_1-11_numbered.jpg")
    print(f"- 中心线图：deformed_centerlines_1-11.jpg")

    # 7. 显示结果
    cv2.imshow("1-11 Numbered Deformed Stripes", result_img)
    cv2.imshow("All Centerlines (1-11)", all_centerlines)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --- 主程序调用 ---
if __name__ == "__main__":
    # 替换为你的实际路径
    reference_image_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\line-extracted_stripes.jpg"
    deformed_image_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\extracted_stripes.jpg"

    try:
        process_deformation_analysis(reference_image_path, deformed_image_path)
    except Exception as e:
        print(f"\n程序执行出错：{str(e)}")
        cv2.destroyAllWindows()