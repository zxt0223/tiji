import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import csv
#手动提取前 3 条条纹的中心线，并计算条纹间距。
# --------------------- 参数设置 ---------------------
stripe_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/light-b/baoguang50 (2).jpg"

# HSV 阈值
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])
lower_green = np.array([40, 100, 50])
upper_green = np.array([70, 255, 255])

# --------------------- 读取图像 ---------------------
img = cv2.imread(stripe_path)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
height, width = img.shape[:2]


# --------------------- 函数定义 ---------------------
def click_points_and_get_roi(image, prompt_message):
    """手动点选4个点构成ROI区域"""
    clone = image.copy()
    pts = []

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            cv2.circle(clone, (x, y), 3, (0, 0, 255), -1)
            if len(pts) > 1:
                cv2.line(clone, pts[-2], pts[-1], (0, 255, 0), 1)
            if len(pts) == 4:
                cv2.line(clone, pts[-1], pts[0], (0, 255, 0), 1)
            cv2.imshow("image", clone)

    cv2.namedWindow("image")
    cv2.setMouseCallback("image", click)
    print(prompt_message)
    cv2.imshow("image", clone)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(pts) != 4:
        raise ValueError("必须点选4个点构成四边形ROI")

    # 制作掩膜
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    pts_np = np.array(pts, dtype=np.int32)
    cv2.fillPoly(mask, [pts_np], 255)

    return mask, pts_np


def extract_stripe_center_line(img, hsv_img, gray_img, mask):
    """提取光条纹中心线方程"""
    # 提取ROI区域
    roi_img = cv2.bitwise_and(img, img, mask=mask)
    roi_gray = cv2.bitwise_and(gray_img, gray_img, mask=mask)
    roi_hsv = cv2.bitwise_and(hsv_img, hsv_img, mask=mask)

    # 提取颜色掩码（只在 ROI 内）
    mask_red1 = cv2.inRange(roi_hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(roi_hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    mask_green = cv2.inRange(roi_hsv, lower_green, upper_green)
    mask_all = cv2.bitwise_or(mask_red, mask_green)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask_all, cv2.MORPH_OPEN, kernel, iterations=2)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 骨架 + 亚像素中心
    skeleton = cv2.ximgproc.thinning(mask_clean)

    def subpixel_centers(skeleton, gray_img):
        centers = []
        yy, xx = np.where(skeleton == 255)
        h, w = gray_img.shape
        for x, y in zip(xx, yy):
            win_size = 5
            x0 = max(0, x - win_size // 2)
            x1 = min(w, x + win_size // 2 + 1)
            y0 = max(0, y - win_size // 2)
            y1 = min(h, y + win_size // 2 + 1)
            window = gray_img[y0:y1, x0:x1]
            if window.size == 0:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            total = np.sum(window)
            if total == 0:
                continue
            cx = np.sum(X * window) / total
            cy = np.sum(Y * window) / total
            centers.append([cx, cy])
        return np.array(centers)

    centers = subpixel_centers(skeleton, roi_gray)
    if len(centers) == 0:
        raise ValueError("未在 ROI 中提取到中心点，请重新框选更准确的区域")

    # 拟合直线方程
    X = centers[:, 0].reshape(-1, 1)
    Y = centers[:, 1]
    model = LinearRegression().fit(X, Y)
    k = model.coef_[0]
    b = model.intercept_

    return k, b, centers, roi_img


def calculate_parallel_line_distance(k, b1, b2):
    """计算两条平行直线之间的垂直距离"""
    return abs(b2 - b1) / np.sqrt(1 + k ** 2)


def create_translated_mask(original_mask, translation_vector):
    """创建平移后的掩膜"""
    M = np.float32([[1, 0, translation_vector[0]],
                    [0, 1, translation_vector[1]]])
    translated_mask = cv2.warpAffine(original_mask, M, (original_mask.shape[1], original_mask.shape[0]))
    return translated_mask


# --------------------- 主程序 ---------------------

# 提取第一条光条纹
print("请为第一条光条纹框选ROI区域（点击4个点）")
mask1, pts1 = click_points_and_get_roi(img, "框选第一条光条纹区域")
k1, b1, centers1, roi_img1 = extract_stripe_center_line(img, hsv, gray, mask1)
print(f"第一条光条纹中心线方程: y = {k1:.4f}x + {b1:.4f}")

# 提取第二条光条纹
print("请为第二条光条纹框选ROI区域（点击4个点）")
mask2, pts2 = click_points_and_get_roi(img, "框选第二条光条纹区域")
k2, b2, centers2, roi_img2 = extract_stripe_center_line(img, hsv, gray, mask2)
print(f"第二条光条纹中心线方程: y = {k2:.4f}x + {b2:.4f}")

# 计算第一条和第二条之间的距离
k_avg = (k1 + k2) / 2
distance_12 = calculate_parallel_line_distance(k_avg, b1, b2)
print(f"第一条和第二条光条纹之间的垂直距离: {distance_12:.2f} 像素")

# 分析条纹位置关系，确定平移方向
mid_x = width / 2
y1_at_mid = k1 * mid_x + b1
y2_at_mid = k2 * mid_x + b2

print(f"在图像中点 x={mid_x:.0f} 处：")
print(f"  第一条条纹 y = {y1_at_mid:.1f}")
print(f"  第二条条纹 y = {y2_at_mid:.1f}")

# 确定平移方向
if y1_at_mid < y2_at_mid:
    print("条纹排列：第1条在上方，第2条在下方")
    # 第3条应该在更下方（从第2条向下平移）
    translation_direction = 1  # 向下平移（y坐标增加）
    expected_y3_at_mid = y2_at_mid + distance_12 * np.sqrt(1 + k_avg ** 2)
else:
    print("条纹排列：第1条在下方，第2条在上方")
    # 第3条应该在更上方（从第2条向上平移）
    translation_direction = -1  # 向上平移（y坐标减少）
    expected_y3_at_mid = y2_at_mid - distance_12 * np.sqrt(1 + k_avg ** 2)

print(f"平移方向: {'向下' if translation_direction == 1 else '向上'}")
print(f"预期第3条在图像中点的y坐标: {expected_y3_at_mid:.1f}")

# 计算平移向量
dy = distance_12 * np.sqrt(1 + k_avg ** 2) * translation_direction
translation_vector = [0, dy]

print(f"平移距离: {abs(dy):.1f} 像素")
print(f"平移向量: [0, {dy:.1f}]")

# 创建第三条条纹的ROI（平移第二条的ROI）
mask3 = create_translated_mask(mask2, translation_vector)

# 提取第三条光条纹
k3, b3, centers3, roi_img3 = extract_stripe_center_line(img, hsv, gray, mask3)
print(f"第三条光条纹中心线方程: y = {k3:.4f}x + {b3:.4f}")

# 验证距离
distance_23 = calculate_parallel_line_distance((k2 + k3) / 2, b2, b3)
distance_13 = calculate_parallel_line_distance((k1 + k3) / 2, b1, b3)
print(f"第二条和第三条光条纹之间的垂直距离: {distance_23:.2f} 像素")
print(f"第一条和第三条光条纹之间的垂直距离: {distance_13:.2f} 像素")

# 检查结果是否合理
if distance_13 < distance_12 * 0.5:  # 如果第1条和第3条距离太小
    print("警告：第1条和第3条距离过小，可能平移方向错误！")
    print("尝试反向平移...")

    # 反向平移
    translation_vector_reverse = [0, -dy * 2]  # 反向且双倍距离
    mask3_reverse = create_translated_mask(mask2, translation_vector_reverse)

    try:
        k3_reverse, b3_reverse, centers3_reverse, roi_img3_reverse = extract_stripe_center_line(img, hsv, gray,
                                                                                                mask3_reverse)
        distance_23_reverse = calculate_parallel_line_distance((k2 + k3_reverse) / 2, b2, b3_reverse)
        distance_13_reverse = calculate_parallel_line_distance((k1 + k3_reverse) / 2, b1, b3_reverse)

        print(f"反向平移的第三条条纹方程: y = {k3_reverse:.4f}x + {b3_reverse:.4f}")
        print(f"反向平移的距离: 2-3: {distance_23_reverse:.2f}px, 1-3: {distance_13_reverse:.2f}px")

        # 选择更好的结果
        if distance_23_reverse > distance_12 * 0.5 and distance_13_reverse > distance_12 * 1.5:
            print("使用反向平移的结果")
            k3, b3, centers3, roi_img3 = k3_reverse, b3_reverse, centers3_reverse, roi_img3_reverse
            distance_23, distance_13 = distance_23_reverse, distance_13_reverse
    except Exception as e:
        print(f"反向平移失败: {e}")

# --------------------- 可视化 ---------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 第一条光条纹
axes[0, 0].imshow(cv2.cvtColor(roi_img1, cv2.COLOR_BGR2RGB))
axes[0, 0].scatter(centers1[:, 0], centers1[:, 1], c='cyan', s=3, label='Subpixel Centers')
x_line = np.linspace(0, width, 100)
y_line1 = k1 * x_line + b1
axes[0, 0].plot(x_line, y_line1, 'r', linewidth=2, label=f'Stripe 1: y={k1:.3f}x+{b1:.3f}')
axes[0, 0].legend()
axes[0, 0].set_title("First Stripe")

# 第二条光条纹
axes[0, 1].imshow(cv2.cvtColor(roi_img2, cv2.COLOR_BGR2RGB))
axes[0, 1].scatter(centers2[:, 0], centers2[:, 1], c='cyan', s=3, label='Subpixel Centers')
y_line2 = k2 * x_line + b2
axes[0, 1].plot(x_line, y_line2, 'g', linewidth=2, label=f'Stripe 2: y={k2:.3f}x+{b2:.3f}')
axes[0, 1].legend()
axes[0, 1].set_title("Second Stripe")

# 第三条光条纹
axes[1, 0].imshow(cv2.cvtColor(roi_img3, cv2.COLOR_BGR2RGB))
axes[1, 0].scatter(centers3[:, 0], centers3[:, 1], c='cyan', s=3, label='Subpixel Centers')
y_line3 = k3 * x_line + b3
axes[1, 0].plot(x_line, y_line3, 'b', linewidth=2, label=f'Stripe 3: y={k3:.3f}x+{b3:.3f}')
axes[1, 0].legend()
axes[1, 0].set_title("Third Stripe (Auto-translated)")

# 三条光条纹叠加显示
axes[1, 1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[1, 1].plot(x_line, y_line1, 'r', linewidth=3, label=f'Stripe 1: y={k1:.3f}x+{b1:.3f}')
axes[1, 1].plot(x_line, y_line2, 'g', linewidth=3, label=f'Stripe 2: y={k2:.3f}x+{b2:.3f}')
axes[1, 1].plot(x_line, y_line3, 'b', linewidth=3, label=f'Stripe 3: y={k3:.3f}x+{b3:.3f}')
axes[1, 1].legend()
axes[1, 1].set_title(f"All Three Stripes\nDistances: 1-2: {distance_12:.1f}px, 2-3: {distance_23:.1f}px")

plt.tight_layout()
plt.savefig("three_stripes_fit_corrected.png", dpi=300, bbox_inches='tight')
plt.show()

# --------------------- 保存结果 ---------------------------
with open("three_stripes_equations_corrected.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Stripe", "k", "b", "Distance from previous (px)"])
    writer.writerow(["Stripe 1", round(k1, 4), round(b1, 4), "-"])
    writer.writerow(["Stripe 2", round(k2, 4), round(b2, 4), round(distance_12, 4)])
    writer.writerow(["Stripe 3", round(k3, 4), round(b3, 4), round(distance_23, 4)])

print("修正后的三条光条纹方程已保存：three_stripes_equations_corrected.csv")
print("处理完成！")