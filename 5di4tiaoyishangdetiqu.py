import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import csv
#这个是提取全部11条的代码
# --------------------- 参数设置 ---------------------
stripe_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/light-b/baoguang50 (2).jpg"
ACTUAL_STRIPE_SPACING = 56  # 手动测量的实际条纹间距（像素）

# HSV 阈值（根据条纹颜色调整，若为近红外可降低S/V下限）
lower_red1 = np.array([0, 80, 50])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 80, 50])
upper_red2 = np.array([180, 255, 255])
lower_green = np.array([40, 80, 50])
upper_green = np.array([70, 255, 255])

# --------------------- 读取图像 ---------------------
img = cv2.imread(stripe_path)
if img is None:
    raise FileNotFoundError(f"未找到图像文件: {stripe_path}")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
height, width = img.shape[:2]


# --------------------- 函数定义 ---------------------
def click_points_and_get_roi(image, prompt_message):
    """手动点选4个点构成ROI区域（增加ROI预览）"""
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
            cv2.imshow("ROI选择", clone)

    cv2.namedWindow("ROI选择")
    cv2.setMouseCallback("ROI选择", click)
    print(prompt_message)
    cv2.imshow("ROI选择", clone)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    if len(pts) != 4:
        raise ValueError("必须点选4个点构成四边形ROI")

    # 制作掩膜并预览
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    pts_np = np.array(pts, dtype=np.int32)
    cv2.fillPoly(mask, [pts_np], 255)
    cv2.imshow("ROI掩膜预览", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    return mask, pts_np


def extract_stripe_center_line(img, hsv_img, gray_img, mask):
    """提取光条纹中心线方程（增加散点过滤）"""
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
        centers = np.array(centers)
        # 动态过滤首尾5%的散点（适配短条纹）
        if len(centers) > 20:
            filter_num = int(len(centers) * 0.05)
            centers = centers[filter_num:-filter_num]
        return centers

    centers = subpixel_centers(skeleton, roi_gray)
    if len(centers) == 0:
        raise ValueError("未在 ROI 中提取到有效中心点，请重新框选更准确的区域")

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
all_stripes = []

# 提取第一条光条纹
print("请为第一条光条纹框选ROI区域（点击4个点，确保覆盖整条条纹）")
mask1, _ = click_points_and_get_roi(img, "框选第一条光条纹区域")
k1, b1, centers1, roi_img1 = extract_stripe_center_line(img, hsv, gray, mask1)
all_stripes.append((1, k1, b1, "-", centers1, roi_img1))
print(f"第一条光条纹中心线方程: y = {k1:.4f}x + {b1:.4f}")

# 提取第二条光条纹
print("请为第二条光条纹框选ROI区域（点击4个点）")
mask2, _ = click_points_and_get_roi(img, "框选第二条光条纹区域")
k2, b2, centers2, roi_img2 = extract_stripe_center_line(img, hsv, gray, mask2)
all_stripes.append((2, k2, b2, round(calculate_parallel_line_distance((k1+k2)/2, b1, b2), 4), centers2, roi_img2))
print(f"第二条光条纹中心线方程: y = {k2:.4f}x + {b2:.4f}")

# 提取后续条纹（第3-11条，共9条）
print(f"开始批量提取后续条纹（实际间距{ACTUAL_STRIPE_SPACING}像素）...")
prev_mask = mask2
prev_k = k2
prev_b = b2

# 确定平移方向（基于前两条的中点y坐标）
mid_x = width / 2
y1_mid = k1 * mid_x + b1
y2_mid = k2 * mid_x + b2
translation_direction = -1 if y2_mid < y1_mid else 1  # 向上平移为-1，向下为1

for stripe_num in range(3, 12):
    print(f"提取第{stripe_num}条光条纹...")
    # 沿条纹法线方向平移固定间距（避免斜率修正误差）
    # 计算条纹的法线方向单位向量
    normal_slope = -1 / prev_k if abs(prev_k) > 1e-6 else 0  # 处理垂直条纹
    dx = ACTUAL_STRIPE_SPACING / np.sqrt(1 + normal_slope**2)
    dy = normal_slope * dx
    translation_vector = [dx * translation_direction, dy * translation_direction]
    current_mask = create_translated_mask(prev_mask, translation_vector)

    # 提取当前条纹
    current_k, current_b, current_centers, current_roi = extract_stripe_center_line(img, hsv, gray, current_mask)
    # 计算与前一条的实际距离（验证是否匹配56像素）
    current_distance = calculate_parallel_line_distance((prev_k + current_k) / 2, prev_b, current_b)
    all_stripes.append((stripe_num, current_k, current_b, round(current_distance, 4), current_centers, current_roi))
    print(f"第{stripe_num}条光条纹中心线方程: y = {current_k:.4f}x + {current_b:.4f}")
    print(f"与前一条的实际距离: {current_distance:.2f} 像素（目标56像素）")

    # 更新前一条参数
    prev_mask = current_mask
    prev_k = current_k
    prev_b = current_b

# --------------------- 可视化 ---------------------------
fig, axes = plt.subplots(4, 3, figsize=(18, 20))
axes = axes.flatten()
x_line = np.linspace(0, width, 100)

# 绘制每条条纹的ROI和中心线
for i, (num, k, b, dist, centers, roi) in enumerate(all_stripes):
    axes[i].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    axes[i].scatter(centers[:, 0], centers[:, 1], c='cyan', s=3, label='亚像素中心')
    y_line = k * x_line + b
    axes[i].plot(x_line, y_line, 'r', linewidth=2, label=f'Stripe {num}\ny={k:.3f}x+{b:.3f}')
    axes[i].set_title(f"Stripe {num}\nDistance from prev: {dist}px")
    axes[i].legend(fontsize=8)

# 所有条纹叠加显示
axes[-1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
for num, k, b, _, _, _ in all_stripes:
    y_line = k * x_line + b
    axes[-1].plot(x_line, y_line, linewidth=2, label=f'Stripe {num}')
axes[-1].set_title("All Stripes Overview")
axes[-1].legend(fontsize=8, loc='upper right')

plt.tight_layout()
plt.savefig("all_stripes_fit_corrected.png", dpi=300, bbox_inches='tight')
plt.show()

# --------------------- 保存结果 ---------------------------
with open("all_stripes_equations_corrected.csv", "w", newline="", encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["Stripe_Num", "Slope_k", "Intercept_b", "Distance_From_Previous_px"])
    for stripe in all_stripes:
        num, k, b, dist, _, _ = stripe
        writer.writerow([num, round(k, 4), round(b, 4), dist])

print("所有条纹方程已保存：all_stripes_equations_corrected.csv")
print("可视化结果已保存：all_stripes_fit_corrected.png")
print("处理完成！")