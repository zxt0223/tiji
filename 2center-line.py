import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv

#色域分割与合并，已经提取出所有条纹的中心点但是没有分类
# ------------ 参数设置（根据实际图片调整）------------
# 图像路径（替换为你的原图和条纹图路径）
original_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/light-b/baoguang50 (1).jpg"  # 无条纹的原图（棋盘格）
stripe_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/light-b/baoguang50 (2).jpg"    # 投射条纹后的图
# 1. 红色HSV阈值（分两段，因为红色在HSV中跨0度）
lower_red1 = np.array([0, 120, 70])  # 低红（0-10度）
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])  # 高红（170-180度）
upper_red2 = np.array([180, 255, 255])

# 2. 绿色HSV阈值（绿色在HSV中集中在40-70度左右）
lower_green = np.array([40, 100, 50])  # 低绿（可根据实际调整）
upper_green = np.array([70, 255, 255])  # 高绿（可根据实际调整）
# ----------------------------------------------------------------------------------

# 读取图像并转换为HSV
stripe = cv2.imread(stripe_path)
stripe_hsv = cv2.cvtColor(stripe, cv2.COLOR_BGR2HSV)

# 提取红色条纹掩码
mask_red1 = cv2.inRange(stripe_hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(stripe_hsv, lower_red2, upper_red2)
mask_red = cv2.bitwise_or(mask_red1, mask_red2)  # 合并红色区域

# 提取绿色条纹掩码
mask_green = cv2.inRange(stripe_hsv, lower_green, upper_green)

# 合并红、绿条纹掩码（得到所有条纹的整体掩码）
mask_all_stripes = cv2.bitwise_or(mask_red, mask_green)

# 去噪和优化掩码
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
mask_clean = cv2.morphologyEx(mask_all_stripes, cv2.MORPH_OPEN, kernel, iterations=2)  # 去噪
mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=2)  # 补洞

# 后续步骤：骨架提取和亚像素中心提取（同之前的代码）
skeleton = cv2.ximgproc.thinning(mask_clean)


# 亚像素中心提取函数（使用之前修复后的版本）
def subpixel_centers(skeleton, gray_img, window_size=5):
    subpixel_centers = []
    y_indices, x_indices = np.where(skeleton == 255)
    h, w = gray_img.shape
    half_win = window_size // 2
    for x, y in zip(x_indices, y_indices):
        x_start = max(0, x - half_win)
        x_end = min(w, x + half_win + 1)
        y_start = max(0, y - half_win)
        y_end = min(h, y + half_win + 1)
        window = gray_img[y_start:y_end, x_start:x_end]
        if window.size == 0:
            continue
        x_offsets = np.arange(x_start, x_end) - x
        y_offsets = np.arange(y_start, y_end) - y
        y_offsets_2d = y_offsets.reshape(-1, 1)
        total_gray = np.sum(window)
        if total_gray == 0:
            continue
        dx = np.sum(window * x_offsets) / total_gray
        dy = np.sum(window * y_offsets_2d) / total_gray
        sub_x = x + dx
        sub_y = y + dy
        subpixel_centers.append((sub_x, sub_y))
    return np.array(subpixel_centers, dtype=np.float32)


# 提取亚像素中心
stripe_gray = cv2.cvtColor(stripe, cv2.COLOR_BGR2GRAY)
stripe_centers = subpixel_centers(skeleton, stripe_gray)
print(f"提取到 {len(stripe_centers)} 个红、绿条纹中心")


# 结果可视化
plt.figure(figsize=(16, 12))
plt.subplot(241), plt.imshow(cv2.cvtColor(stripe, cv2.COLOR_BGR2RGB)), plt.title("条纹图（原图）")
plt.subplot(242), plt.imshow(mask_red, cmap='gray'), plt.title("红色条纹掩码")
plt.subplot(243), plt.imshow(mask_green, cmap='gray'), plt.title("绿色条纹掩码")
plt.subplot(244), plt.imshow(mask_all_stripes, cmap='gray'), plt.title("红+绿条纹合并掩码")
plt.subplot(245), plt.imshow(mask_clean, cmap='gray'), plt.title("掩码（去噪后）")
plt.subplot(246), plt.imshow(skeleton, cmap='gray'), plt.title("条纹骨架")
# 绘制亚像素中心
result = cv2.cvtColor(stripe, cv2.COLOR_BGR2RGB)
for (x, y) in stripe_centers:
    plt.scatter(x, y, c='blue', s=2, marker='o')  # 蓝色点标记中心
plt.subplot(247), plt.imshow(result), plt.title("红、绿条纹中心（亚像素）")
plt.tight_layout()
plt.show()

# 保存结果
np.save("red_green_stripe_centers.npy", stripe_centers)

# 1. 保存可视化图片（带中心线标记）
result = cv2.cvtColor(stripe, cv2.COLOR_BGR2RGB)  # 转为RGB用于显示
for (x, y) in stripe_centers:
    cv2.circle(result, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1)  # 绿色圆点标记中心
cv2.imwrite("stripe_centers_visual.png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))  # 保存为图片
print("条纹中心可视化图片已保存：stripe_centers_visual.png")

# 2. 保存二维点到CSV表格（便于查看坐标）
with open("stripe_centers.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x（列坐标）", "y（行坐标）"])  # 表头
    for (x, y) in stripe_centers:
        writer.writerow([round(x, 3), round(y, 3)])  # 保留3位小数
print("条纹中心坐标已保存：stripe_centers.csv")
# 保存结果（可选）
#cv2.imwrite("stripe_centers_result.jpg", result)
#np.save("stripe_centers.npy", stripe_centers)  # 保存亚像素中心坐标，供后续标定使用