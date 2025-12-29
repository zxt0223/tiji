import cv2
import numpy as np
import matplotlib.pyplot as plt
# 读取图像
img = cv2.imread('E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/stone-p/stone-xingbian-naoguang75/image_20250630202627.jpg')

# 转换为HSV颜色空间
hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h = hsv_img[:, :, 0] / 179.0  # 色相通道归一化
s = hsv_img[:, :, 1] / 255.0  # 饱和度通道归一化
v = hsv_img[:, :, 2] / 255.0  # 明度通道归一化

# 红色区域分割
red_mask1 = (h >= 0) & (h <= 10/179) & (s > 0.3) & (v > 0.3)
red_mask2 = (h >= 170/179) & (h <= 1) & (s > 0.3) & (v > 0.3)
red_mask = red_mask1 | red_mask2

# 绿色区域分割
green_mask = (h >= 40/179) & (h <= 70/179) & (s > 0.3) & (v > 0.3)

# 合并红绿区域为白色像素（255），背景为黑色（0）
# 先创建全黑单通道图像
merged_white = np.zeros_like(h, dtype=np.uint8)
# 红色区域设为白色
merged_white[red_mask] = 255
# 绿色区域也设为白色
merged_white[green_mask] = 255

# 显示并保存结果（无任何坐标相关元素）
plt.figure(figsize=(8, 6))
# 隐藏坐标轴、刻度和边框
plt.axis('off')
# 去除图像周围的空白
plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
# 显示图像
plt.imshow(merged_white, cmap='gray')

# 保存图像（无空白、无坐标）
plt.savefig('2627merged_white_regions.png', bbox_inches='tight', pad_inches=0, dpi=300)

plt.show()