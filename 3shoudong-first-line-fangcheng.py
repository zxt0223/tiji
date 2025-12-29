import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import csv
#手动点四个点，手动框选第一条纹，提取中心点并计算保存光条纹中心线方程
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

# --------------------- 手动框选第一条光条纹 ROI ---------------------
# --------------------- 手动点选4个点构成ROI ---------------------
clone = img.copy()
pts = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append((x, y))
        cv2.circle(clone, (x, y), 3, (0, 0, 255), -1)
        cv2.imshow("image", clone)

cv2.namedWindow("image")
cv2.setMouseCallback("image", click)
cv2.imshow("image", clone)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(pts) != 4:
    raise ValueError("必须点选4个点构成四边形ROI")

# 制作掩膜
mask = np.zeros(img.shape[:2], dtype=np.uint8)
pts_np = np.array(pts, dtype=np.int32)
cv2.fillPoly(mask, [pts_np], 255)

# 提取ROI区域
roi_img = cv2.bitwise_and(img, img, mask=mask)
roi_gray = cv2.bitwise_and(gray, gray, mask=mask)
roi_hsv = cv2.bitwise_and(hsv, hsv, mask=mask)

# --------------------- 提取颜色掩码（只在 ROI 内） ---------------------
mask_red1 = cv2.inRange(roi_hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(roi_hsv, lower_red2, upper_red2)
mask_red = cv2.bitwise_or(mask_red1, mask_red2)
mask_green = cv2.inRange(roi_hsv, lower_green, upper_green)
mask_all = cv2.bitwise_or(mask_red, mask_green)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
mask_clean = cv2.morphologyEx(mask_all, cv2.MORPH_OPEN, kernel, iterations=2)
mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=2)

# --------------------- 骨架 + 亚像素中心 ---------------------
skeleton = cv2.ximgproc.thinning(mask_clean)

def subpixel_centers(skeleton, gray_img):
    centers = []
    yy, xx = np.where(skeleton == 255)
    h, w = gray_img.shape
    for x, y in zip(xx, yy):
        win_size = 5
        x0 = max(0, x - win_size//2)
        x1 = min(w, x + win_size//2 + 1)
        y0 = max(0, y - win_size//2)
        y1 = min(h, y + win_size//2 + 1)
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

# --------------------- 拟合直线方程 ---------------------
X = centers[:, 0].reshape(-1, 1)
Y = centers[:, 1]
model = LinearRegression().fit(X, Y)
k = model.coef_[0]
b = model.intercept_
print(f"第一条光条纹中心线方程（ROI 内）: y = {k:.4f}x + {b:.4f}")

# --------------------- 可视化 ---------------------------
plt.figure()
plt.imshow(cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB))
plt.scatter(centers[:, 0], centers[:, 1], c='cyan', s=3, label='Subpixel Centers')
x_line = np.linspace(0, roi_gray.shape[1], 100)
y_line = k * x_line + b
plt.plot(x_line, y_line, 'r', label=f'Fit: y={k:.3f}x+{b:.3f}')
plt.legend()
plt.title("First Stripe Center Line Fit")
plt.savefig("first_stripe_fit.png")
plt.show()

# --------------------- 保存结果 ---------------------------
np.save("first_stripe_centers.npy", centers)
with open("first_stripe_equation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["k", "b"])
    writer.writerow([round(k, 4), round(b, 4)])
print("第一条光条纹方程已保存：first_stripe_equation.csv")