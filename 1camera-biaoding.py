import cv2
import numpy as np
import glob
#相机标定得到内、外参数保存在camera_full_params.npz
# 1. 棋盘格参数（关键：确保与你的棋盘格实际内角点数量一致）
chessboard_size = (11, 8)  # 横向x纵向内角点数量（必须与实际棋盘格匹配！）
square_size = 20  # 单个格子边长（mm）
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

# 2. 读取图像并检查路径
image_path = "E:/pycharmdaima/24.5.14guliao/jiguang_stone_own/10.29/camera-b/*.jpg"
images = glob.glob(image_path)
print(f"找到的图片数量：{len(images)}")  # 已确认是20张
if len(images) == 0:
    print("错误：未找到图片，请检查路径！")
    exit()

# 3. 提取角点（增加可视化和调试）
obj_points = []  # 世界坐标点
img_points = []  # 图像坐标点
success_count = 0  # 记录成功检测到角点的图片数量

for i, img_path in enumerate(images):
    img = cv2.imread(img_path)
    if img is None:
        print(f"警告：第{i + 1}张图片无法读取，路径：{img_path}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 检测棋盘格角点
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

    if ret:
        # 亚像素优化
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        obj_points.append(objp)
        img_points.append(corners)
        success_count += 1
        # 绘制角点并显示（方便观察是否正确检测）
        cv2.drawChessboardCorners(img, chessboard_size, corners, ret)
        cv2.putText(
            img, f"Detected: {i + 1}/{len(images)}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        cv2.imshow("Corners", cv2.resize(img, (800, 600)))  # 缩小显示，避免窗口过大
        cv2.waitKey(300)  # 每张图显示0.3秒
    else:
        print(f"警告：第{i + 1}张图片未检测到角点，路径：{img_path}")

cv2.destroyAllWindows()

# 4. 检查是否有足够的有效数据进行标定
print(f"\n成功检测到角点的图片数量：{success_count}/{len(images)}")
if success_count < 5:  # 至少需要5张有效图片才能标定
    print("错误：有效图片数量不足，无法进行标定！请检查棋盘格参数或图片质量。")
    exit()

# 5. 执行标定
ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, gray.shape[::-1], None, None
)

if ret:
    np.savez("camera_params.npz", K=K, D=D)
    print("\n相机标定完成，内参矩阵K：")
    print(K)
else:
    print("\n标定失败，请检查图片质量或增加有效图片数量。")

# 转换旋转向量为旋转矩阵（rvecs是列表，每个元素是一个旋转向量）
R_list = []  # 存储每张图的旋转矩阵R（3x3）
for rvec in rvecs:
    R, _ = cv2.Rodrigues(rvec)  # 向量转矩阵
    R_list.append(R)

# 保存内参+外参（后续可用）
np.savez(
    "camera_full_params.npz",
    K=K,          # 内参矩阵（3x3）
    D=D,          # 畸变系数（1x5）
    R_list=R_list,# 旋转矩阵列表（20个3x3矩阵）
    tvecs=tvecs   # 平移向量列表（20个3x1向量）
)
print("已保存内参+外参，外参包含旋转矩阵和平移向量")