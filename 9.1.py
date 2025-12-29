import cv2
import numpy as np
#有石头和没有石头的图片分别二值化然后再作差，得到差值图像

def create_binary_mask(img_path):
    """
    读取图像，转换到HSV颜色空间，并根据红、绿色范围创建二值掩码。
    """
    # 1. 读取彩色图像
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")

    # 2. 转换到HSV颜色空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 3. 定义红色和绿色在HSV中的范围
    # 红色范围（跨0度，需分两部分）
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    # 绿色范围
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([77, 255, 255])

    # 4. 创建颜色掩码
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # 5. 合并掩码并进行形态学优化
    combined_mask = cv2.bitwise_or(mask_red, mask_green)
    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

    return combined_mask


def subtract_images(img1_path, img2_path, output_path):
    """
    对两张图像进行二值化处理后，计算它们的像素级绝对值差，并保存结果。

    参数:
        img1_path: 第一张图像路径（如基准图）
        img2_path: 第二张图像路径（如形变图）
        output_path: 差值图像保存路径
    """
    print(f"正在为 {img1_path} 创建二值掩码...")
    mask1 = create_binary_mask(img1_path)

    print(f"正在为 {img2_path} 创建二值掩码...")
    mask2 = create_binary_mask(img2_path)

    # 确保两个掩码尺寸一致
    if mask1.shape != mask2.shape:
        mask2 = cv2.resize(mask2, (mask1.shape[1], mask1.shape[0]))
        print("警告：两个掩码尺寸不一致，已将第二个掩码调整为第一个掩码的尺寸")

    # 计算两个二值掩码的像素级绝对值差
    diff_img = cv2.absdiff(mask1, mask2)

    # 保存差值图像
    cv2.imwrite(output_path, diff_img)
    print(f"差值图像已保存至：{output_path}")

    # （可选）显示结果
    cv2.imshow("图像1的二值掩码", mask1)
    cv2.imshow("图像2的二值掩码", mask2)
    cv2.imshow("掩码差值图像", diff_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 示例调用
if __name__ == "__main__":
    # 替换为你的图像路径
    image1_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\extracted_stripes.jpg"
    image2_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\line-extracted_stripes.jpg"
    output_image_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\binary_difference_image.jpg"  # 差值图像保存路径

    subtract_images(image1_path, image2_path, output_image_path)