import cv2
import numpy as np


def extract_color_stripes(deformed_img_path, output_path):
    """
    从含石头的形变图中，通过HSV颜色空间提取红色和绿色条纹

    参数:
        deformed_img_path: 含石头的形变条纹图路径
        output_path: 仅含条纹的结果图保存路径
    """
    # 1. 读取彩色图像
    img = cv2.imread(deformed_img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法读取图像，请检查路径是否正确")

    # 2. 将图像从BGR转换为HSV颜色空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 3. 定义红色和绿色在HSV中的范围
    # 注意：OpenCV中的HSV范围是 H:0-179, S:0-255, V:0-255
    # 红色的范围比较特殊，因为它跨越了0度，所以需要分两部分
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    # 绿色的范围
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([77, 255, 255])

    # 4. 根据颜色范围创建掩码
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    # 5. 合并红色和绿色的掩码
    combined_mask = cv2.bitwise_or(mask_red, mask_green)

    # 6. (可选) 形态学处理，优化掩码
    kernel = np.ones((5, 5), np.uint8)
    # 先膨胀再腐蚀（闭运算），用于填补条纹中的小空洞
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    # 先腐蚀再膨胀（开运算），用于去除小的白色噪点
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

    # 7. 将掩码应用到原始图像，得到仅含条纹的图像
    # 背景会被置为黑色
    result = cv2.bitwise_and(img, img, mask=combined_mask)

    # 8. 保存并显示结果
    cv2.imwrite(output_path, result)

    # 显示原始图像和结果图像
    cv2.imshow("Original Image", img)
    cv2.imshow("Extracted Stripes", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ------------------- 示例用法 -------------------
if __name__ == "__main__":
    input_image_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\stone-p\stone-xingbian-naoguang75\image_20250630202712-line.jpg"  # 替换为你的带石头形变条纹图路径
    output_image_path = "line-extracted_stripes.jpg"  # 提取出的仅含条纹图的保存路径

    try:
        extract_color_stripes(input_image_path, output_image_path)
        print(f"成功提取条纹，结果已保存至: {output_image_path}")
    except Exception as e:
        print(f"处理失败：{str(e)}")