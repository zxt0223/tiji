import cv2
import numpy as np
#这个是两个图hsv颜色提取后再作差，得到的是二者差异的仅剩变形的

def create_binary_mask(img_path):
    # （保持原函数逻辑，用于生成二值掩码）
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([77, 255, 255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    combined_mask = cv2.bitwise_or(mask_red, mask_green)
    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    return combined_mask


def subtract_and_filter(img1_path, img2_path, output_path):
    mask1 = create_binary_mask(img1_path)
    mask2 = create_binary_mask(img2_path)
    if mask1.shape != mask2.shape:
        mask2 = cv2.resize(mask2, (mask1.shape[1], mask1.shape[0]))

    # 1. 作差
    diff_img = cv2.absdiff(mask1, mask2)

    # 2. 开运算去除细小噪点
    kernel = np.ones((5, 5), np.uint8)
    opened = cv2.morphologyEx(diff_img, cv2.MORPH_OPEN, kernel)

    # 3. 连通区域面积筛选
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 100  # 可根据实际情况调整
    filtered = np.zeros_like(opened)
    for cnt in contours:
        if cv2.contourArea(cnt) > min_area:
            cv2.drawContours(filtered, [cnt], -1, 255, -1)

    # 保存并显示
    cv2.imwrite(output_path, filtered)
    cv2.imshow("原始差值", diff_img)
    cv2.imshow("过滤后结果", filtered)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 示例调用
if __name__ == "__main__":
    image1_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\extracted_stripes.jpg"
    image2_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\line-extracted_stripes.jpg"
    output_image_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\filter_difference_image.jpg"  # 差值图像保存路径
    subtract_and_filter(image1_path, image2_path, output_image_path)