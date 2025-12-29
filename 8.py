import cv2
import numpy as np
#提取石头上形变的条纹
def extract_stripes_and_diff(ref_img_path, deformed_img_path, output_path):
    # 定义HSV颜色范围（红、绿）
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([77, 255, 255])

    def extract_color_mask(img):
        """提取图像中的红、绿条纹掩码"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask_red = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1),
                                  cv2.inRange(hsv, lower_red2, upper_red2))
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        combined_mask = cv2.bitwise_or(mask_red, mask_green)
        # 形态学优化（闭运算+开运算），kernel 为 uint8
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        return combined_mask

    # 读取并检查图像
    ref_img = cv2.imread(ref_img_path)
    deformed_img = cv2.imread(deformed_img_path)
    if ref_img is None:
        raise FileNotFoundError(f"无法读取参考图像: {ref_img_path}")
    if deformed_img is None:
        raise FileNotFoundError(f"无法读取形变图像: {deformed_img_path}")

    ref_mask = extract_color_mask(ref_img)
    deformed_mask = extract_color_mask(deformed_img)

    # 图像作差（凸显形变区域）
    diff_mask = cv2.absdiff(ref_mask, deformed_mask)

    # 确保 diff_mask 为单通道 uint8，值在 0/255
    if diff_mask.dtype != np.uint8:
        diff_mask = diff_mask.astype(np.uint8)
    # 若 diff_mask 只有 0/1，放大到 0/255（可选）
    if diff_mask.max() <= 1:
        diff_mask = (diff_mask * 255).astype(np.uint8)

    # 形态学处理，注意 kernel 必须是数组
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 将掩码应用到形变图，得到仅形变的条纹
    result = cv2.bitwise_and(deformed_img, deformed_img, mask=diff_mask)

    # 保存并显示（显示前可检查是否在支持 GUI 的环境）
    cv2.imwrite(output_path, result)
    print("输出已保存为:", output_path)
    cv2.imshow("仅形变条纹", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
# 示例调用
if __name__ == "__main__":
    ref_img_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\stone-p\stone-xingbian-naoguang75\image_20250630202712-line.jpg"   # 无石头的红、绿条纹图
    deformed_img_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\stone-p\stone-xingbian-naoguang75\image_20250630202712.jpg"# 你的带石头形变图
    output_path = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\仅形变条纹结果.jpg"     # 输出路径
    extract_stripes_and_diff(ref_img_path, deformed_img_path, output_path)
