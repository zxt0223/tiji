import cv2
import numpy as np

# 替换为你的实际路径
REF_PATH = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\line-extracted_stripes.jpg"
DEF_PATH = r"E:\pycharmdaima\24.5.14guliao\jiguang_stone_own\10.29\extracted_stripes.jpg"


# 排查1：基准图的条纹分布（可视化所有条纹）
def check_reference_stripes():
    ref_img = cv2.imread(REF_PATH)
    hsv = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV)

    # 全范围颜色掩码
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([165, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    lower_green = np.array([30, 30, 30])
    upper_green = np.array([85, 255, 255])

    red_mask = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), cv2.inRange(hsv, lower_red2, upper_red2))
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    all_mask = cv2.bitwise_or(red_mask, green_mask)

    # 找所有轮廓并排序
    contours, _ = cv2.findContours(all_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])  # 按x坐标排序

    # 可视化编号
    ref_copy = ref_img.copy()
    for idx, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(ref_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(ref_copy, f"#{idx + 1}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imwrite("reference_stripes_all_numbered_1.jpg", ref_copy)
    print(f"基准图检测到{len(contours)}条条纹，已保存为 reference_stripes_all_numbered.jpg")
    return len(contours)


# 排查2：形变图的条纹分布
def check_deformed_stripes():
    def_img = cv2.imread(DEF_PATH)
    hsv = cv2.cvtColor(def_img, cv2.COLOR_BGR2HSV)

    # 相同颜色掩码
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([165, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    lower_green = np.array([30, 30, 30])
    upper_green = np.array([85, 255, 255])

    red_mask = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), cv2.inRange(hsv, lower_red2, upper_red2))
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    all_mask = cv2.bitwise_or(red_mask, green_mask)

    # 找所有轮廓并排序
    contours, _ = cv2.findContours(all_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])

    # 可视化编号
    def_copy = def_img.copy()
    for idx, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(def_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(def_copy, f"#{idx + 1}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imwrite("deformed_stripes_all_numbered_1.jpg", def_copy)
    print(f"形变图检测到{len(contours)}条条纹，已保存为 deformed_stripes_all_numbered.jpg")
    return len(contours)


# 执行排查
ref_count = check_reference_stripes()
def_count = check_deformed_stripes()
print(f"\n排查总结：")
print(f"- 基准图条纹总数：{ref_count}")
print(f"- 形变图条纹总数：{def_count}")