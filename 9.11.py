import numpy as np

# 替换为你的相机参数文件名
params_file = 'camera_full_params.npz'

# 加载文件
data = np.load(params_file)

# 打印出所有存储的变量名
print("文件中包含的变量名：")
for key in data.files:
    print(f"- {key}")