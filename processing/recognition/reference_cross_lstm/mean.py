import numpy as np

# 定义数据
data = [0.18,0.18,0.15,0.15,0.19,0.14,0.13,0.21,0.23]

# 计算均值
mean = np.mean(data)

# 计算标准差
std_dev = np.std(data, ddof=0)  # ddof=0 表示使用总体标准差公式

# 保留两位小数
mean = round(mean, 2)
std_dev = round(std_dev, 2)

print(f"均值: {mean}")
print(f"标准差: {std_dev}")