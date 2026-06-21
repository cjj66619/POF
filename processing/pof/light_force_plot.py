import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import io

# ================= 1. 输入数据 =================
csv_data = """Video_Name,Avg_Intensity_pt,Std_Dev,Analyzed_Frames
test_0kg.mp4,148.1382,2.9773,105
test_20kg.mp4,134.7000,2.6931,118
test_27.7kg.mp4,128.3239,1.7391,199
test_34kg.mp4,124.3000,3.0537,90
test_40kg.mp4,119.0584,2.4902,80
test_52kg.mp4,106.6656,2.9682,91
test_64kg.mp4,113.5514,3.1562,83
test_68kg.mp4,116.2802,2.5065,109
test_69kg.mp4,116.5046,2.1828,102
test_9kg.mp4,136.9604,3.3028,103"""

# 读取数据
df = pd.read_csv(io.StringIO(csv_data))

# ================= 2. 数据处理 =================
# 使用正则表达式从 Video_Name 中提取重量数值 (例如从 "test_14.97kg.mp4" 提取 14.97)
df['Weight_kg'] = df['Video_Name'].str.extract(r'test_([\d\.]+)kg').astype(float)

# 如果你需要转换为力 (N)，取消下面这行的注释即可
#df['Force_N'] = df['Weight_kg'] * 9.81 

# 按重量大小排序，方便查看数据分布
df = df.sort_values(by='Weight_kg').reset_index(drop=True)

# 提取我们要拟合的 X 和 Y
# 仿照文献：X轴是光强(Amplitude), Y轴是受力/重量(Pressure/Weight)
X = df['Avg_Intensity_pt']
Y = df['Weight_kg'] 
Y_err = df['Std_Dev']

# ================= 3. 线性回归拟合 =================
# 使用 scipy.stats 进行线性回归计算
slope, intercept, r_value, p_value, std_err = stats.linregress(X, Y)

# 拟合直线的 X 和 Y 坐标
fit_x = np.linspace(X.min() - 5, X.max() + 5, 100)
fit_y = slope * fit_x + intercept

# ================= 4. 绘图 =================
plt.figure(figsize=(9, 6), dpi=100)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial'] # 支持中文和英文
plt.rcParams['axes.unicode_minus'] = False

# 画误差棒散点图 (x=光强, y=重量, xerr=光强标准差)
# 注意：你的 Std_Dev 是光强的标准差，所以画在 X 轴的误差上 (xerr)
plt.errorbar(X, Y, xerr=Y_err, fmt='o', color='#1f77b4', 
             ecolor='gray', elinewidth=1.5, capsize=4, 
             markersize=7, label='Original Data (Calibration)')

# 画拟合直线
fit_equation = f"y = {slope:.4f}x + {intercept:.4f}\n$R^2$ = {r_value**2:.4f}"
plt.plot(fit_x, fit_y, color='#d62728', linestyle='--', linewidth=2, 
         label=f'Linear Fit\n{fit_equation}')

# 图表修饰
plt.title('POF Sensor Calibration Curve', fontsize=15, fontweight='bold')
plt.xlabel('Average Light Intensity (pt)', fontsize=12)
plt.ylabel('Applied Weight (kg)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='upper right', fontsize=11, frameon=True, shadow=True)

plt.tight_layout()
plt.show()

# 打印一下提取后的数据，方便你检查
print("--- 提取与处理后的数据 ---")
print(df[['Weight_kg', 'Avg_Intensity_pt', 'Std_Dev']])