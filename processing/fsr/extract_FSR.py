# --- POF project: portable path resolution (auto-added) ---
import os, sys
_pof_root = os.path.dirname(os.path.abspath(__file__))
while _pof_root != os.path.dirname(_pof_root) and not os.path.isfile(os.path.join(_pof_root, 'config.py')):
    _pof_root = os.path.dirname(_pof_root)
if _pof_root not in sys.path:
    sys.path.insert(0, _pof_root)
import config as pof_config
# --- end auto-added header ---
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm

# --- 1. 字体与绘图设置 (防止乱码) ---
plt.style.use('seaborn-v0_8-whitegrid')
font_names = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Heiti TC', 'Arial Unicode MS']
selected_font = next((f for f in font_names if f in [font.name for font in fm.fontManager.ttflist]), 'DejaVu Sans')
plt.rcParams['font.sans-serif'] = [selected_font]
plt.rcParams['axes.unicode_minus'] = False

# --- 2. 数据读取与时间轴重构 ---
file_path = os.path.join(pof_config.FSR_RAW, '2026-1-20.csv')  # 确保路径正确
try:
    df = pd.read_csv(file_path, encoding='gbk')
except:
    df = pd.read_csv(file_path, encoding='gb18030')

# [关键步骤] 重构高精度时间轴
# 既然已知是 50Hz 采样，我们人工生成 0.02s 间隔的时间轴
FS = 50.0  
dt = 1.0 / FS
df['Time_Rel'] = np.arange(len(df)) * dt  # 从 0 开始的相对时间(秒)

# 简单插值处理丢失数据
df['F'] = df['F'].interpolate(method='linear').fillna(0)

# --- 3. 黄金标准：动作起始点检测算法 ---

# 3.1 确定阈值 (Adaptive Thresholding)
# 假设数据中数值较小的部分是“未按压”状态。我们取前 20% 最小的数据计算底噪。
# 这样即使你换了实验环境，阈值也会自动适应。
baseline_data = df[df['F'] < df['F'].quantile(0.25)] # 取下四分位数以下的数据作为基线参考
noise_mean = baseline_data['F'].mean()
noise_std = baseline_data['F'].std()

# 设定触发阈值：基线均值 + 5倍标准差 (严格过滤噪声)
trigger_threshold = noise_mean + 5 * noise_std
print(f"自动计算的底噪均值: {noise_mean:.2f}, 阈值设定为: {trigger_threshold:.2f}")

# 3.2 寻找触发点 (Rising Edge Detection)
trigger_times = []
trigger_indices = []
cooldown_samples = int(0.5 * FS)  # 设置 0.5秒 的不应期(Debounce)，防止一次按压被算作多次
last_trigger_idx = -cooldown_samples

# 为了抗噪，我们先做一个极轻微的平滑（窗口3）
f_smooth = df['F'].rolling(window=3, center=True).mean().fillna(0).values

for i in range(1, len(f_smooth)):
    # 逻辑：当前点 > 阈值 AND 前一个点 <= 阈值 AND 距离上次触发超过0.5秒
    if f_smooth[i] > trigger_threshold and f_smooth[i-1] <= trigger_threshold:
        if i - last_trigger_idx > cooldown_samples:
            trigger_times.append(df['Time_Rel'].iloc[i])
            trigger_indices.append(i)
            last_trigger_idx = i

# --- 4. 结果输出与可视化 ---

# 打印结果供复制
print("\n=== 检测到的 FSR 触发时间 (秒) ===")
print(np.array(trigger_times))
print(f"共检测到 {len(trigger_times)} 次有效按压。")

# 绘图
plt.figure(figsize=(14, 6))

# 画原始波形
plt.plot(df['Time_Rel'], df['F'], color='lightgray', label='Raw Data', alpha=0.6)
# 画平滑后的波形（用于检测）
plt.plot(df['Time_Rel'], f_smooth, color='steelblue', linewidth=1.5, label='Smoothed Signal')

# 画阈值线
plt.axhline(y=trigger_threshold, color='orange', linestyle='--', alpha=0.8, label=f'Threshold ({trigger_threshold:.1f})')

# 标记触发点
plt.scatter(df['Time_Rel'].iloc[trigger_indices], 
            [trigger_threshold] * len(trigger_indices), 
            color='red', s=80, marker='x', zorder=5, label='Detected Onset')

plt.title('FSR 动作起始点提取 (Onset Detection)', fontsize=16)
plt.xlabel('时间 (s)', fontsize=12)
plt.ylabel('压力值 (Analog)', fontsize=12)
plt.legend(loc='upper right')

# 限制一下X轴范围看细节（可选，这里看前30秒）
plt.xlim(0, 30) 

plt.tight_layout()
plt.show()