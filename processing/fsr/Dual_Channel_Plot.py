# --- POF project: portable path resolution (auto-added) ---
import os, sys
_pof_root = os.path.dirname(os.path.abspath(__file__))
while _pof_root != os.path.dirname(_pof_root) and not os.path.isfile(os.path.join(_pof_root, 'config.py')):
    _pof_root = os.path.dirname(_pof_root)
if _pof_root not in sys.path:
    sys.path.insert(0, _pof_root)
import config as pof_config
# --- end auto-added header ---
import re
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.dates as mdates
import os
import glob

# ================= 配置区域 =================
data_folder = pof_config.FSR_RAW  # 数据文件夹
# ===========================================

# 1. 自动寻找最新文件
if not os.path.exists(data_folder):
    print(f"错误：找不到 '{data_folder}' 文件夹")
    exit()

txt_files = glob.glob(os.path.join(data_folder, '*.txt'))
if not txt_files:
    print(f"错误：'{data_folder}' 文件夹内没有 .txt 文件")
    exit()

latest_file = max(txt_files, key=os.path.getmtime)
print(f"==========================================")
print(f"🤖 正在分析文件: {latest_file}")
print(f"==========================================")

# 设置绘图字体
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 

# 定义存储容器
ch1_data = {'times': [], 'values': []}
ch2_data = {'times': [], 'values': []}

# 正则表达式解析
# 目标格式示例：2025-12-28 16:41:24.213  地址:2号   压力：14.965 N
# Group 1: 时间戳
# Group 2: 地址编号 (1 或 2)
# Group 3: 压力数值 (支持浮点数)
pattern = re.compile(r'(\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}\.\d{3}).*?地址[:：](\d+)号.*?压力[：:]\s*([-\d\.]+)')

try:
    with open(latest_file, 'r', encoding='gbk', errors='ignore') as f:
        print("正在读取并分离双通道数据...")
        
        for line in f:
            line = line.strip()
            if not line: continue
            
            match = pattern.search(line)
            if match:
                dt_str = match.group(1)
                addr = match.group(2)
                val_str = match.group(3)
                
                try:
                    dt = datetime.strptime(dt_str, '%Y-%m-%d %H:%M:%S.%f')
                    val = float(val_str) # 支持小数
                    
                    if addr == '1':
                        ch1_data['times'].append(dt)
                        ch1_data['values'].append(val)
                    elif addr == '2':
                        ch2_data['times'].append(dt)
                        ch2_data['values'].append(val)
                except ValueError:
                    continue

    # 绘图
    plt.figure(figsize=(12, 6))
    
    # 绘制通道 1 (红色)
    if ch1_data['times']:
        plt.plot(ch1_data['times'], ch1_data['values'], 
                 label='通道 1 (左脚/1号)', color='#d62728', linewidth=1.5, alpha=0.9)
    else:
        print("⚠️ 警告：未检测到 1 号通道数据")

    # 绘制通道 2 (蓝色)
    if ch2_data['times']:
        plt.plot(ch2_data['times'], ch2_data['values'], 
                 label='通道 2 (右脚/2号)', color='#1f77b4', linewidth=1.5, alpha=0.9)
    else:
        print("⚠️ 警告：未检测到 2 号通道数据")

    # 格式化坐标轴
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.gcf().autofmt_xdate()

    plt.title(f'双通道薄膜压力传感器数据对比\n文件: {os.path.basename(latest_file)}')
    plt.xlabel('时间 (Time)')
    plt.ylabel('压力值 (N)')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    print(f"✅ 处理完成！通道1数据量: {len(ch1_data['values'])}, 通道2数据量: {len(ch2_data['values'])}")
    plt.show()

except Exception as e:
    print(f"❌ 发生错误: {e}")