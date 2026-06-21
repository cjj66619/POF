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

# === 自动配置区域 ===
data_folder = pof_config.FSR_RAW

if not os.path.exists(data_folder):
    print(f"错误：当前目录下没有 '{data_folder}' 文件夹！")
    exit()

txt_files = glob.glob(os.path.join(data_folder, '*.txt'))

if not txt_files:
    print(f"错误：在 '{data_folder}' 文件夹里没找到任何 .txt 文件！")
    exit()
else:
    latest_file = max(txt_files, key=os.path.getmtime)
    print(f"==========================================")
    print(f"🤖 自动锁定最新文件: {latest_file}")
    print(f"==========================================")
    file_path = latest_file

plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 

timestamps = []
pressures = []

# 【核心修改在这里】
# 原来的：r'...(\d+)\s*g'  (强制要求有 g)
# 现在的：r'...压力[：:]\s*(\d+)' 
# 解释：找到“压力”两个字，后面跟着中文冒号(：)或英文冒号(:)，然后直接抓取后面的数字
# 这样不管有没有 g，也不管是中文还是英文冒号，都能抓到
pattern = re.compile(r'(\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}\.\d{3}).*?压力[：:]\s*(\d+)')

try:
    # 既然刚才打印出了正常的中文，说明您的环境用 gbk 是对的，保留 gbk
    with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
        print("正在读取文件并匹配数据...")
        
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            match = pattern.search(line)
            if match:
                dt_str = match.group(1)
                pressure_str = match.group(2)
                
                try:
                    dt = datetime.strptime(dt_str, '%Y-%m-%d %H:%M:%S.%f')
                    pressure = int(pressure_str)
                    
                    timestamps.append(dt)
                    pressures.append(pressure)
                except ValueError:
                    continue

    if not timestamps:
        print("❌ 依然没有匹配到数据。")
        print("请检查正则表达式是否覆盖了文件格式。")
    else:
        print(f"✅ 成功读取 {len(pressures)} 条数据！正在绘图...")
        plt.figure(figsize=(12, 6))
        
        # 画图，线条颜色用鲜艳的橙色，线宽稍微细一点防止太密集
        plt.plot(timestamps, pressures, label='FSR 压力值', color='#ff7f0e', linewidth=0.8)
        
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.gcf().autofmt_xdate()

        file_name_only = os.path.basename(file_path)
        plt.title(f'薄膜压力传感器数据 - {file_name_only}')
        plt.xlabel('时间')
        plt.ylabel('压力读数 (ADC值)')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
        plt.tight_layout()
        
        plt.show()

except Exception as e:
    print(f"发生程序错误: {e}")