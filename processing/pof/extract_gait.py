# --- POF project: portable path resolution (auto-added) ---
import os, sys
_pof_root = os.path.dirname(os.path.abspath(__file__))
while _pof_root != os.path.dirname(_pof_root) and not os.path.isfile(os.path.join(_pof_root, 'config.py')):
    _pof_root = os.path.dirname(_pof_root)
if _pof_root not in sys.path:
    sys.path.insert(0, _pof_root)
import config as pof_config
# --- end auto-added header ---
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.signal import find_peaks  # 导入寻峰函数

# ================= 🔧 论文绘图配置 =================

# 1. 视频路径
VIDEO_PATH = os.path.join(pof_config.VIDEO_RAW, '30s_test_fast.mp4') 

# 2. 裁剪区间 (秒)
CLIP_START = 0
CLIP_END = 26

# 3. 采样率
FPS = 120.0

# 4. 通道显示开关 (0=Sensor1, 1=Sensor2, 2=Sensor3)
SHOW_CHANNELS = [0, 1, 2] 

# 5. [新功能] 波峰标记开关 (仅针对通道 1) 🚩
MARK_PEAKS_CH1 = False     # 是否标记通道1的波峰
PEAK_MIN_DISTANCE = 60     # 两个波峰之间的最小距离 (帧数)
                           # 120fps下，60帧=0.5秒。防止一步内检测出两个峰。

# 6. 是否进行标准化 (Z-Score)
NORMALIZE = True

# 7. 论文配色
COLORS = ['#0072BD', '#D95319', '#77AC30'] 
LABELS = ['Sensor 1 (Heel)', 'Sensor 2 (5th Meta)', 'Sensor 3 (Big Toe)']
LINE_STYLES = ['-', '-', '-'] 

# =================================================

# --- 字体配置 ---
font_candidates = ['Times New Roman', 'Arial', 'SimHei', 'DejaVu Sans']
selected_font = next((f for f in font_candidates if f in [font.name for font in fm.fontManager.ttflist]), 'DejaVu Sans')

plt.rcParams['font.family'] = selected_font
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

def z_score(data):
    """(x - mean) / std"""
    std = np.std(data)
    if std == 0: return data
    return (data - np.mean(data)) / std

def extract_and_plot(video_path, start_sec, end_sec):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ 无法打开视频")
        return

    # 1. 计算帧数
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_sec * FPS)
    end_frame = int(end_sec * FPS)
    
    if start_frame >= total_frames: start_frame = total_frames - 1
    if end_frame > total_frames: end_frame = total_frames
    num_process = end_frame - start_frame
    
    print(f"⏱️ 正在处理: {start_sec}s -> {end_sec}s (共 {num_process} 帧)")

    # 2. 框选区域 (ROI)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, frame = cap.read()
    if not ret: return

    rois = []
    print("\n👉 请依次框选 3 个传感器区域 (Sensor 1, 2, 3):")
    temp_img = frame.copy()
    
    for i, name in enumerate(LABELS):
        cv2.putText(temp_img, f"Select: {name}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        r = cv2.selectROI("ROI Selector", temp_img, fromCenter=False, showCrosshair=True)
        if r[2] > 0:
            rois.append(r)
            cv2.rectangle(temp_img, (int(r[0]), int(r[1])), (int(r[0]+r[2]), int(r[1]+r[3])), (0,255,0), 2)
        else:
            rois.append(None)
    cv2.destroyAllWindows()

    # 3. 提取数据
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    data_matrix = np.zeros((num_process, 3))
    
    print("🚀 提取数据中...")
    for i in range(num_process):
        ret, frm = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
        
        for ch, roi in enumerate(rois):
            if roi:
                x, y, w, h = roi
                data_matrix[i, ch] = np.mean(gray[y:y+h, x:x+w])
    
    cap.release()

    # 4. 绘图 (Paper Style)
    time_axis = np.arange(num_process) / FPS + start_sec
    
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300) 
    
    for ch in range(3):
        if rois[ch] is None: continue
        if ch not in SHOW_CHANNELS: continue
        
        y_data = data_matrix[:, ch]
        
        if NORMALIZE:
            y_data = z_score(y_data)
            y_label_text = "Amplitude (Z-Score)"
        else:
            y_label_text = "Raw Intensity (Gray Value)"
            
        # 绘制曲线
        ax.plot(time_axis, y_data, 
                color=COLORS[ch], 
                linestyle=LINE_STYLES[ch], 
                linewidth=2, 
                label=LABELS[ch],
                alpha=0.9)
        
        # --- [新功能] 标记通道1的波峰 ---
        if ch == 0 and MARK_PEAKS_CH1:
            # 1. 寻找波峰 (height参数确保只找"凸起"的部分)
            # 如果归一化了，找大于0的峰；没归一化，找大于均值的峰
            min_h = 0 if NORMALIZE else np.mean(y_data)
            
            peaks, _ = find_peaks(y_data, distance=PEAK_MIN_DISTANCE, height=min_h)
            
            # 2. 绘制红点
            # zorder=10 确保红点浮在曲线最上层
            if len(peaks) > 0:
                ax.scatter(time_axis[peaks], y_data[peaks], 
                           color='red', 
                           s=40,            # 点的大小
                           marker='o',      # 圆点
                           zorder=10, 
                           label='Stance Peak') # 图例
                print(f"📍 检测到 {len(peaks)} 个步态周期波峰 (Sensor 1)")

    # 美化图表
    ax.set_xlabel("Time (s)", fontsize=14, fontname=selected_font, fontweight='bold')
    ax.set_ylabel(y_label_text, fontsize=14, fontname=selected_font, fontweight='bold')
    
    ax.set_xlim(start_sec, end_sec)
    
    # 优化图例 (自动去重，防止红点出现多次图例)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right', frameon=False, fontsize=11)
    
    plt.tight_layout()
    
    save_name = 'POF_Result_With_Peaks.png'
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"\n✅ 图片已保存为: {save_name} (300 DPI)")
    
    plt.show()

if __name__ == "__main__":
    extract_and_plot(VIDEO_PATH, CLIP_START, CLIP_END)