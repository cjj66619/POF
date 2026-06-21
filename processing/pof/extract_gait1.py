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
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy import signal

# ================= 🔧 配置区域 =================

VIDEO_PATH = os.path.join(pof_config.VIDEO_RAW, 'test_video_5.mp4')
FSR_CSV_PATH = os.path.join(pof_config.FSR_RAW, '2026-1-21.csv')

# 2. 裁剪区间
CLIP_START = 0  # 开始时间 (秒)
CLIP_END = 27   # 结束时间 (秒)

# 3. 同步微调 (调整这个值来左右移动红叉)
TIME_OFFSET = -0.4

# 4. 采样率
FS_VIDEO = 120.0    
FS_FSR = 50.0      

# 5. 信号处理
CUTOFF_POF = 3     
ORDER = 4          

# ===============================================

# 字体设置
font_candidates = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Arial Unicode MS']
selected_font = next((f for f in font_candidates if f in [font.name for font in fm.fontManager.ttflist]), 'DejaVu Sans')
plt.rcParams['font.sans-serif'] = [selected_font]
plt.rcParams['axes.unicode_minus'] = False

def get_fsr_triggers(file_path, fs_fsr):
    """提取 FSR 按压时间"""
    try:
        df = pd.read_csv(file_path, encoding='gbk')
    except:
        df = pd.read_csv(file_path, encoding='gb18030')
    
    dt = 1.0 / fs_fsr
    df['Time_Rel'] = np.arange(len(df)) * dt
    df['F'] = df['F'].interpolate(method='linear').fillna(0)
    
    # 自适应阈值
    baseline = df[df['F'] < df['F'].quantile(0.25)]
    threshold = baseline['F'].mean() + 5 * baseline['F'].std()
    
    triggers = []
    cooldown = int(0.5 * fs_fsr)
    last_idx = -cooldown
    
    vals = df['F'].rolling(3, center=True).mean().fillna(0).values
    
    for i in range(1, len(vals)):
        if vals[i] > threshold and vals[i-1] <= threshold:
            if i - last_idx > cooldown:
                triggers.append(df['Time_Rel'].iloc[i])
                last_idx = i
    print(f"👉 FSR 数据加载完毕，共检测到 {len(triggers)} 次按压。")
    return triggers

def apply_filter(data, fs, cutoff, order):
    if len(data) < 15: return data
    b, a = signal.butter(order, cutoff / (fs / 2), 'low')
    return signal.filtfilt(b, a, data)

def z_score(data):
    std = np.std(data)
    return (data - np.mean(data)) / (std if std != 0 else 1)

def process_clipped_video(video_path, fsr_triggers, start_sec, end_sec):
    # --- 1. 视频处理部分 (保持你确认可以运行的版本) ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ 无法打开视频")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if end_sec is None:
        start_frame = 0
        end_frame = total_frames
        process_mode = "FULL"
    else:
        start_frame = int(start_sec * FS_VIDEO)
        end_frame = int(end_sec * FS_VIDEO)
        process_mode = "CLIPPED"

    if start_frame >= total_frames: start_frame = total_frames - 1
    if end_frame > total_frames: end_frame = total_frames
    
    num_process = end_frame - start_frame
    print(f"\n✂️模式: {process_mode}")
    print(f"⏱️ 处理时间段: {start_frame/FS_VIDEO:.2f}s -> {end_frame/FS_VIDEO:.2f}s")

    if num_process <= 0:
        print("❌ 选定区间无效！")
        return

    # 跳转并框选
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ret, frame = cap.read()
    if not ret: return

    rois = []
    print("\n👉 请框选 3 个区域 (Sensor 1, Sensor 2, Sensor 3):")
    channel_names = ['Sensor 1 (Heel)', 'Sensor 2 (5th Meta)', 'Sensor 3 (Big Toe)']
    
    temp_img = frame.copy()
    cv2.putText(temp_img, f"Start Time: {start_frame/FS_VIDEO:.1f}s", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    for name in channel_names:
        cv2.putText(temp_img, f"Select: {name}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        r = cv2.selectROI("ROI Selector", temp_img, False, False)
        if r[2] > 0 and r[3] > 0:
            rois.append(r)
            cv2.rectangle(temp_img, (int(r[0]), int(r[1])), (int(r[0]+r[2]), int(r[1]+r[3])), (0,255,0), 2)
        else:
            rois.append(None)
    cv2.destroyAllWindows()

    # 循环读取数据
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    raw_data = np.zeros((num_process, 3))
    
    print("🚀 开始逐帧处理...")
    for i in range(num_process):
        ret, frm = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
        
        for ch, roi in enumerate(rois):
            if roi:
                x, y, w, h = roi
                raw_data[i, ch] = np.mean(gray[y:y+h, x:x+w])
    
    cap.release()

    # --- 2. 绘图部分 (核心修改：红叉标记) ---
    time_offset_base = start_sec if start_sec else 0
    t_axis = np.arange(len(raw_data)) / FS_VIDEO + time_offset_base
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    styles = [('b', '--'), ('r', ':'), ('#ff7f0e', '-')]
    
    # 专门用来存 Sensor 1 的数据，给红叉用
    sensor1_idx = 0 
    s1_norm = None
    s1_filt = None

    for ch in range(3):
        if rois[ch] is None: continue
        
        sig = raw_data[:, ch]
        # 处理
        norm_sig = z_score(sig)
        filt_sig = z_score(apply_filter(sig, FS_VIDEO, CUTOFF_POF, ORDER))
        
        # 如果是 Sensor 1，把曲线存下来
        if ch == sensor1_idx:
            s1_norm = norm_sig
            s1_filt = filt_sig
        
        c, ls = styles[ch]
        axes[0].plot(t_axis, norm_sig, color=c, linestyle=ls, label=channel_names[ch], alpha=0.6)
        axes[1].plot(t_axis, filt_sig, color=c, linestyle=ls, label=channel_names[ch], linewidth=1.5)

    # === 这里是改动：画红叉 (Red Cross Markers) ===
    if s1_norm is not None:
        # 1. 筛选时间范围内的触发点
        valid_triggers = []
        for t in fsr_triggers:
            adj_t = t + TIME_OFFSET
            if t_axis[0] <= adj_t <= t_axis[-1]:
                valid_triggers.append(adj_t)
        
        valid_triggers = np.array(valid_triggers)
        
        if len(valid_triggers) > 0:
            # 2. 插值计算 Y 轴位置 (确保红叉正好钉在 Sensor 1 曲线上)
            y_raw = np.interp(valid_triggers, t_axis, s1_norm)
            y_filt = np.interp(valid_triggers, t_axis, s1_filt)
            
            # 3. 绘制红叉
            axes[0].scatter(valid_triggers, y_raw, color='red', marker='x', s=100, linewidth=2.5, zorder=10, label='FSR Trigger')
            axes[1].scatter(valid_triggers, y_filt, color='red', marker='x', s=100, linewidth=2.5, zorder=10, label='FSR Trigger')
            print(f"📍 已在 Sensor 1 上标记 {len(valid_triggers)} 个触发点")
    
    # 美化
    axes[0].set_title(f'原始信号 (Z-Score) - 红色❌为 FSR 触发点')
    axes[1].set_title(f'滤波信号 (LPF {CUTOFF_POF}Hz)')
    axes[1].set_xlabel('时间 (s)')
    
    # 锁定 X 轴
    axes[0].set_xlim(t_axis[0], t_axis[-1])
    axes[1].set_xlim(t_axis[0], t_axis[-1])
    
    for ax in axes:
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    triggers = get_fsr_triggers(FSR_CSV_PATH, FS_FSR)
    process_clipped_video(VIDEO_PATH, triggers, CLIP_START, CLIP_END)