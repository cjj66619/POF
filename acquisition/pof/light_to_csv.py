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
import os
import glob

# ================= 配置区域 =================
# 现在这里可以填写文件夹路径，也可以直接填写具体的视频文件路径
INPUT_PATH = r"D:\Desktop\POF\POF_IMU_GaitPhase\POF_IMU_GaitPhase\data\raw\video"        # 示例1：'Video_Data' (文件夹)
                                  # 示例2：'Video_Data/test.mp4' (单个文件)
OUTPUT_DIR = pof_config.POF_RAW     # 输出 CSV 文件夹

CHANNEL_NAMES = ['Sensor_1_Heel', 'Sensor_2_5th_Meta', 'Sensor_3_Big_Toe']
# ===========================================

def batch_process_videos():
    # 1. 检查并创建输出文件夹
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"📁 已创建输出文件夹: {OUTPUT_DIR}")

    # 2. 智能识别输入是文件还是文件夹
    video_files = []
    if os.path.isfile(INPUT_PATH):
        # 如果是单文件，检查后缀
        if INPUT_PATH.lower().endswith('.mp4'):
            video_files = [INPUT_PATH]
        else:
            print(f"❌ 文件 {INPUT_PATH} 不是支持的 .mp4 视频文件。")
            return
    elif os.path.isdir(INPUT_PATH):
        # 如果是文件夹，获取所有 mp4
        video_files = glob.glob(os.path.join(INPUT_PATH, '*.mp4'))
    else:
        print(f"❌ 找不到路径: {INPUT_PATH}，请检查配置是否正确。")
        return

    if len(video_files) == 0:
        print(f"❌ 未找到任何可处理的 .mp4 视频文件。")
        return

    print(f"🔍 共找到 {len(video_files)} 个视频文件准备处理。\n")

    # 3. 询问是否复用 ROI (框选区域) - 仅在多个视频时询问
    reuse_roi = False
    if len(video_files) > 1:
        print("💡 提问：你的实验视频是在固定机位下录制的吗？")
        print("   输入 'y' : 只需要为第一个视频画框，后续所有视频自动使用相同位置 (推荐)")
        print("   输入 'n' : 为每个视频单独画框")
        choice = input("请输入 (y/n) 并按回车 [默认 y]: ").strip().lower()
        reuse_roi = False if choice == 'n' else True

    saved_rois = None # 用于保存第一次画的框

    # 4. 循环处理每一个视频
    for file_idx, video_path in enumerate(video_files):
        # 提取文件名 (不带路径和后缀)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        csv_filename = f"{base_name}.csv"
        csv_path = os.path.join(OUTPUT_DIR, csv_filename)

        print("-" * 50)
        print(f"▶️ [{file_idx + 1}/{len(video_files)}] 正在处理: {base_name}.mp4")

        # 如果 CSV 已经存在，可以选择跳过（方便中断后继续运行）
        if os.path.exists(csv_path):
            print(f"   ⏩ {csv_filename} 已存在，跳过提取。")
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"   ❌ 无法打开视频，跳过。")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or np.isnan(fps): fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ret, first_frame = cap.read()
        if not ret:
            print("   ❌ 无法读取视频第一帧，跳过。")
            cap.release()
            continue

        # --- 处理 ROI 框选 ---
        current_rois = []
        
        # 决定是要求用户画框，还是使用之前保存的框
        if reuse_roi and saved_rois is not None:
            current_rois = saved_rois
            print("   ✅ 自动套用之前保存的 3 个选框位置。")
        else:
            print("   👉 请依次框选 3 个区域 (按回车或空格确认，按 c 取消当前框):")
            canvas = first_frame.copy()
            for i, name in enumerate(CHANNEL_NAMES):
                cv2.putText(canvas, f"Select: {name}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                r = cv2.selectROI(f"Select ROIs for {base_name}", canvas, fromCenter=False, showCrosshair=True)
                
                if r[2] > 0 and r[3] > 0:
                    current_rois.append((int(r[0]), int(r[1]), int(r[2]), int(r[3])))
                    cv2.rectangle(canvas, (int(r[0]), int(r[1])), 
                                  (int(r[0])+int(r[2]), int(r[1])+int(r[3])), (0, 255, 0), 2)
                else:
                    current_rois.append(None)
            cv2.destroyWindow(f"Select ROIs for {base_name}")
            
            # 如果选择了复用，把这次画的框存下来给后面用
            if reuse_roi:
                saved_rois = current_rois

        # --- 逐帧提取数据 ---
        raw_data_list = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # 确保从头开始
        
        print(f"   🚀 正在提取数据 (共 {total_frames} 帧)...", end='')
        
        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret: break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            time_sec = i / fps 
            
            frame_data = {
                'Frame': i,
                'Time_s': round(time_sec, 4)
            }
            
            for ch_idx, roi in enumerate(current_rois):
                col_name = CHANNEL_NAMES[ch_idx]
                if roi is not None:
                    x, y, w, h = roi
                    intensity = np.mean(gray[y:y+h, x:x+w])
                    frame_data[col_name] = round(intensity, 4)
                else:
                    frame_data[col_name] = np.nan 
                    
            raw_data_list.append(frame_data)

        cap.release()
        
        # --- 保存为 CSV ---
        df = pd.DataFrame(raw_data_list)
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"\n   💾 已保存: {csv_filename}")

    print("\n🎉 所有视频处理完毕！请前往目标文件夹查看结果。")

if __name__ == "__main__":
    batch_process_videos()