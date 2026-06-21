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
INPUT_DIR = os.path.join(pof_config.CALIB_DIR, 'videos')      # 存放标定视频的文件夹
OUTPUT_CSV = os.path.join(pof_config.CALIB_DIR, 'calibration_summary.csv') # 输出的汇总表格名称

# 去头掐尾比例：剔除前 15% 和后 15% 的帧，只取中间 70% 的稳定段
TRIM_RATIO = 0.15 
# ===========================================

def extract_calibration_data():
    # 1. 检查文件夹
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 找不到文件夹 '{INPUT_DIR}'，请新建并把视频放进去。")
        return

    video_files = glob.glob(os.path.join(INPUT_DIR, '*.mp4'))
    if len(video_files) == 0:
        print(f"❌ 文件夹 '{INPUT_DIR}' 中没有找到 mp4 视频。")
        return

    print(f"🔍 共找到 {len(video_files)} 个标定视频准备处理。\n")

    # 2. 从第一个视频中框选 Heel 的 ROI (因为是固定机位，框一次全通用)
    print("👉 请在弹出的第一帧画面中，框选脚后跟 (Heel) 区域，按回车确认。")
    cap = cv2.VideoCapture(video_files[0])
    ret, first_frame = cap.read()
    if not ret:
        print("❌ 无法读取第一个视频。")
        return
        
    roi = cv2.selectROI("Select Heel ROI for ALL videos", first_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Heel ROI for ALL videos")
    cap.release()

    if roi[2] == 0 or roi[3] == 0:
        print("⚠️ 未选择有效区域，程序退出。")
        return
    
    x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    print(f"✅ 已记录 Heel 区域坐标: x={x}, y={y}, w={w}, h={h}\n")

    # 3. 批量处理每个视频
    results = []

    for idx, video_path in enumerate(video_files):
        video_name = os.path.basename(video_path)
        print(f"▶️ [{idx+1}/{len(video_files)}] 正在处理: {video_name} ...", end="")
        
        cap = cv2.VideoCapture(video_path)
        intensities = []
        
        # 逐帧读取并计算光强
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 提取框选区域的平均亮度
            val = np.mean(gray[y:y+h, x:x+w])
            intensities.append(val)
            
        cap.release()

        # 4. 去头掐尾，计算稳定段平均值
        total_frames = len(intensities)
        if total_frames < 10:
            print(f" ⚠️ 视频太短，跳过。")
            continue
            
        trim_len = int(total_frames * TRIM_RATIO)
        # 切片提取中间部分
        stable_intensities = intensities[trim_len : total_frames - trim_len]
        
        # 计算该视频的最终平均光强
        avg_intensity = np.mean(stable_intensities)
        # 可选：也可以计算一下标准差，如果标准差太大说明这段标定数据踩得不稳
        std_intensity = np.std(stable_intensities)
        
        results.append({
            'Video_Name': video_name,
            'Avg_Intensity_pt': round(avg_intensity, 4),
            'Std_Dev': round(std_intensity, 4), # 标准差越小越好
            'Analyzed_Frames': len(stable_intensities)
        })
        print(f" 完成! 平均光强: {avg_intensity:.2f}")

    # 5. 保存结果
    df = pd.DataFrame(results)
    
    # 按照视频名称进行简单的字母排序，方便你对比
    df = df.sort_values(by='Video_Name').reset_index(drop=True)
    
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')
    print("\n🎉 所有标定视频处理完毕！")
    print(f"💾 汇总数据已保存为: {OUTPUT_CSV}")
    print("\n--- 结果预览 ---")
    print(df.head(10))

if __name__ == "__main__":
    extract_calibration_data()