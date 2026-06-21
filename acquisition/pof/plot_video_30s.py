# --- POF project: portable path resolution (auto-added) ---
import os, sys
_pof_root = os.path.dirname(os.path.abspath(__file__))
while _pof_root != os.path.dirname(_pof_root) and not os.path.isfile(os.path.join(_pof_root, 'config.py')):
    _pof_root = os.path.dirname(_pof_root)
if _pof_root not in sys.path:
    sys.path.insert(0, _pof_root)
import config as pof_config
# --- end auto-added header ---
"""
对 Video_Data 里 3 段实验视频前 30 s 的光强信号做可视化
========================================================
逻辑沿用 light_to_csv.py：
  - 第 1 帧手动框选 3 个 ROI（Heel / 5th Meta / Big Toe）
  - 灰度均值作为该通道的光强
  - 多视频复用同一组 ROI（机位固定）

提取结果同时存到 Video_CSV_Data/<videoname>_first30s.csv，下次直接读 CSV，跳过抽帧。
"""
import os
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================= 配置 =================
HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = pof_config.VIDEO_RAW
CSV_DIR   = pof_config.POF_RAW
T_WINDOW  = 30.0  # 秒

# 三段实验视频（已知前缀）；如需改为别的就在这里改
VIDEO_PATTERNS = [
    "VID_20260507_213036.mp4",
    "VID_20260507_213441.mp4",
    "VID_20260507_213759.mp4",
]

CHANNEL_NAMES = ["Sensor_1_Heel", "Sensor_2_5th_Meta", "Sensor_3_Big_Toe"]
CHANNEL_COLOR = {
    "Sensor_1_Heel":     "#d62728",
    "Sensor_2_5th_Meta": "#2ca02c",
    "Sensor_3_Big_Toe":  "#1f77b4",
}


def select_rois(first_frame, video_name):
    """让用户依次框 3 个 ROI。"""
    canvas = first_frame.copy()
    rois = []
    for i, name in enumerate(CHANNEL_NAMES):
        tmp = canvas.copy()
        cv2.putText(tmp, f"Select ROI {i+1}/3: {name}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        r = cv2.selectROI(f"ROI for {video_name}", tmp,
                          fromCenter=False, showCrosshair=True)
        if r[2] > 0 and r[3] > 0:
            rois.append(tuple(int(v) for v in r))
            cv2.rectangle(canvas,
                          (int(r[0]), int(r[1])),
                          (int(r[0]+r[2]), int(r[1]+r[3])),
                          (0, 255, 0), 2)
            cv2.putText(canvas, name, (int(r[0]), int(r[1])-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            rois.append(None)
    cv2.destroyAllWindows()
    return rois


def extract_first_window(video_path, rois, t_window):
    """读视频前 t_window 秒，返回 DataFrame。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频 {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(round(fps * t_window))

    rows = []
    for i in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rec = {"Frame": i, "Time_s": round(i / fps, 6)}
        for roi, name in zip(rois, CHANNEL_NAMES):
            if roi is None:
                rec[name] = np.nan
            else:
                x, y, w, h = roi
                rec[name] = float(np.mean(gray[y:y+h, x:x+w]))
        rows.append(rec)
    cap.release()
    return pd.DataFrame(rows), fps


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    video_paths = []
    for pat in VIDEO_PATTERNS:
        p = os.path.join(VIDEO_DIR, pat)
        if os.path.exists(p):
            video_paths.append(p)
        else:
            print(f"⚠️ 找不到 {pat}")
    if not video_paths:
        print("❌ 没找到任何目标视频")
        return
    print(f"✅ 共 {len(video_paths)} 段视频要处理")

    # 1. 第一段视频画 ROI（机位固定，所有视频复用）
    cap = cv2.VideoCapture(video_paths[0])
    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        print("❌ 读取第一帧失败"); return

    print("\n👉 请在弹出的窗口里依次框选 3 个 ROI（按回车/空格确认）")
    rois = select_rois(first_frame, os.path.basename(video_paths[0]))
    print(f"   ROIs = {rois}")

    # 2. 逐视频提取前 30 s
    dfs = []
    for vp in video_paths:
        name = os.path.splitext(os.path.basename(vp))[0]
        csv_path = os.path.join(CSV_DIR, f"{name}_first30s.csv")
        if os.path.exists(csv_path):
            print(f"\n📂 复用已有 CSV: {os.path.basename(csv_path)}")
            df = pd.read_csv(csv_path)
            fps = None
        else:
            print(f"\n🎬 提取 {os.path.basename(vp)} 前 {T_WINDOW:.0f}s...")
            df, fps = extract_first_window(vp, rois, T_WINDOW)
            df.to_csv(csv_path, index=False, encoding="utf-8")
            print(f"   ✅ {len(df)} 行 @ {fps:.2f} fps -> {os.path.basename(csv_path)}")
        dfs.append((name, df, fps))

    # 3. 绘图：n 行 × 1 列，每行 3 通道叠在一起
    n = len(dfs)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.0 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, (name, df, fps) in zip(axes, dfs):
        for ch in CHANNEL_NAMES:
            ax.plot(df["Time_s"], df[ch],
                    color=CHANNEL_COLOR[ch],
                    linewidth=0.9,
                    label=ch)
        title = name
        if fps: title += f"  ({fps:.1f} fps)"
        ax.set_title(title)
        ax.set_ylabel("Light intensity (gray)")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Time (s)")
    plt.suptitle(f"POF 三通道光强  前 {T_WINDOW:.0f} s", fontsize=13, y=1.0)
    plt.tight_layout()

    out_png = os.path.join(CSV_DIR, "video_pof_first30s.png")
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    print(f"\n📊 已保存图片: {out_png}")
    plt.show()


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    main()
