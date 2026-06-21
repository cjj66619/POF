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
检验视频帧率是否稳定（VFR / CFR / 掉帧）
读取 ffprobe 输出的 pts_time（每行一个时间戳，单位秒）。
"""
import os
import sys
import numpy as np

PTS_CSV = os.path.join(pof_config.IMU_RAW, "test_frame_pts.csv")
TARGET_FPS = 120.0

def main():
    pts = []
    # PowerShell 的 > 重定向产物常为 UTF-16 LE BOM，做兼容
    with open(PTS_CSV, "rb") as fb:
        raw = fb.read()
    if raw[:2] == b"\xff\xfe":
        text = raw.decode("utf-16-le", errors="ignore")
    elif raw[:2] == b"\xfe\xff":
        text = raw.decode("utf-16-be", errors="ignore")
    elif raw[:3] == b"\xef\xbb\xbf":
        text = raw[3:].decode("utf-8", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")
    import io
    f = io.StringIO(text)
    if True:
        for line in f:
            line = line.strip().rstrip(",")
            if not line: continue
            try:
                pts.append(float(line))
            except ValueError:
                pass
    pts = np.array(pts)
    pts.sort()
    n = len(pts)
    if n < 2:
        print("帧数过少"); return

    duration = pts[-1] - pts[0]
    avg_fps = (n - 1) / duration

    dt = np.diff(pts) * 1000.0   # ms
    target_dt = 1000.0 / TARGET_FPS   # 8.333 ms

    print("=" * 60)
    print(f"📁 文件: {os.path.basename(PTS_CSV)}")
    print(f"🎞 总帧数: {n}")
    print(f"⏱ 时长: {duration:.3f} s")
    print(f"📐 平均 fps: {avg_fps:.3f}  (目标 {TARGET_FPS})")
    print("=" * 60)
    print(f"\n帧间隔 Δt (ms) 统计  [理想 = {target_dt:.3f}]")
    print(f"  均值      : {dt.mean():.4f}")
    print(f"  中位数    : {np.median(dt):.4f}")
    print(f"  标准差    : {dt.std():.4f}")
    print(f"  最小      : {dt.min():.4f}")
    print(f"  最大      : {dt.max():.4f}")
    print(f"  P1 / P99  : {np.percentile(dt, 1):.4f}  /  {np.percentile(dt, 99):.4f}")

    # 区间分布
    bins = [0, 6, 7.5, 8.0, 8.5, 9.0, 10, 13, 17, 25, 50, 1000]
    hist, edges = np.histogram(dt, bins=bins)
    print("\nΔt 分布:")
    for i, c in enumerate(hist):
        if c == 0: continue
        pct = 100 * c / len(dt)
        print(f"  [{edges[i]:5.2f} – {edges[i+1]:5.2f}) ms : {c:6d}  ({pct:5.2f}%)")

    # 异常帧
    drop_thresh = target_dt * 1.7   # 14.2ms 以上视为掉一帧
    big_drops = np.where(dt > drop_thresh)[0]
    print(f"\n⚠️  Δt > {drop_thresh:.2f} ms 的帧间隔（疑似掉帧）: {len(big_drops)} 个")
    if len(big_drops) > 0 and len(big_drops) <= 30:
        for i in big_drops:
            n_skip = round(dt[i] / target_dt) - 1
            print(f"    frame#{i+1}-{i+2}  Δt={dt[i]:.2f} ms  (~少 {n_skip} 帧, t={pts[i]:.2f}s)")
    elif len(big_drops) > 30:
        print(f"    （只显示前 10 个）")
        for i in big_drops[:10]:
            n_skip = round(dt[i] / target_dt) - 1
            print(f"    frame#{i+1}-{i+2}  Δt={dt[i]:.2f} ms  (~少 {n_skip} 帧, t={pts[i]:.2f}s)")

    # 综合判断
    print("\n" + "=" * 60)
    jitter_ratio = dt.std() / target_dt
    drop_ratio = len(big_drops) / len(dt)
    if abs(avg_fps - TARGET_FPS) < 1.0 and dt.std() < 1.0 and drop_ratio < 0.001:
        print("✅ 帧率非常稳定 (CFR-like)，可直接按 1/120 等距网格用")
    elif abs(avg_fps - TARGET_FPS) < 2.0 and drop_ratio < 0.005:
        print("🟡 平均帧率接近 120，但有 VFR 抖动；建议分析时用真实 PTS 而不是 frame_idx/120")
    else:
        print("🔴 帧率不稳 / 掉帧明显，需要降低帧率重录或增强光照")
    print("=" * 60)


if __name__ == "__main__":
    main()
