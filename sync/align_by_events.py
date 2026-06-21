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
基于 HS/TO 事件的 FSR <-> IMU 对齐 + 可视化.

用法:
    python align_by_events.py                  # 自动找最新文件 + 自动求 tau
    python align_by_events.py --offset -0.40   # 手动 tau, 跳过自动搜索
    python align_by_events.py --save           # 保存合并 CSV
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from imu_gait_events import (
    compute_jerk, detect_imu_events, detect_fsr_events, align_by_events,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
FSR_DIR        = pof_config.FSR_RAW
IMU_DIR        = pof_config.IMU_RAW

FILE_L_SHANK_GLOB = "L_Shank_*.csv"
FILE_R_SHANK_GLOB = "R_Shank_*.csv"

# Otsu 自动阈值
AUTO_THR       = True
# ============================================================


def latest_by_glob(folder, pattern):
    files = glob.glob(os.path.join(folder, pattern))
    return max(files, key=os.path.getmtime) if files else None


def otsu_threshold(x, nbins=128):
    x = np.asarray(x, dtype=float)
    lo, hi = np.percentile(x, [1, 99])
    if hi - lo < 1e-6:
        return float(lo)
    hist, edges = np.histogram(x, bins=nbins, range=(lo, hi))
    p = hist.astype(float) / hist.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_T = mu[-1]
    denom = omega * (1 - omega); denom[denom == 0] = 1e-12
    sigma_b2 = (mu_T * omega - mu) ** 2 / denom
    return float(centers[np.argmax(sigma_b2)])


def load_fsr(path):
    df = pd.read_csv(path)
    df["t"] = df["timestamp"] - df["timestamp"].iloc[0]
    fs = 1.0 / np.median(np.diff(df["t"]))
    return df, fs


def load_imu(path):
    df = pd.read_csv(path).rename(columns={
        "Time(s)": "t",
        "Acc_X(g)": "Ax", "Acc_Y(g)": "Ay", "Acc_Z(g)": "Az",
        "Gyr_X(rad/s)": "Gx", "Gyr_Y(rad/s)": "Gy", "Gyr_Z(rad/s)": "Gz",
    })
    # 剔除全零启动样本
    mag = df[["Ax","Ay","Az","Gx","Gy","Gz"]].abs().sum(axis=1)
    df = df.loc[mag > 1e-6].reset_index(drop=True)
    df["t"] = df["t"] - df["t"].iloc[0]
    fs = 1.0 / np.median(np.diff(df["t"]))
    return df, fs


def fsr_thr(df):
    cols = ["L_toe", "L_heel", "R_toe", "R_heel"]
    if AUTO_THR:
        return {c: otsu_threshold(df[c].to_numpy()) for c in cols}
    return {"L_toe":5000, "L_heel":3000, "R_toe":4000, "R_heel":4000}


# ---------------- 绘图 ---------------- #

def plot_results(fsr, imu_L, imu_R, thr, tau,
                 ev_fsr_L, ev_imu_L, ev_fsr_R, ev_imu_R,
                 imu_L_dbg, imu_R_dbg,
                 loss=None, save=None):
    fig, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=False)
    t_fsr = fsr["t"].to_numpy()

    # 1) FSR raw + HS/TO 事件
    ax = axes[0]
    cols = {"L_toe": "#1f77b4", "L_heel": "#ff7f0e",
            "R_toe": "#2ca02c", "R_heel": "#d62728"}
    for c, col in cols.items():
        ax.plot(t_fsr, fsr[c], color=col, lw=0.7, label=c)
    for t_ev in ev_fsr_L["t_HS"]:
        ax.axvline(t_ev, color="#ff7f0e", ls="-",  alpha=0.5, lw=0.8)
    for t_ev in ev_fsr_L["t_TO"]:
        ax.axvline(t_ev, color="#1f77b4", ls="--", alpha=0.5, lw=0.8)
    ax.set_title("FSR raw + 事件 (橙实线=L_HS, 蓝虚线=L_TO)")
    ax.legend(ncol=4, fontsize=8, loc="upper right"); ax.grid(alpha=0.3)

    # 2) L_Shank Jerk + 事件 (对齐后时间轴)
    ax = axes[1]
    t_J = imu_L_dbg["t"] + tau
    ax.plot(t_J, imu_L_dbg["J"],  color="gray", lw=0.5, alpha=0.5, label="L_Shank Jerk")
    ax.plot(t_J, imu_L_dbg["Js"], color="C0",  lw=1.0,            label="L_Shank Jerk 平滑")
    ax.plot(t_J[imu_L_dbg["peaks_idx"]],
            imu_L_dbg["Js"][imu_L_dbg["peaks_idx"]],
            "kx", ms=6, label="峰值候选")
    for t_ev in ev_imu_L["t_HS"] + tau:
        ax.axvline(t_ev, color="r", ls="-",  alpha=0.6, lw=0.8)
    for t_ev in ev_imu_L["t_TO"] + tau:
        ax.axvline(t_ev, color="b", ls="--", alpha=0.6, lw=0.8)
    ax.set_title(f"L_Shank Jerk (红=HS, 蓝=TO)  事件: HS×{len(ev_imu_L['t_HS'])}  TO×{len(ev_imu_L['t_TO'])}")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)

    # 3) L_Shank Gy (mid-swing 参考)
    ax = axes[2]
    ax.plot(imu_L["t"] + tau, imu_L["Gy"], color="C0", lw=0.7, label="L_Shank Gy")
    ax.plot(imu_L_dbg["t_MS"] + tau,
            imu_L["Gy"].to_numpy()[imu_L_dbg["ms_idx"]],
            "ko", ms=4, label="Mid-swing")
    ax.set_title("L_Shank Gy + Mid-swing 参考点")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)

    # 4) HS 事件叠加比较 (核心验证)
    ax = axes[3]
    ax.scatter(ev_fsr_L["t_HS"], np.ones_like(ev_fsr_L["t_HS"]) * 1.0,
               marker="v", color="#ff7f0e", s=60, label="FSR L_HS")
    ax.scatter(ev_imu_L["t_HS"] + tau, np.ones_like(ev_imu_L["t_HS"]) * 0.8,
               marker="^", color="r", s=60, label="IMU L_HS (shifted)")
    ax.scatter(ev_fsr_L["t_TO"], np.ones_like(ev_fsr_L["t_TO"]) * 0.5,
               marker="v", color="#1f77b4", s=60, label="FSR L_TO")
    ax.scatter(ev_imu_L["t_TO"] + tau, np.ones_like(ev_imu_L["t_TO"]) * 0.3,
               marker="^", color="b", s=60, label="IMU L_TO (shifted)")
    title4 = f"事件对齐总览  tau = {tau:+.3f} s"
    if loss is not None:
        title4 += f"   中位匹配误差 = {loss*1000:.0f} ms"
    ax.set_title(title4)
    ax.set_yticks([0.3, 0.5, 0.8, 1.0])
    ax.set_yticklabels(["IMU TO", "FSR TO", "IMU HS", "FSR HS"])
    ax.set_xlim(t_fsr[0], t_fsr[-1])
    ax.legend(loc="upper right", fontsize=8, ncol=4); ax.grid(alpha=0.3)

    # 5) 双腿对照
    ax = axes[4]
    ax.plot(t_fsr, fsr["L_heel"].to_numpy() / fsr["L_heel"].max(),
            color="#ff7f0e", lw=0.7, label="FSR L_heel")
    ax.plot(t_fsr, fsr["R_heel"].to_numpy() / fsr["R_heel"].max(),
            color="#d62728", lw=0.7, label="FSR R_heel")
    gy_L = imu_L["Gy"].to_numpy() / (np.abs(imu_L["Gy"]).max() + 1e-12)
    gy_R = imu_R["Gy"].to_numpy() / (np.abs(imu_R["Gy"]).max() + 1e-12)
    ax.plot(imu_L["t"] + tau, gy_L, color="#1f77b4", lw=0.7, alpha=0.8, label="L_Shank Gy")
    ax.plot(imu_R["t"] + tau, gy_R, color="#2ca02c", lw=0.7, alpha=0.8, label="R_Shank Gy")
    ax.set_title("对齐后总览 (双腿)")
    ax.set_xlabel("time (s), FSR frame")
    ax.legend(loc="upper right", fontsize=8, ncol=4); ax.grid(alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120)
        print(f"  图已保存: {save}")
    plt.show()


# ---------------- main ---------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsr", default=None)
    ap.add_argument("--imu-l", default=None)
    ap.add_argument("--imu-r", default=None)
    ap.add_argument("--offset", type=float, default=None,
                    help="手动 tau (s), 跳过自动事件匹配")
    ap.add_argument("--max-lag", type=float, default=10.0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    fsr_path = args.fsr   or latest_by_glob(FSR_DIR, "FSRrec_*.csv")
    l_path   = args.imu_l or latest_by_glob(IMU_DIR, FILE_L_SHANK_GLOB) \
                         or latest_by_glob(IMU_DIR, "Left_Foot_*.csv")
    r_path   = args.imu_r or latest_by_glob(IMU_DIR, FILE_R_SHANK_GLOB) \
                         or latest_by_glob(IMU_DIR, "Left_Shank_*.csv")
    miss = [p for p in [fsr_path, l_path, r_path] if not p or not os.path.isfile(p)]
    if miss:
        print("缺文件:", miss); sys.exit(1)

    print("[Load]")
    fsr, _ = load_fsr(fsr_path);                     print(f"  FSR     {os.path.basename(fsr_path)}")
    imu_L, fs_L = load_imu(l_path);                  print(f"  L_Shank {os.path.basename(l_path)}  fs~{fs_L:.1f}Hz")
    imu_R, fs_R = load_imu(r_path);                  print(f"  R_Shank {os.path.basename(r_path)}  fs~{fs_R:.1f}Hz")

    thr = fsr_thr(fsr)
    print(f"  FSR thr: { {k: round(v) for k, v in thr.items()} }")

    # 事件检测
    print("[Events]")
    ev_fsr_L = detect_fsr_events(fsr, thr, side="L")
    ev_fsr_R = detect_fsr_events(fsr, thr, side="R")
    imu_L_dbg = detect_imu_events(imu_L, fs_L)
    imu_R_dbg = detect_imu_events(imu_R, fs_R)
    ev_imu_L = {"t_HS": imu_L_dbg["t_HS"], "t_TO": imu_L_dbg["t_TO"]}
    ev_imu_R = {"t_HS": imu_R_dbg["t_HS"], "t_TO": imu_R_dbg["t_TO"]}
    print(f"  FSR  L: HS×{len(ev_fsr_L['t_HS'])}  TO×{len(ev_fsr_L['t_TO'])}")
    print(f"  FSR  R: HS×{len(ev_fsr_R['t_HS'])}  TO×{len(ev_fsr_R['t_TO'])}")
    print(f"  IMU  L: HS×{len(ev_imu_L['t_HS'])}  TO×{len(ev_imu_L['t_TO'])}  MS×{len(imu_L_dbg['t_MS'])}  (Gy_sign={imu_L_dbg['gy_sign']:+d})")
    print(f"  IMU  R: HS×{len(ev_imu_R['t_HS'])}  TO×{len(ev_imu_R['t_TO'])}  MS×{len(imu_R_dbg['t_MS'])}  (Gy_sign={imu_R_dbg['gy_sign']:+d})")

    # 对齐: 用左腿 HS 事件 (最稳)
    if args.offset is not None:
        tau, loss = args.offset, None
        print(f"[Align] 手动 tau = {tau:+.3f} s")
    else:
        tau, loss, _, _ = align_by_events(
            ev_fsr_L["t_HS"], ev_imu_L["t_HS"],
            search_range=(-args.max_lag, args.max_lag), step=0.005)
        print(f"[Align] 自动 tau = {tau:+.3f} s   中位 HS 匹配误差 = {loss*1000:.0f} ms")
        if loss is not None and loss > 0.15:
            print("  [WARN] 误差较大, 检查事件检测是否漏检/误检")

    plot_results(fsr, imu_L, imu_R, thr, tau,
                 ev_fsr_L, ev_imu_L, ev_fsr_R, ev_imu_R,
                 imu_L_dbg, imu_R_dbg, loss=loss)

    if args.save:
        base = os.path.splitext(os.path.basename(fsr_path))[0]
        out  = os.path.join(pof_config.PROCESSED_DIR, f"aligned_evt_{base}.csv")
        # 直接复用 align_fsr_imu.py 的合并逻辑
        from align_fsr_imu import save_aligned_merge
        save_aligned_merge(fsr, imu_L, imu_R, tau, out)


if __name__ == "__main__":
    main()
