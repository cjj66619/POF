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
FSR + IMU 离线对齐与可视化

自动用左腿 FSR 的 "摆动指示" 与 左小腿 IMU 的 |Gyr_Y| 包络做互相关,
估计 IMU 时间轴相对 FSR 时间轴的偏移 tau.

用法:
    python align_fsr_imu.py                     # 自动找最新 FSR/IMU 文件
    python align_fsr_imu.py --offset 3.2        # 手动指定偏移(s), 跳过自动互相关
    python align_fsr_imu.py --fsr <path> --imu-shank <path> --imu-foot <path>

输出:
    aligned_<timestamp>.csv    (可选 --save)
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
#                     用户配置区
# ============================================================
FSR_DIR        = pof_config.FSR_RAW
IMU_DIR        = pof_config.IMU_RAW

# --- IMU 文件名匹配 ---
# 现在文件已按实物位置改名: L_Shank_*.csv / R_Shank_*.csv
# 旧文件 (Left_Foot/Left_Shank 命名) 也兼容
FILE_L_SHANK_GLOB = "L_Shank_*.csv"     # 左小腿外侧 IMU
FILE_R_SHANK_GLOB = "R_Shank_*.csv"     # 右小腿外侧 IMU

COMMON_FS      = 100.0         # 对齐用重采样频率 (Hz)
MAX_LAG_S      = 15.0          # 互相关搜索范围 (±秒)
SMOOTH_HZ      = 3.0           # IMU |Gyr_Y| 低通截止频率, 提取包络

# FSR 二值化阈值 (沿用 fsr_offline_analyze 里同样的 Otsu 逻辑)
AUTO_THR       = True
# 如需手动:
THR_LTOE       = 5000
THR_LHEEL      = 3000
THR_RTOE       = 4000
THR_RHEEL      = 4000
# ============================================================


# ---------------- 工具函数 ---------------- #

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
    denom = omega * (1 - omega)
    denom[denom == 0] = 1e-12
    sigma_b2 = (mu_T * omega - mu) ** 2 / denom
    return float(centers[np.argmax(sigma_b2)])


def lowpass(x, fs, fc):
    b, a = butter(4, fc / (fs / 2.0), btype="low")
    return filtfilt(b, a, x)


# ---------------- 数据加载 ---------------- #

def load_fsr(path):
    df = pd.read_csv(path)
    df["t"] = df["timestamp"] - df["timestamp"].iloc[0]
    fs = 1.0 / np.median(np.diff(df["t"]))
    print(f"  [FSR]   {os.path.basename(path)}  "
          f"rows={len(df)}  dur={df['t'].iloc[-1]:.1f}s  fs~{fs:.1f}Hz")
    return df, fs


def load_imu(path):
    df = pd.read_csv(path)
    df = df.rename(columns={
        "Time(s)": "t",
        "Acc_X(g)": "Ax", "Acc_Y(g)": "Ay", "Acc_Z(g)": "Az",
        "Gyr_X(rad/s)": "Gx", "Gyr_Y(rad/s)": "Gy", "Gyr_Z(rad/s)": "Gz",
    })
    if "t" not in df.columns:
        raise ValueError(f"IMU CSV 无 Time(s) 列: {path}")
    # 剔除板载录制启动瞬间的全零样本 (Acc/Gyr 全 0 -> 非真实数据)
    mag = df[["Ax", "Ay", "Az", "Gx", "Gy", "Gz"]].abs().sum(axis=1)
    keep = mag > 1e-6
    n_drop = (~keep).sum()
    df = df.loc[keep].reset_index(drop=True)
    if n_drop:
        print(f"    (剔除启动空样本 {n_drop} 行)")
    df["t"] = df["t"] - df["t"].iloc[0]    # 重置 t=0
    fs = 1.0 / np.median(np.diff(df["t"]))
    print(f"  [IMU]   {os.path.basename(path)}  "
          f"rows={len(df)}  dur={df['t'].iloc[-1]:.1f}s  fs~{fs:.1f}Hz")
    return df, fs


# ---------------- FSR 派生量 ---------------- #

def fsr_thresholds(df):
    if AUTO_THR:
        return {c: otsu_threshold(df[c].to_numpy()) for c in
                ["L_toe", "L_heel", "R_toe", "R_heel"]}
    return {"L_toe": THR_LTOE, "L_heel": THR_LHEEL,
            "R_toe": THR_RTOE, "R_heel": THR_RHEEL}


def fsr_swing_L(df, thr):
    """左脚摆动指示 (二值): L_heel off 且 L_toe off => 1."""
    l_heel = (df["L_heel"].to_numpy() >= thr["L_heel"]).astype(int)
    l_toe  = (df["L_toe"].to_numpy()  >= thr["L_toe"]).astype(int)
    return ((l_heel == 0) & (l_toe == 0)).astype(float)


def fsr_sync_sig(df, fs):
    """
    用于对齐的连续信号: 左脚总压力 L_toe+L_heel, 带低通 + 零均值归一.
    站立期高, 摆动期低; 与 IMU |Gy| 近似反相, 相关性取反号峰值.
    """
    s = df["L_toe"].to_numpy() + df["L_heel"].to_numpy()
    s = s.astype(float)
    try:
        s = lowpass(s, fs, 5.0)
    except Exception:
        pass
    return -(s - s.mean())   # 取反 -> 与 IMU |Gy| 同相 (摆动时大)


# ---------------- IMU 派生量 ---------------- #

def imu_swing_envelope(df, fs, fc=SMOOTH_HZ):
    """小腿 |Gyr_Y| 低通后的包络, 摆动期高."""
    gy = np.abs(df["Gy"].to_numpy())
    try:
        gy = lowpass(gy, fs, fc)
    except Exception:
        pass
    return gy


# ---------------- 对齐核心 ---------------- #

def resample_to_grid(t, v, t_grid):
    """线性插值到 t_grid, 超出范围处填 0."""
    out = np.zeros_like(t_grid)
    mask = (t_grid >= t[0]) & (t_grid <= t[-1])
    out[mask] = np.interp(t_grid[mask], t, v)
    return out


def align_xcorr(t_fsr, s_fsr, t_imu, s_imu, fs=COMMON_FS, max_lag=MAX_LAG_S):
    """
    找 tau 使得 IMU 信号时间轴 + tau 后与 FSR 最相关.
    正 tau 表示 IMU 起得比 FSR 早, 需要把 IMU 时间向后推 tau 才对齐.
    """
    t_end = max(t_fsr[-1], t_imu[-1])
    t_grid = np.arange(0, t_end + 0.5, 1.0 / fs)

    a = resample_to_grid(t_fsr, s_fsr, t_grid)
    b = resample_to_grid(t_imu, s_imu, t_grid)

    # 标准化 (zero-mean + unit-std) 使不同信号可比
    def z(x):
        m = x.mean(); sd = x.std()
        return (x - m) / (sd + 1e-12)
    a = z(a); b = z(b)

    corr = np.correlate(a, b, mode="full")
    lags = (np.arange(len(corr)) - (len(b) - 1)) / fs

    valid = np.abs(lags) <= max_lag
    lags_v = lags[valid]
    corr_v = corr[valid] / len(a)      # normalized score
    idx = np.argmax(corr_v)
    tau = lags_v[idx]
    peak = corr_v[idx]

    # 前 3 个极大值, 便于识别歧义
    order = np.argsort(corr_v)[::-1]
    picked = []
    for k in order:
        if not picked or all(abs(lags_v[k] - lags_v[j]) > 0.5 for j in picked):
            picked.append(k)
        if len(picked) == 3:
            break
    print("  候选峰 (top 3):")
    for rank, k in enumerate(picked, 1):
        print(f"    #{rank}  tau = {lags_v[k]:+.3f} s   corr = {corr_v[k]:.3f}")

    return tau, peak, lags, corr


# ---------------- 绘图 ---------------- #

def plot_all(fsr, imu_L_shank, imu_R_shank, thr, tau,
             lags=None, corr=None, peak=None, save_path=None):
    """
    4 面板:
      1) FSR raw 4 路 + 阈值
      2) FSR L 摆动 vs IMU L_Shank |Gy| 包络  (对齐前)
      3) 同上, IMU 时间轴 + tau           (对齐后)
      4) 对齐后总览: FSR L/R heel + L_Shank Gy + R_Shank Gy
    """
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=False)
    t_fsr = fsr["t"].to_numpy()
    t_L   = imu_L_shank["t"].to_numpy()
    t_R   = imu_R_shank["t"].to_numpy()

    colors = {"L_toe": "#1f77b4", "L_heel": "#ff7f0e",
              "R_toe": "#2ca02c", "R_heel": "#d62728"}

    # --- 面板 1: FSR raw
    ax = axes[0]
    for c in ["L_toe", "L_heel", "R_toe", "R_heel"]:
        ax.plot(t_fsr, fsr[c], color=colors[c], lw=0.8, label=c)
        ax.axhline(thr[c], color=colors[c], ls="--", alpha=0.3)
    ax.set_title("FSR raw + thresholds")
    ax.set_ylabel("ADC")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # --- 面板 2: 对齐前比较
    ax = axes[1]
    s_fsr = fsr_swing_L(fsr, thr)
    fs_L  = 1.0 / np.median(np.diff(t_L))
    s_L   = imu_swing_envelope(imu_L_shank, fs_L)
    s_L_n = s_L / (s_L.max() + 1e-12)
    ax.plot(t_fsr, s_fsr, color="C0", lw=1.2, label="FSR L-swing (binary)")
    ax.plot(t_L, s_L_n, color="C3", lw=1.2, label="L_Shank |Gy| (norm)")
    title2 = "BEFORE align"
    if peak is not None:
        title2 += f"  (auto tau={tau:+.3f}s, corr={peak:.3f})"
    ax.set_title(title2)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # --- 面板 3: 对齐后
    ax = axes[2]
    ax.plot(t_fsr, s_fsr, color="C0", lw=1.2, label="FSR L-swing")
    ax.plot(t_L + tau, s_L_n, color="C3", lw=1.2,
            label=f"L_Shank |Gy| shifted by {tau:+.3f}s")
    ax.set_title("AFTER align  (左腿 FSR vs 左小腿 IMU)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # --- 面板 4: 全量 (双腿)
    ax = axes[3]
    ax.plot(t_fsr, fsr["L_heel"].to_numpy() / fsr["L_heel"].max(),
            color="#ff7f0e", lw=0.9, label="FSR L_heel")
    ax.plot(t_fsr, fsr["R_heel"].to_numpy() / fsr["R_heel"].max(),
            color="#d62728", lw=0.9, label="FSR R_heel")
    gy_L = imu_L_shank["Gy"].to_numpy()
    gy_L_n = gy_L / (np.abs(gy_L).max() + 1e-12)
    ax.plot(t_L + tau, gy_L_n, color="#1f77b4", lw=0.9, alpha=0.8,
            label="L_Shank Gy")
    gy_R = imu_R_shank["Gy"].to_numpy()
    gy_R_n = gy_R / (np.abs(gy_R).max() + 1e-12)
    ax.plot(t_R + tau, gy_R_n, color="#2ca02c", lw=0.9, alpha=0.8,
            label="R_Shank Gy")
    ax.set_title("Aligned overview (both legs)")
    ax.set_xlabel("time (s), FSR frame")
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"  图已保存: {save_path}")
    plt.show()


# ---------------- 合并输出 ---------------- #

def save_aligned_merge(fsr, imu_L_shank, imu_R_shank, tau, out_path):
    """把 IMU 插值到 FSR 时间轴, 输出单一 CSV."""
    t_fsr = fsr["t"].to_numpy()
    out = fsr[["t", "L_toe", "L_heel", "R_toe", "R_heel"]].copy()

    def attach(df, prefix):
        t = df["t"].to_numpy() + tau
        cols = [c for c in ["Ax", "Ay", "Az", "Gx", "Gy", "Gz"] if c in df.columns]
        for c in cols:
            out[f"{prefix}_{c}"] = np.interp(t_fsr, t, df[c].to_numpy(),
                                             left=np.nan, right=np.nan)

    attach(imu_L_shank, "Lshk")
    attach(imu_R_shank, "Rshk")
    out.to_csv(out_path, index=False)
    print(f"  合并 CSV: {out_path}")


# ---------------- main ---------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsr", default=None, help="FSR CSV 路径")
    ap.add_argument("--imu-l", default=None, help="左小腿 IMU CSV (实际是 'Left_Foot_*' 文件)")
    ap.add_argument("--imu-r", default=None, help="右小腿 IMU CSV (实际是 'Left_Shank_*' 文件)")
    ap.add_argument("--offset", type=float, default=None,
                    help="手动 tau (s), 覆盖自动估计")
    ap.add_argument("--max-lag", type=float, default=MAX_LAG_S)
    ap.add_argument("--save", action="store_true",
                    help="保存对齐后合并 CSV")
    ap.add_argument("--session", default=None,
                    help="session folder; default = latest under data/raw/sessions/")
    args = ap.parse_args()

    sess_dir = args.session
    if sess_dir is None:
        _sroot = os.path.join(pof_config.RAW_DIR, "sessions")
        if os.path.isdir(_sroot):
            _c = [os.path.join(_sroot, d) for d in os.listdir(_sroot)
                  if os.path.isdir(os.path.join(_sroot, d))]
            if _c:
                sess_dir = max(_c, key=os.path.getmtime)
    _fsr_dir = sess_dir or FSR_DIR
    _imu_dir = sess_dir or IMU_DIR
    if sess_dir:
        print(f"[session] {sess_dir}")

    fsr_path = args.fsr   or latest_by_glob(_fsr_dir, "FSRrec_*.csv")
    l_path   = args.imu_l or latest_by_glob(_imu_dir, FILE_L_SHANK_GLOB) \
                         or latest_by_glob(_imu_dir, "Left_Foot_*.csv")    # 旧命名回退
    r_path   = args.imu_r or latest_by_glob(_imu_dir, FILE_R_SHANK_GLOB) \
                         or latest_by_glob(_imu_dir, "Left_Shank_*.csv")   # 旧命名回退

    missing = [p for p in [fsr_path, l_path, r_path] if not p or not os.path.isfile(p)]
    if missing:
        print("缺文件:", missing); sys.exit(1)

    print("[Load]")
    fsr, _ = load_fsr(fsr_path)
    print("  (L_Shank 来源文件: '%s')" % os.path.basename(l_path))
    imu_L_shank, fs_L = load_imu(l_path)
    print("  (R_Shank 来源文件: '%s')" % os.path.basename(r_path))
    imu_R_shank, fs_R = load_imu(r_path)

    thr = fsr_thresholds(fsr)
    print(f"  FSR thr: { {k: round(v) for k, v in thr.items()} }")

    fs_fsr_est = 1.0 / np.median(np.diff(fsr["t"].to_numpy()))
    s_fsr_align = fsr_sync_sig(fsr, fs_fsr_est)
    s_imu_align = imu_swing_envelope(imu_L_shank, fs_L)   # 左腿 FSR 对左腿 IMU

    if args.offset is not None:
        tau, peak, lags, corr = args.offset, None, None, None
        print(f"[Align] 手动偏移: tau = {tau:+.3f} s")
    else:
        tau, peak, lags, corr = align_xcorr(
            fsr["t"].to_numpy(), s_fsr_align,
            imu_L_shank["t"].to_numpy(), s_imu_align,
            fs=COMMON_FS, max_lag=args.max_lag)
        print(f"[Align] 自动: tau = {tau:+.3f} s,  归一互相关峰值 = {peak:.3f}")
        if peak is not None and peak < 0.2:
            print("  ⚠️ 互相关峰值较低, 结果可能不可靠, 建议 --offset 手动覆盖")

    plot_all(fsr, imu_L_shank, imu_R_shank, thr, tau,
             lags=lags, corr=corr, peak=peak)

    if args.save:
        base = os.path.splitext(os.path.basename(fsr_path))[0]
        out = os.path.join(pof_config.PROCESSED_DIR, f"aligned_{base}.csv")
        save_aligned_merge(fsr, imu_L_shank, imu_R_shank, tau, out)


if __name__ == "__main__":
    main()
