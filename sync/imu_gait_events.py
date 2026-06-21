"""
从小腿外侧 IMU 检测 HS / TO 事件 (简化 Zhou-2016).

核心:
  1. Jerk = ||d(acc)/dt||
  2. 滑窗平均平滑 J(n)
  3. find_peaks 找 J 的局部最大 -> 事件候选时刻
  4. 用 Shank Gyr_Y 的 mid-swing 极值作参考, 把事件分为:
       - 事件在 mid-swing 之后  -> HS
       - 事件在 mid-swing 之前  -> TO

也提供 FSR 侧 HS/TO 事件提取, 用于跨模态匹配对齐.
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt


# ---------------- 工具 ---------------- #

def _highpass(x, fs, fc=0.5, order=2):
    """二阶高通: 去掉重力 DC 漂移. fc 默认 0.5 Hz (论文 2.3 节)."""
    b, a = butter(order, fc / (fs / 2.0), btype="high")
    return filtfilt(b, a, x)


def _smooth_ma(x, m):
    """简单滑窗平均 (居中)."""
    if m <= 1:
        return x
    k = np.ones(m) / m
    return np.convolve(x, k, mode="same")


# ---------------- IMU 事件 ---------------- #

def compute_jerk(acc_xyz, fs, hp_fc=0.5):
    """
    acc_xyz: N×3 (g 或 m/s²)
    返回合成 Jerk 模长 (单位 = 加速度单位 / s).
    """
    a = np.array(acc_xyz, dtype=float, copy=True)
    for k in range(3):
        a[:, k] = _highpass(a[:, k], fs, hp_fc)
    dt = 1.0 / fs
    j = np.diff(a, axis=0, prepend=a[:1]) / dt
    return np.sqrt((j ** 2).sum(axis=1))


def _pick_gy_sign(gy, min_stride_samples, prom):
    """
    自动判断 Gy 摆动峰是正向还是负向:
    分别找正/负向峰, 哪个峰更多且更等距, 就用哪个方向.
    返回 sign in {+1, -1}.
    """
    pos_peaks, _ = find_peaks( gy, distance=min_stride_samples, prominence=prom)
    neg_peaks, _ = find_peaks(-gy, distance=min_stride_samples, prominence=prom)
    # 选数量多的一方
    if len(pos_peaks) >= len(neg_peaks):
        return +1
    return -1


def detect_imu_events(df_shank, fs,
                      smooth_ms=200,
                      min_event_gap_ms=300,
                      min_stride_ms=800,
                      jerk_height_factor=1.5,
                      ms_prominence_factor=1.0,
                      gy_sign="auto"):
    """
    df_shank : DataFrame  必须含列 t, Ax, Ay, Az, Gx, Gy, Gz
    fs       : 采样率 (Hz)
    gy_sign  : +1 / -1 / "auto"   摆动期 Gy 极值方向

    返回 dict:
       t, J, Js, peaks_idx, ms_idx, gy_sign, t_HS, t_TO, t_MS
    """
    t  = df_shank["t"].to_numpy()
    acc = df_shank[["Ax", "Ay", "Az"]].to_numpy()
    gy  = df_shank["Gy"].to_numpy()

    # 1) jerk + smooth
    J  = compute_jerk(acc, fs)
    Js = _smooth_ma(J, max(1, int(smooth_ms / 1000.0 * fs)))

    # 2) 事件候选 = Js 的局部最大值
    min_gap = int(min_event_gap_ms / 1000.0 * fs)
    thr_height = np.median(Js) * jerk_height_factor
    peaks, _ = find_peaks(Js, distance=min_gap, height=thr_height)

    # 3) mid-swing 参考: 沿"摆动主方向"的 Gy 单向极值
    ms_gap  = int(min_stride_ms / 1000.0 * fs)
    ms_prom = np.std(gy) * ms_prominence_factor
    if gy_sign == "auto":
        gy_sign = _pick_gy_sign(gy, ms_gap, ms_prom)
    gy_used = gy if gy_sign > 0 else -gy
    ms_peaks, _ = find_peaks(gy_used, distance=ms_gap, prominence=ms_prom)

    # 4) 分类: 相邻两个 mid-swing 之间 (lo, hi) 内的 Jerk 峰
    #    生理时序: MS_k (75% cycle) -> HS (100%) -> TO (162%) -> MS_{k+1} (175%)
    #    所以区间内: 最早出现 -> HS (刚落地), 最晚出现 -> TO (即将摆腿)
    t_HS, t_TO = [], []
    if len(ms_peaks) >= 2:
        for k in range(len(ms_peaks) - 1):
            lo, hi = ms_peaks[k], ms_peaks[k + 1]
            in_stride = peaks[(peaks > lo) & (peaks < hi)]
            if len(in_stride) == 0:
                continue
            if len(in_stride) == 1:
                # 单一事件: HS 接近 lo (mid-swing 之后), TO 接近 hi (mid-swing 之前)
                p = in_stride[0]
                if (p - lo) < (hi - p):
                    t_HS.append(t[p])     # 靠近上一次 mid-swing -> 落地
                else:
                    t_TO.append(t[p])     # 靠近下一次 mid-swing -> 推离
                continue
            # 多个事件: 最早 -> HS, 最晚 -> TO
            t_HS.append(t[in_stride[0]])
            t_TO.append(t[in_stride[-1]])

    return {
        "t":         t,
        "J":         J,
        "Js":        Js,
        "peaks_idx": peaks,
        "ms_idx":    ms_peaks,
        "gy_sign":   gy_sign,
        "t_HS":      np.array(t_HS),
        "t_TO":      np.array(t_TO),
        "t_MS":      t[ms_peaks],
    }


# ---------------- FSR 事件 ---------------- #

def detect_fsr_events(df_fsr, thr, side="L",
                      debounce_ms=60):
    """
    side = 'L' 或 'R'
    HS = L_heel (或 R_heel) 上升沿
    TO = L_toe  (或 R_toe ) 下降沿
    简单去抖: 同侧两次事件间隔 < debounce_ms 视为同一次, 取首次.
    """
    pre = side  # "L" / "R"
    t = df_fsr["t"].to_numpy()
    heel = (df_fsr[f"{pre}_heel"].to_numpy() >= thr[f"{pre}_heel"]).astype(int)
    toe  = (df_fsr[f"{pre}_toe"].to_numpy()  >= thr[f"{pre}_toe"]).astype(int)

    hs_raw = np.where(np.diff(heel) > 0)[0] + 1
    to_raw = np.where(np.diff(toe)  < 0)[0] + 1

    def _debounce(idx):
        if len(idx) == 0:
            return idx
        keep = [idx[0]]
        for i in idx[1:]:
            if (t[i] - t[keep[-1]]) * 1000.0 >= debounce_ms:
                keep.append(i)
        return np.array(keep)

    hs_idx = _debounce(hs_raw)
    to_idx = _debounce(to_raw)

    return {"t_HS": t[hs_idx], "t_TO": t[to_idx],
            "hs_idx": hs_idx, "to_idx": to_idx}


# ---------------- 基于事件的对齐 ---------------- #

def align_by_events(t_ref, t_mov,
                    search_range=(-10.0, 10.0),
                    step=0.005,
                    use_loss="median"):
    """
    搜索 tau 使 (t_mov + tau) 与 t_ref 的最近邻距离最小.

    t_ref : 参考事件时间数组 (FSR 侧)
    t_mov : 待平移事件时间数组 (IMU 侧)
    返回 : tau, loss, taus, losses
    """
    if len(t_ref) == 0 or len(t_mov) == 0:
        return 0.0, np.inf, np.array([0.0]), np.array([np.inf])

    taus = np.arange(search_range[0], search_range[1] + step, step)
    t_ref = np.asarray(t_ref)
    t_mov = np.asarray(t_mov)

    losses = np.empty_like(taus)
    for i, tau in enumerate(taus):
        shifted = t_mov + tau
        # 每个 ref 事件到最近 shifted 事件的距离
        d = np.min(np.abs(t_ref[:, None] - shifted[None, :]), axis=1)
        losses[i] = np.median(d) if use_loss == "median" else d.mean()

    k = np.argmin(losses)
    return float(taus[k]), float(losses[k]), taus, losses
