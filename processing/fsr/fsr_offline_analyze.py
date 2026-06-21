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
FSR 离线分析: 阈值 + 6 相状态机 + 可视化
==========================================
读取 fsr_recorder.py 录制的 CSV, 算左右腿步态相位并绘图.

CSV 列要求至少包含: timestamp, L_toe, L_heel, R_toe, R_heel
(也兼容 ch5..ch8 命名)

用法:
    # 默认: 自动选 FSR_Data/ 下最新一份
    python fsr_offline_analyze.py
    # 指定文件
    python fsr_offline_analyze.py --csv FSR_Data/FSRrec_20260510_153000_walk1.csv
    # 调阈值 / 驻留 / 仅画右腿
    python fsr_offline_analyze.py --margin 500 --dwell-ms 40 --side R
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
#                     用户配置区  (改这里)
# ============================================================
CSV_FILE  = None              # 指定 CSV 路径; None = 自动用 CSV_DIR 里最新一份
CSV_DIR   = pof_config.FSR_RAW        # 自动查找的目录

# --- 阈值优先级: AUTO_THR=True 自动算 > THR_* 绝对阈值 > BASELINE+MARGIN ---
AUTO_THR    = True            # 自动用 Otsu 法逐通道找站立/摆动分割点
AUTO_FACTOR = 1.0             # Otsu 阈值缩放, <1 更敏感, >1 更严格
BASELINE = {"L_toe": 2400, "L_heel": 700, "R_toe": 1000, "R_heel": 1200}
MARGIN   = 400
THR_LTOE  = 5000              # 仅在 AUTO_THR=False 时生效
THR_LHEEL = 3000
THR_RTOE  = 4000
THR_RHEEL = 4000

OFF_RATIO    = 0.5      # 迟滞: off_thr = on_thr * OFF_RATIO  (1.0 = 不用迟滞)
HOLD_ON_MS   = 30       # 0->1 翻转最小保持 (ms); 越小越敏感, 慢走轻触不被吞
HOLD_OFF_MS  = 100      # 1->0 翻转最小保持 (ms); 越大越能填站立期内跌落
DWELL_MS     = 30       # 状态机最短驻留 (ms)
SIDE         = "both"   # "L" / "R" / "both"
SAVE_PHASES  = False    # True -> 输出同名 _phases.csv
SHOW_RAW_SW  = True     # 在开关面板叠加显示原始 (未消抖) 开关, 便于对比
# ============================================================

PHASE_ORDER = ["LR", "MST", "TS", "PSW", "ISW", "MTSW"]
PHASE_IDX = {p: i for i, p in enumerate(PHASE_ORDER)}
CODE2PHASE = {
    0b1001: "LR",  0b0011: "MST", 0b0010: "TS",
    0b0110: "PSW", 0b1100: "ISW", 0b1000: "MTSW",
}


def find_latest_csv(folder):
    cands = glob.glob(os.path.join(folder, "FSRrec_*.csv"))
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def load_csv(path):
    df = pd.read_csv(path)
    rename = {"ch5": "L_toe", "ch6": "L_heel", "ch7": "R_toe", "ch8": "R_heel"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    need = ["timestamp", "L_toe", "L_heel", "R_toe", "R_heel"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"CSV 缺列: {miss}")
    if len(df) == 0:
        raise ValueError("CSV 为空, 请检查采集端 (帧长/串口/接线)")
    df["t"] = df["timestamp"] - df["timestamp"].iloc[0]
    return df


def otsu_threshold(x, nbins=128):
    """对 1D 数组用 Otsu 法找最优二分割阈值 (假设双峰分布)."""
    x = np.asarray(x, dtype=float)
    lo, hi = np.percentile(x, [1, 99])   # 去极端值, 防直方图被异常值拉飞
    if hi - lo < 1e-6:
        return float(lo)
    hist, edges = np.histogram(x, bins=nbins, range=(lo, hi))
    p = hist.astype(float) / hist.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)                        # 类 0 累积概率
    mu    = np.cumsum(p * centers)
    mu_T  = mu[-1]
    denom = omega * (1 - omega)
    denom[denom == 0] = 1e-12
    sigma_b2 = (mu_T * omega - mu) ** 2 / denom
    return float(centers[np.argmax(sigma_b2)])


def auto_thresholds(df, factor=1.0):
    """对 4 路 FSR 自动算 Otsu 阈值."""
    return {c: otsu_threshold(df[c].to_numpy()) * factor
            for c in ["L_toe", "L_heel", "R_toe", "R_heel"]}


def hysteresis_binary(values, on_thr, off_thr):
    """逐样本带迟滞的阈值: state==0 时需 v>=on; state==1 时需 v<=off 才回 0."""
    out = np.zeros(len(values), dtype=np.int8)
    state = 0
    for i, v in enumerate(values):
        if state == 0 and v >= on_thr:
            state = 1
        elif state == 1 and v <= off_thr:
            state = 0
        out[i] = state
    return out


def apply_threshold(df, thr, off_ratio=1.0):
    """带可选迟滞 (off_ratio<1) 的阈值化."""
    cols = ["L_toe", "L_heel", "R_toe", "R_heel"]
    out = {}
    for c in cols:
        on_thr  = thr[c]
        off_thr = on_thr * off_ratio
        if off_ratio >= 1.0:
            out[c] = (df[c].to_numpy() >= on_thr).astype(np.int8)
        else:
            out[c] = hysteresis_binary(df[c].to_numpy(), on_thr, off_thr)
    return pd.DataFrame(out)


def debounce_asymmetric(arr, t, hold_on_s, hold_off_s):
    """
    非对称最小脉宽消抖:
      0 -> 1 翻转必须保持 >= hold_on_s  才被采纳 (短设值, 快速捕获真实接触)
      1 -> 0 翻转必须保持 >= hold_off_s 才被采纳 (长设值, 填掉站立期跌落)
    """
    n = len(arr)
    if n == 0:
        return arr.copy()
    out = arr.copy()
    state = int(arr[0])
    cand = state
    cand_since = t[0]
    out[0] = state
    for i in range(1, n):
        v = int(arr[i])
        if v == state:
            cand = state
            cand_since = t[i]
        else:
            if v != cand:
                cand = v
                cand_since = t[i]
            else:
                need = hold_on_s if v == 1 else hold_off_s
                if t[i] - cand_since >= need:
                    state = v
        out[i] = state
    return out


def debounce_switches(sw, t, hold_on_s, hold_off_s):
    """对 4 路开关分别做非对称最小脉宽消抖."""
    out = {}
    for c in sw.columns:
        out[c] = debounce_asymmetric(sw[c].to_numpy(), t, hold_on_s, hold_off_s)
    return pd.DataFrame(out)


def encode_codes(sw, ipsi):
    """对每行计算 4-bit 码 [contra_toe, contra_heel, ipsi_toe, ipsi_heel]."""
    if ipsi == "L":
        c_t = sw["R_toe"].to_numpy();  c_h = sw["R_heel"].to_numpy()
        i_t = sw["L_toe"].to_numpy();  i_h = sw["L_heel"].to_numpy()
    else:
        c_t = sw["L_toe"].to_numpy();  c_h = sw["L_heel"].to_numpy()
        i_t = sw["R_toe"].to_numpy();  i_h = sw["R_heel"].to_numpy()
    return (c_t << 3) | (c_h << 2) | (i_t << 1) | i_h


def fsm_phases(codes, t, dwell_s, max_advance=2):
    """循环顺序状态机, 返回每帧的已确认相位 (字符串数组)."""
    state = None
    cand  = None
    cand_since = None
    out = np.full(len(codes), "", dtype=object)

    for i in range(len(codes)):
        obs = CODE2PHASE.get(int(codes[i]))
        if obs is None:
            out[i] = state or ""
            continue
        if state is None:
            state = obs
            out[i] = state
            continue
        if obs == state:
            cand = obs
            cand_since = None
            out[i] = state
            continue
        delta = (PHASE_IDX[obs] - PHASE_IDX[state]) % len(PHASE_ORDER)
        if delta == 0 or delta > max_advance:
            out[i] = state
            cand = state
            cand_since = None
            continue
        if obs != cand or cand_since is None:
            cand = obs
            cand_since = t[i]
            out[i] = state
            continue
        if t[i] - cand_since >= dwell_s:
            state = obs
            cand_since = None
        out[i] = state
    return out


def summarize(t, phases, label, min_cycle_s=0.4, max_cycle_factor=2.0):
    """
    按进入 LR 的时刻统计步态周期, 并做合理性校验:
      - 相邻 LR 间隔 < min_cycle_s     -> 视为重复触发, 舍弃后者
      - 相邻 LR 间隔 > max_cycle_factor * 中位周期 -> 视为漏检 (中间漏了 1+ 步), 该间隔不计入统计
    """
    ts_LR = []
    last = None
    for i in range(1, len(phases)):
        if phases[i] == "LR" and last != "LR":
            if ts_LR and (t[i] - ts_LR[-1]) < min_cycle_s:
                pass  # 间隔过短, 视为同一次 LR 的重复触发
            else:
                ts_LR.append(t[i])
        last = phases[i]

    if len(ts_LR) < 2:
        print(f"[{label}] 未检测到完整周期 (LR 次数 = {len(ts_LR)})")
        return ts_LR

    raw_cycles = np.diff(ts_LR)
    median = np.median(raw_cycles)
    cap = median * max_cycle_factor
    valid = raw_cycles[raw_cycles <= cap]
    n_drop = len(raw_cycles) - len(valid)

    if len(valid) == 0:
        print(f"[{label}] 所有间隔都超 {cap*1000:.0f} ms, 数据可能异常")
        return ts_LR

    mean_T = valid.mean()
    print(f"[{label}] LR={len(ts_LR)}, 有效步数={len(valid)} "
          f"(剔除超长间隔 {n_drop} 个), "
          f"平均周期={mean_T*1000:.0f} ms ({1/mean_T:.2f} Hz), "
          f"std={valid.std()*1000:.0f} ms, "
          f"中位={median*1000:.0f} ms")
    return ts_LR


def main():
    # 默认值取自顶部用户配置区, 命令行可临时覆盖
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_FILE)
    ap.add_argument("--csv-dir", default=CSV_DIR)
    ap.add_argument("--margin", type=int, default=MARGIN)
    ap.add_argument("--thr-ltoe",  type=int, default=THR_LTOE)
    ap.add_argument("--thr-lheel", type=int, default=THR_LHEEL)
    ap.add_argument("--thr-rtoe",  type=int, default=THR_RTOE)
    ap.add_argument("--thr-rheel", type=int, default=THR_RHEEL)
    ap.add_argument("--dwell-ms", type=int, default=DWELL_MS)
    ap.add_argument("--hold-on-ms",  type=int, default=HOLD_ON_MS)
    ap.add_argument("--hold-off-ms", type=int, default=HOLD_OFF_MS)
    ap.add_argument("--off-ratio", type=float, default=OFF_RATIO)
    ap.add_argument("--auto-thr", action="store_true", default=AUTO_THR,
                    help="用 Otsu 法自动逐通道算阈值")
    ap.add_argument("--no-auto-thr", dest="auto_thr", action="store_false")
    ap.add_argument("--auto-factor", type=float, default=AUTO_FACTOR)
    ap.add_argument("--side", choices=["L", "R", "both"], default=SIDE)
    ap.add_argument("--save", action="store_true", default=SAVE_PHASES,
                    help="把相位结果另存为 _phases.csv")
    args = ap.parse_args()

    path = args.csv or find_latest_csv(args.csv_dir)
    if path is None or not os.path.isfile(path):
        print(f"找不到 CSV: {path}")
        sys.exit(1)
    print(f"[Load] {path}")
    df = load_csv(path)
    fs_est = 1.0 / np.median(np.diff(df["t"]))
    print(f"  样本数 = {len(df)},  时长 = {df['t'].iloc[-1]:.1f} s,  估计采样率 = {fs_est:.1f} Hz")

    if args.auto_thr:
        thr = auto_thresholds(df, factor=args.auto_factor)
        thr_src = f"AUTO (Otsu × {args.auto_factor})"
    else:
        thr = {
            "L_toe":  args.thr_ltoe  if args.thr_ltoe  is not None else BASELINE["L_toe"]  + args.margin,
            "L_heel": args.thr_lheel if args.thr_lheel is not None else BASELINE["L_heel"] + args.margin,
            "R_toe":  args.thr_rtoe  if args.thr_rtoe  is not None else BASELINE["R_toe"]  + args.margin,
            "R_heel": args.thr_rheel if args.thr_rheel is not None else BASELINE["R_heel"] + args.margin,
        }
        thr_src = "manual"
    thr_print = {k: round(v) for k, v in thr.items()}
    print(f"[Thr]  {thr_print}  ({thr_src})  off_ratio={args.off_ratio}  "
          f"hold_on={args.hold_on_ms}ms  hold_off={args.hold_off_ms}ms  dwell={args.dwell_ms}ms")

    t  = df["t"].to_numpy()
    sw_raw = apply_threshold(df, thr, off_ratio=args.off_ratio)
    sw = debounce_switches(sw_raw, t,
                           args.hold_on_ms / 1000.0,
                           args.hold_off_ms / 1000.0)
    dwell_s = args.dwell_ms / 1000.0

    phases = {}
    if args.side in ("L", "both"):
        codes_L = encode_codes(sw, "L")
        phases["L"] = fsm_phases(codes_L, t, dwell_s)
        summarize(t, phases["L"], "L")
    if args.side in ("R", "both"):
        codes_R = encode_codes(sw, "R")
        phases["R"] = fsm_phases(codes_R, t, dwell_s)
        summarize(t, phases["R"], "R")

    if args.save:
        out = df.copy()
        for k, v in phases.items():
            out[f"{k}_phase"] = v
        sp = path.replace(".csv", "_phases.csv")
        out.to_csv(sp, index=False)
        print(f"[Save] {sp}")

    # ---------- 绘图 ----------
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    n_panel = 2 + len(phases)
    fig, axes = plt.subplots(n_panel, 1, figsize=(13, 2 + 1.6 * n_panel), sharex=True)

    ax = axes[0]
    colors = {"L_toe": "#1f77b4", "L_heel": "#ff7f0e",
              "R_toe": "#2ca02c", "R_heel": "#d62728"}
    for n in ["L_toe", "L_heel", "R_toe", "R_heel"]:
        ax.plot(t, df[n], color=colors[n], linewidth=0.8, label=n)
        ax.axhline(thr[n], color=colors[n], linestyle="--", alpha=0.35)
    ax.set_ylabel("ADC")
    ax.set_title(f"FSR 原始信号 (虚线=阈值)  -  {os.path.basename(path)}")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[1]
    offsets = {"L_toe": 0, "L_heel": 1, "R_toe": 2, "R_heel": 3}
    for n in ["L_toe", "L_heel", "R_toe", "R_heel"]:
        if SHOW_RAW_SW:
            ax.step(t, sw_raw[n] * 0.8 + offsets[n], where="post",
                    color=colors[n], linewidth=0.6, alpha=0.3)
        ax.step(t, sw[n] * 0.8 + offsets[n], where="post", color=colors[n], linewidth=1.4)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["L_toe", "L_heel", "R_toe", "R_heel"])
    ax.set_ylabel("开关")
    ax.set_ylim(-0.3, 4)
    ax.grid(True, linestyle="--", alpha=0.4)

    panel = 2
    for side, ph in phases.items():
        ax = axes[panel]; panel += 1
        y = np.array([PHASE_IDX.get(p, -1) for p in ph], dtype=float)
        y[y < 0] = np.nan
        ax.step(t, y, where="post",
                color="#1f77b4" if side == "L" else "#d62728", linewidth=1.6)
        ax.set_yticks(list(range(len(PHASE_ORDER))))
        ax.set_yticklabels(PHASE_ORDER)
        ax.set_ylabel(f"{side} 相位")
        ax.set_ylim(-0.5, len(PHASE_ORDER) - 0.5)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[-1].set_xlabel("时间 (s)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
