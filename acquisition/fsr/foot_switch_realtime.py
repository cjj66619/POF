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
四通道足底开关实时检测 (基于 GT-FSR-12 + 蓝牙串口)

通道映射:
    ch5 -> Left  Toe
    ch6 -> Left  Heel
    ch7 -> Right Toe
    ch8 -> Right Heel

算法: 带迟滞的阈值法 (Schmitt trigger) + 最短保持时间去抖.
    on_threshold  = baseline + ON_MARGIN
    off_threshold = baseline + OFF_MARGIN   (OFF_MARGIN < ON_MARGIN)
    状态翻转还需连续保持 MIN_HOLD_MS, 防止毛刺.

步态相位 (每条腿, 由 heel / toe 两路开关组合):
    SW Swing          0 0
    HS Heel Strike    0 1   (仅 heel)
    FF Foot Flat      1 1
    HO Heel Off       1 0   (仅 toe, 蹬地相)

输出:
    1. 控制台打印状态切换与每次完整步态周期的时间.
    2. CSV: 每帧 timestamp + 4 通道原始值 + 4 个开关状态 + 左右腿相位.
    3. 可选实时绘图.

用法:
    python foot_switch_realtime.py --port COM11 --baud 115200
"""

import argparse
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

import serial

HEADER = b"\x40\x5C"
FRAME_LEN = 39
N_CHANNELS = 12

# 通道索引 (0-based)
CH = {
    "L_toe":  4,   # ch5
    "L_heel": 5,   # ch6
    "R_toe":  6,   # ch7
    "R_heel": 7,   # ch8
}

# 各通道空载基线 (用户实测)
BASELINE = {
    "L_toe":  4000,
    "L_heel": 2000,
    "R_toe":  2000,
    "R_heel": 2000,
}

# 迟滞阈值: 触发"按下"和"抬起"的最小增量 (相对 baseline)
ON_MARGIN  = 400
OFF_MARGIN = 200
MIN_HOLD_MS = 30   # 状态切换需稳定持续多少毫秒才确认

PHASE_NAMES = {
    (0, 0): "SW",
    (0, 1): "HS",
    (1, 1): "FF",
    (1, 0): "HO",
}


# ---------- 帧解析 ----------
def parse_frame(frame: bytes):
    if len(frame) != FRAME_LEN or frame[:2] != HEADER:
        return None
    if (sum(frame[:-1]) & 0xFF) != frame[-1]:
        return None
    return [
        int.from_bytes(frame[2 + 3 * k : 5 + 3 * k], "big")
        for k in range(N_CHANNELS)
    ]


class FrameReader:
    def __init__(self, ser):
        self.ser = ser
        self.buf = bytearray()

    def read_frames(self):
        chunk = self.ser.read(self.ser.in_waiting or 1)
        if chunk:
            self.buf.extend(chunk)
        while True:
            i = self.buf.find(HEADER)
            if i < 0:
                if len(self.buf) > 1:
                    del self.buf[:-1]
                return
            if len(self.buf) - i < FRAME_LEN:
                if i > 0:
                    del self.buf[:i]
                return
            frame = bytes(self.buf[i : i + FRAME_LEN])
            ch = parse_frame(frame)
            if ch is None:
                del self.buf[: i + 1]
                continue
            del self.buf[: i + FRAME_LEN]
            yield ch


# ---------- 施密特触发器 ----------
class SchmittSwitch:
    def __init__(self, baseline, on_margin, off_margin, min_hold_ms):
        self.on_thr  = baseline + on_margin
        self.off_thr = baseline + off_margin
        self.min_hold = min_hold_ms / 1000.0
        self.state = 0           # 已确认状态 0/1
        self.candidate = 0       # 待确认状态
        self.cand_since = None   # 候选状态起始时间

    def update(self, value, t):
        # 计算瞬时倾向
        if self.state == 0:
            target = 1 if value >= self.on_thr else 0
        else:
            target = 0 if value <= self.off_thr else 1

        if target == self.state:
            self.candidate = self.state
            self.cand_since = None
            return self.state, False

        # 候选切换
        if target != self.candidate or self.cand_since is None:
            self.candidate = target
            self.cand_since = t
            return self.state, False

        if t - self.cand_since >= self.min_hold:
            self.state = target
            self.cand_since = None
            return self.state, True   # 状态翻转
        return self.state, False


# ---------- CSV ----------
def make_csv(folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.now().strftime("FootSwitch_%Y%m%d_%H%M%S.csv"))
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow([
        "timestamp",
        "L_toe_adc", "L_heel_adc", "R_toe_adc", "R_heel_adc",
        "L_toe_sw", "L_heel_sw", "R_toe_sw", "R_heel_sw",
        "L_phase", "R_phase",
    ])
    print(f"[CSV] 记录到: {path}")
    return f, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM29")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv-dir", default=pof_config.FSR_RAW)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--on-margin", type=int, default=ON_MARGIN)
    ap.add_argument("--off-margin", type=int, default=OFF_MARGIN)
    ap.add_argument("--hold-ms", type=int, default=MIN_HOLD_MS)
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
    except serial.SerialException as e:
        print(f"打开串口失败 {args.port}: {e}")
        sys.exit(1)
    print(f"[Serial] {args.port} @ {args.baud} 已连接, Ctrl+C 退出")
    print(f"[Cfg] ON=+{args.on_margin}  OFF=+{args.off_margin}  HOLD={args.hold_ms}ms")
    for n, b in BASELINE.items():
        print(f"      {n:6s} baseline={b}  on>={b+args.on_margin}  off<={b+args.off_margin}")

    switches = {
        n: SchmittSwitch(BASELINE[n], args.on_margin, args.off_margin, args.hold_ms)
        for n in CH
    }

    csv_file, csv_writer = make_csv(args.csv_dir)
    reader = FrameReader(ser)

    plot = not args.no_plot
    if plot:
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.ion()
        fig, (ax_raw, ax_sw) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        ax_raw.set_ylabel("ADC")
        ax_raw.set_title("足底 FSR 原始信号 + 阈值")
        ax_raw.grid(True, linestyle="--", alpha=0.4)
        ax_sw.set_ylabel("开关 / 相位")
        ax_sw.set_xlabel("时间 (s)")
        ax_sw.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
        ax_sw.set_yticklabels(["L_toe", "L_heel", "R_toe", "R_heel",
                               "L_phase", "R_phase", "", ""])
        ax_sw.grid(True, linestyle="--", alpha=0.4)

        N = int(args.window * 200)
        t_buf = deque(maxlen=N)
        raw_bufs = {n: deque(maxlen=N) for n in CH}
        sw_bufs  = {n: deque(maxlen=N) for n in CH}
        Lph_buf = deque(maxlen=N)
        Rph_buf = deque(maxlen=N)

        colors = {"L_toe": "#1f77b4", "L_heel": "#ff7f0e",
                  "R_toe": "#2ca02c", "R_heel": "#d62728"}
        raw_lines = {n: ax_raw.plot([], [], label=n, color=colors[n])[0] for n in CH}
        for n in CH:
            ax_raw.axhline(BASELINE[n] + args.on_margin, color=colors[n],
                           linestyle="--", alpha=0.3)
        ax_raw.legend(loc="upper right", ncol=4, fontsize=8)

        sw_lines = {}
        offsets = {"L_toe": 0, "L_heel": 1, "R_toe": 2, "R_heel": 3}
        for n, off in offsets.items():
            sw_lines[n] = ax_sw.plot([], [], color=colors[n])[0]
        Lph_line = ax_sw.plot([], [], color="black", linewidth=1.5, label="L_phase(0..3)")[0]
        Rph_line = ax_sw.plot([], [], color="gray",  linewidth=1.5, label="R_phase(0..3)")[0]
        ax_sw.legend(loc="upper right", fontsize=8)

    PHASE_TO_LEVEL = {"SW": 0, "HS": 1, "FF": 2, "HO": 3}

    t0 = time.time()
    last_phase = {"L": None, "R": None}
    last_HS_t  = {"L": None, "R": None}
    n_frames = 0
    last_report = t0

    try:
        while True:
            for ch in reader.read_frames():
                ts = time.time()
                rel = ts - t0

                values = {n: ch[CH[n]] for n in CH}
                states = {}
                for n, sw in switches.items():
                    s, flipped = sw.update(values[n], ts)
                    states[n] = s
                    if flipped:
                        edge = "↑" if s == 1 else "↓"
                        print(f"[{rel:7.3f}s] {n:6s} {edge} adc={values[n]}")

                # PHASE_NAMES key = (toe_state, heel_state)
                Lp = PHASE_NAMES[(states["L_toe"], states["L_heel"])]
                Rp = PHASE_NAMES[(states["R_toe"], states["R_heel"])]

                # 步态周期: 每次进入 HS (从非 HS -> HS) 视为一次足跟着地
                for side, phase in (("L", Lp), ("R", Rp)):
                    if phase != last_phase[side]:
                        if phase == "HS":
                            if last_HS_t[side] is not None:
                                T = ts - last_HS_t[side]
                                print(f"          >>> {side} HS, 上一周期 = {T*1000:.0f} ms ({1/T:.2f} Hz)")
                            last_HS_t[side] = ts
                        last_phase[side] = phase

                csv_writer.writerow([
                    f"{ts:.3f}",
                    values["L_toe"], values["L_heel"], values["R_toe"], values["R_heel"],
                    states["L_toe"], states["L_heel"], states["R_toe"], states["R_heel"],
                    Lp, Rp,
                ])
                n_frames += 1

                if plot:
                    t_buf.append(rel)
                    for n in CH:
                        raw_bufs[n].append(values[n])
                        sw_bufs[n].append(states[n] * 0.8 + offsets[n])
                    Lph_buf.append(PHASE_TO_LEVEL[Lp] * 0.8 + 4)
                    Rph_buf.append(PHASE_TO_LEVEL[Rp] * 0.8 + 4)

            if plot and t_buf:
                for n in CH:
                    raw_lines[n].set_data(t_buf, raw_bufs[n])
                    sw_lines[n].set_data(t_buf, sw_bufs[n])
                Lph_line.set_data(t_buf, Lph_buf)
                Rph_line.set_data(t_buf, Rph_buf)
                xmax = t_buf[-1]
                ax_raw.set_xlim(max(0, xmax - args.window), max(args.window, xmax))
                ymax = max(max(b) for b in raw_bufs.values())
                ax_raw.set_ylim(0, max(3000, ymax * 1.1))
                ax_sw.set_ylim(-0.5, 7)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()

            now = time.time()
            if now - last_report >= 2.0:
                rate = n_frames / max(1e-6, now - t0)
                print(f"[Stat] frames={n_frames}  ~{rate:.1f} Hz")
                last_report = now

            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n用户中断, 退出.")
    finally:
        csv_file.close()
        ser.close()


if __name__ == "__main__":
    main()
