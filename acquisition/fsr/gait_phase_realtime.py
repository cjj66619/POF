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
基于四个 FSR 足底开关的 7 (合并为 6) 相步态相位实时检测.

通道:
    ch5  -> Left  Toe
    ch6  -> Left  Heel
    ch7  -> Right Toe
    ch8  -> Right Heel

每条腿的 4-bit 编码: [contra_toe, contra_heel, ipsi_toe, ipsi_heel]  (1=接触地面)

    LR   1001
    MST  0011
    TS   0010
    PSW  0110
    ISW  1100
    MTSW 1000   (合并 MSW + TSW)

策略:
    1) 4 路阈值得到二值开关 (固定阈值)
    2) 查表得到当前相位的"观测值" (含 INVALID)
    3) 有序状态机: 循环顺序 LR->MST->TS->PSW->ISW->MTSW->LR
       只允许停留 / 前进 1~2 格, 否则保持
    4) 最短驻留 (默认 30 ms) 过滤毛刺

用法:
    python gait_phase_realtime.py --port COM11 --baud 115200
"""

import argparse
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

import serial

# ---------- 协议常量 ----------
HEADER = b"\x40\x5C"
FRAME_LEN = 39
N_CHANNELS = 12

CH = {"L_toe": 4, "L_heel": 5, "R_toe": 6, "R_heel": 7}
BASELINE = {"L_toe": 2400, "L_heel": 700, "R_toe": 1000, "R_heel": 1200}
DEFAULT_MARGIN = 400

# ---------- 步态相位 ----------
PHASE_ORDER = ["LR", "MST", "TS", "PSW", "ISW", "MTSW"]
PHASE_IDX = {p: i for i, p in enumerate(PHASE_ORDER)}

# 4-bit 观测 -> 相位.  位序: contra_toe, contra_heel, ipsi_toe, ipsi_heel
CODE2PHASE = {
    0b1001: "LR",
    0b0011: "MST",
    0b0010: "TS",
    0b0110: "PSW",
    0b1100: "ISW",
    0b1000: "MTSW",
}


def parse_frame(frame: bytes):
    if len(frame) != FRAME_LEN or frame[:2] != HEADER:
        return None
    if (sum(frame[:-1]) & 0xFF) != frame[-1]:
        return None
    return [int.from_bytes(frame[2 + 3 * k : 5 + 3 * k], "big") for k in range(N_CHANNELS)]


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


def encode(switches, ipsi_side):
    """
    把 4 个布尔开关组合成 [contra_toe, contra_heel, ipsi_toe, ipsi_heel] 4-bit.
    switches: dict L_toe/L_heel/R_toe/R_heel -> 0/1
    ipsi_side: 'L' 或 'R'
    """
    if ipsi_side == "L":
        bits = (switches["R_toe"], switches["R_heel"], switches["L_toe"], switches["L_heel"])
    else:
        bits = (switches["L_toe"], switches["L_heel"], switches["R_toe"], switches["R_heel"])
    return (bits[0] << 3) | (bits[1] << 2) | (bits[2] << 1) | bits[3]


class PhaseFSM:
    """循环顺序 + 最短驻留 状态机."""

    def __init__(self, min_dwell_ms=30, max_advance=2):
        self.min_dwell = min_dwell_ms / 1000.0
        self.max_advance = max_advance
        self.state = None              # 已确认相位
        self.candidate = None          # 候选相位
        self.cand_since = None
        self.entered_at = None         # 当前 state 进入时刻

    def update(self, observed, t):
        """
        observed: 'LR'/'MST'/.../'INVALID'/None
        return: (state, just_changed)
        """
        if observed in (None, "INVALID"):
            return self.state, False

        # 第一帧
        if self.state is None:
            self.state = observed
            self.candidate = observed
            self.entered_at = t
            return self.state, True

        if observed == self.state:
            self.candidate = observed
            self.cand_since = None
            return self.state, False

        # 检查相位序差: 必须前进 1 或 2 格 (循环)
        delta = (PHASE_IDX[observed] - PHASE_IDX[self.state]) % len(PHASE_ORDER)
        if delta == 0 or delta > self.max_advance:
            # 反向跳变或跳过太多, 视为噪声
            self.candidate = self.state
            self.cand_since = None
            return self.state, False

        # 候选积累足够时间才确认
        if observed != self.candidate or self.cand_since is None:
            self.candidate = observed
            self.cand_since = t
            return self.state, False

        if t - self.cand_since >= self.min_dwell:
            self.state = observed
            self.entered_at = t
            self.cand_since = None
            return self.state, True

        return self.state, False


def make_csv(folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.now().strftime("GaitPhase_%Y%m%d_%H%M%S.csv"))
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow([
        "timestamp",
        "L_toe_adc", "L_heel_adc", "R_toe_adc", "R_heel_adc",
        "L_toe_sw", "L_heel_sw", "R_toe_sw", "R_heel_sw",
        "L_code", "L_obs", "L_phase",
        "R_code", "R_obs", "R_phase",
    ])
    print(f"[CSV] 记录到: {path}")
    return f, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv-dir", default=pof_config.FSR_RAW)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    ap.add_argument("--thr-ltoe",  type=int, default=None)
    ap.add_argument("--thr-lheel", type=int, default=None)
    ap.add_argument("--thr-rtoe",  type=int, default=None)
    ap.add_argument("--thr-rheel", type=int, default=None)
    ap.add_argument("--dwell-ms", type=int, default=30,
                    help="最短驻留 (ms), 防毛刺")
    args = ap.parse_args()

    THR = {
        "L_toe":  args.thr_ltoe  if args.thr_ltoe  is not None else BASELINE["L_toe"]  + args.margin,
        "L_heel": args.thr_lheel if args.thr_lheel is not None else BASELINE["L_heel"] + args.margin,
        "R_toe":  args.thr_rtoe  if args.thr_rtoe  is not None else BASELINE["R_toe"]  + args.margin,
        "R_heel": args.thr_rheel if args.thr_rheel is not None else BASELINE["R_heel"] + args.margin,
    }

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
    except serial.SerialException as e:
        print(f"打开串口失败 {args.port}: {e}")
        sys.exit(1)
    print(f"[Serial] {args.port} @ {args.baud} 已连接")
    for n in CH:
        print(f"  {n:6s} baseline={BASELINE[n]:5d}  threshold={THR[n]:5d}")
    print(f"  dwell={args.dwell_ms} ms  cycle={'->'.join(PHASE_ORDER)}->...")

    sw_state = {n: 0 for n in CH}
    fsm_L = PhaseFSM(min_dwell_ms=args.dwell_ms)
    fsm_R = PhaseFSM(min_dwell_ms=args.dwell_ms)

    csv_file, csv_writer = make_csv(args.csv_dir)
    reader = FrameReader(ser)

    plot = not args.no_plot
    closed = {"flag": False}
    if plot:
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.ion()
        fig, (ax_raw, ax_sw, ax_ph) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        fig.canvas.mpl_connect("close_event", lambda e: closed.update(flag=True))

        ax_raw.set_ylabel("ADC")
        ax_raw.set_title("足底 FSR 原始信号 (虚线=阈值)")
        ax_raw.grid(True, linestyle="--", alpha=0.4)

        ax_sw.set_ylabel("开关")
        ax_sw.set_yticks([0, 1, 2, 3])
        ax_sw.set_yticklabels(["L_toe", "L_heel", "R_toe", "R_heel"])
        ax_sw.set_ylim(-0.3, 4)
        ax_sw.grid(True, linestyle="--", alpha=0.4)

        ax_ph.set_ylabel("相位")
        ax_ph.set_xlabel("时间 (s)")
        ax_ph.set_yticks(list(range(len(PHASE_ORDER))))
        ax_ph.set_yticklabels(PHASE_ORDER)
        ax_ph.set_ylim(-0.5, len(PHASE_ORDER) - 0.5)
        ax_ph.grid(True, linestyle="--", alpha=0.4)

        N = int(args.window * 200)
        t_buf = deque(maxlen=N)
        raw_bufs = {n: deque(maxlen=N) for n in CH}
        sw_bufs  = {n: deque(maxlen=N) for n in CH}
        ph_L_buf = deque(maxlen=N)
        ph_R_buf = deque(maxlen=N)

        colors = {"L_toe": "#1f77b4", "L_heel": "#ff7f0e",
                  "R_toe": "#2ca02c", "R_heel": "#d62728"}
        raw_lines = {n: ax_raw.plot([], [], label=n, color=colors[n])[0] for n in CH}
        for n in CH:
            ax_raw.axhline(THR[n], color=colors[n], linestyle="--", alpha=0.4)
        ax_raw.legend(loc="upper right", ncol=4, fontsize=8)

        offsets = {"L_toe": 0, "L_heel": 1, "R_toe": 2, "R_heel": 3}
        sw_lines = {
            n: ax_sw.plot([], [], color=colors[n], drawstyle="steps-post", linewidth=1.4)[0]
            for n in CH
        }
        ph_L_line = ax_ph.plot([], [], color="#1f77b4", drawstyle="steps-post",
                               linewidth=1.8, label="Left")[0]
        ph_R_line = ax_ph.plot([], [], color="#d62728", drawstyle="steps-post",
                               linewidth=1.8, label="Right")[0]
        ax_ph.legend(loc="upper right", fontsize=8)

    t0 = time.time()
    n_frames = 0
    last_report = t0
    last_draw   = t0
    last_print  = {"L": None, "R": None}
    last_HS_t   = {"L": None, "R": None}

    try:
        while not closed["flag"]:
            for ch in reader.read_frames():
                ts = time.time()
                rel = ts - t0

                values = {n: ch[CH[n]] for n in CH}
                for n in CH:
                    sw_state[n] = 1 if values[n] >= THR[n] else 0

                code_L = encode(sw_state, "L")
                code_R = encode(sw_state, "R")
                obs_L = CODE2PHASE.get(code_L, "INVALID")
                obs_R = CODE2PHASE.get(code_R, "INVALID")

                ph_L, ch_L = fsm_L.update(obs_L, ts)
                ph_R, ch_R = fsm_R.update(obs_R, ts)

                if ch_L and ph_L != last_print["L"]:
                    print(f"[{rel:7.3f}s] L -> {ph_L:5s} (obs={obs_L}, code={code_L:04b})")
                    if ph_L == "LR":
                        if last_HS_t["L"]:
                            T = ts - last_HS_t["L"]
                            print(f"          >>> L 步态周期 = {T*1000:.0f} ms ({1/T:.2f} Hz)")
                        last_HS_t["L"] = ts
                    last_print["L"] = ph_L
                if ch_R and ph_R != last_print["R"]:
                    print(f"[{rel:7.3f}s] R -> {ph_R:5s} (obs={obs_R}, code={code_R:04b})")
                    if ph_R == "LR":
                        if last_HS_t["R"]:
                            T = ts - last_HS_t["R"]
                            print(f"          >>> R 步态周期 = {T*1000:.0f} ms ({1/T:.2f} Hz)")
                        last_HS_t["R"] = ts
                    last_print["R"] = ph_R

                csv_writer.writerow([
                    f"{ts:.3f}",
                    values["L_toe"], values["L_heel"], values["R_toe"], values["R_heel"],
                    sw_state["L_toe"], sw_state["L_heel"], sw_state["R_toe"], sw_state["R_heel"],
                    f"{code_L:04b}", obs_L, ph_L or "",
                    f"{code_R:04b}", obs_R, ph_R or "",
                ])
                n_frames += 1

                if plot:
                    t_buf.append(rel)
                    for n in CH:
                        raw_bufs[n].append(values[n])
                        sw_bufs[n].append(sw_state[n] * 0.8 + offsets[n])
                    ph_L_buf.append(PHASE_IDX[ph_L] if ph_L else -1)
                    ph_R_buf.append(PHASE_IDX[ph_R] if ph_R else -1)

            now = time.time()
            if plot and t_buf and now - last_draw >= 0.04:
                for n in CH:
                    raw_lines[n].set_data(t_buf, raw_bufs[n])
                    sw_lines[n].set_data(t_buf, sw_bufs[n])
                ph_L_line.set_data(t_buf, ph_L_buf)
                ph_R_line.set_data(t_buf, ph_R_buf)
                xmax = t_buf[-1]
                ax_raw.set_xlim(max(0, xmax - args.window), max(args.window, xmax))
                ymax = max((max(b) for b in raw_bufs.values() if b), default=3000)
                ax_raw.set_ylim(0, max(3000, ymax * 1.1))
                try:
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
                except Exception:
                    closed["flag"] = True
                last_draw = now

            if now - last_report >= 2.0:
                rate = n_frames / max(1e-6, now - t0)
                print(f"[Stat] frames={n_frames}  ~{rate:.1f} Hz  L={fsm_L.state}  R={fsm_R.state}")
                last_report = now

            time.sleep(0.003)
    except KeyboardInterrupt:
        print("\n用户中断, 退出.")
    finally:
        csv_file.close()
        ser.close()
        print("[Done] 已关闭串口与 CSV.")


if __name__ == "__main__":
    main()
