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
右脚步态相位实时检测 (精简版)
============================
只对右腿做 6 相 (LR / MST / TS / PSW / ISW / MTSW) 状态机识别和绘制,
左腿数据仍用于 contra 编码, 但不画在图里, 减少绘图负担.

通道:
    ch5  -> Left  Toe   (作为 contra)
    ch6  -> Left  Heel  (作为 contra)
    ch7  -> Right Toe   (ipsi)
    ch8  -> Right Heel  (ipsi)

4-bit 编码 (右腿视角): [L_toe, L_heel, R_toe, R_heel]  1=接触
    LR   1001    MST  0011    TS   0010
    PSW  0110    ISW  1100    MTSW 1000

用法:
    python gait_phase_right.py --port COM11 --baud 115200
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

CH = {"L_toe": 4, "L_heel": 5, "R_toe": 6, "R_heel": 7}
BASELINE = {"L_toe": 2400, "L_heel": 700, "R_toe": 1000, "R_heel": 1200}
DEFAULT_MARGIN = 400

PHASE_ORDER = ["LR", "MST", "TS", "PSW", "ISW", "MTSW"]
PHASE_IDX = {p: i for i, p in enumerate(PHASE_ORDER)}
CODE2PHASE = {
    0b1001: "LR",  0b0011: "MST", 0b0010: "TS",
    0b0110: "PSW", 0b1100: "ISW", 0b1000: "MTSW",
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


class PhaseFSM:
    def __init__(self, min_dwell_ms=30, max_advance=2):
        self.min_dwell = min_dwell_ms / 1000.0
        self.max_advance = max_advance
        self.state = None
        self.candidate = None
        self.cand_since = None

    def update(self, observed, t):
        if observed in (None, "INVALID"):
            return self.state, False
        if self.state is None:
            self.state = observed
            return self.state, True
        if observed == self.state:
            self.candidate = observed
            self.cand_since = None
            return self.state, False
        delta = (PHASE_IDX[observed] - PHASE_IDX[self.state]) % len(PHASE_ORDER)
        if delta == 0 or delta > self.max_advance:
            self.candidate = self.state
            self.cand_since = None
            return self.state, False
        if observed != self.candidate or self.cand_since is None:
            self.candidate = observed
            self.cand_since = t
            return self.state, False
        if t - self.cand_since >= self.min_dwell:
            self.state = observed
            self.cand_since = None
            return self.state, True
        return self.state, False


def make_csv(folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.now().strftime("R_GaitPhase_%Y%m%d_%H%M%S.csv"))
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow([
        "timestamp",
        "L_toe_adc", "L_heel_adc", "R_toe_adc", "R_heel_adc",
        "L_toe_sw", "L_heel_sw", "R_toe_sw", "R_heel_sw",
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
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=15.0, help="绘图刷新率上限")
    ap.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    ap.add_argument("--thr-ltoe",  type=int, default=None)
    ap.add_argument("--thr-lheel", type=int, default=None)
    ap.add_argument("--thr-rtoe",  type=int, default=None)
    ap.add_argument("--thr-rheel", type=int, default=None)
    ap.add_argument("--dwell-ms", type=int, default=30)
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
        print(f"  {n:6s} threshold={THR[n]}")
    print(f"  dwell={args.dwell_ms} ms  fps={args.fps}")

    sw_state = {n: 0 for n in CH}
    fsm_R = PhaseFSM(min_dwell_ms=args.dwell_ms)

    csv_file, csv_writer = make_csv(args.csv_dir)
    reader = FrameReader(ser)

    plot = not args.no_plot
    closed = {"flag": False}
    if plot:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.ion()
        fig, (ax_raw, ax_ph) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        fig.canvas.mpl_connect("close_event", lambda e: closed.update(flag=True))

        ax_raw.set_ylabel("ADC")
        ax_raw.set_title("Right 足底 FSR (虚线=阈值)")
        ax_raw.grid(True, linestyle="--", alpha=0.4)

        ax_ph.set_ylabel("Right 相位")
        ax_ph.set_xlabel("时间 (s)")
        ax_ph.set_yticks(list(range(len(PHASE_ORDER))))
        ax_ph.set_yticklabels(PHASE_ORDER)
        ax_ph.set_ylim(-0.5, len(PHASE_ORDER) - 0.5)
        ax_ph.grid(True, linestyle="--", alpha=0.4)

        N = int(args.window * 200)
        t_buf = deque(maxlen=N)
        rtoe_buf  = deque(maxlen=N)
        rheel_buf = deque(maxlen=N)
        ph_buf    = deque(maxlen=N)

        l_rtoe  = ax_raw.plot([], [], color="#2ca02c", label="R_toe")[0]
        l_rheel = ax_raw.plot([], [], color="#d62728", label="R_heel")[0]
        ax_raw.axhline(THR["R_toe"],  color="#2ca02c", linestyle="--", alpha=0.4)
        ax_raw.axhline(THR["R_heel"], color="#d62728", linestyle="--", alpha=0.4)
        ax_raw.legend(loc="upper right", fontsize=9)

        l_ph = ax_ph.plot([], [], color="#d62728", drawstyle="steps-post", linewidth=2.0)[0]
        # 当前相位的大字注解
        phase_text = ax_ph.text(0.99, 0.92, "", transform=ax_ph.transAxes,
                                fontsize=22, ha="right", va="top",
                                color="#d62728", fontweight="bold")

        plt.tight_layout()

    t0 = time.time()
    n_frames = 0
    last_report = t0
    draw_period = 1.0 / args.fps
    last_draw   = t0
    last_HS_t   = None

    try:
        while not closed["flag"]:
            for ch in reader.read_frames():
                ts = time.time()
                rel = ts - t0

                values = {n: ch[CH[n]] for n in CH}
                for n in CH:
                    sw_state[n] = 1 if values[n] >= THR[n] else 0

                # 右腿编码: [L_toe, L_heel, R_toe, R_heel]
                code_R = ((sw_state["L_toe"] << 3) | (sw_state["L_heel"] << 2)
                          | (sw_state["R_toe"] << 1) | sw_state["R_heel"])
                obs_R = CODE2PHASE.get(code_R, "INVALID")
                ph_R, changed = fsm_R.update(obs_R, ts)

                if changed:
                    print(f"[{rel:7.3f}s] R -> {ph_R:5s} (obs={obs_R}, code={code_R:04b})")
                    if ph_R == "LR":
                        if last_HS_t is not None:
                            T = ts - last_HS_t
                            print(f"          >>> R 周期 = {T*1000:.0f} ms ({1/T:.2f} Hz)")
                        last_HS_t = ts

                csv_writer.writerow([
                    f"{ts:.3f}",
                    values["L_toe"], values["L_heel"], values["R_toe"], values["R_heel"],
                    sw_state["L_toe"], sw_state["L_heel"], sw_state["R_toe"], sw_state["R_heel"],
                    f"{code_R:04b}", obs_R, ph_R or "",
                ])
                n_frames += 1

                if plot:
                    t_buf.append(rel)
                    rtoe_buf.append(values["R_toe"])
                    rheel_buf.append(values["R_heel"])
                    ph_buf.append(PHASE_IDX[ph_R] if ph_R else -1)

            now = time.time()
            if plot and t_buf and now - last_draw >= draw_period:
                l_rtoe.set_data(t_buf, rtoe_buf)
                l_rheel.set_data(t_buf, rheel_buf)
                l_ph.set_data(t_buf, ph_buf)
                xmax = t_buf[-1]
                ax_raw.set_xlim(max(0, xmax - args.window), max(args.window, xmax))
                ymax = max(max(rtoe_buf, default=1000), max(rheel_buf, default=1000))
                ax_raw.set_ylim(0, max(3000, ymax * 1.1))
                phase_text.set_text(fsm_R.state or "")
                try:
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()
                except Exception:
                    closed["flag"] = True
                last_draw = now

            if now - last_report >= 2.0:
                rate = n_frames / max(1e-6, now - t0)
                print(f"[Stat] frames={n_frames}  ~{rate:.1f} Hz  R={fsm_R.state}")
                last_report = now

            time.sleep(0.003)
    except KeyboardInterrupt:
        print("\n用户中断, 退出.")
    finally:
        csv_file.close()
        ser.close()
        print("[Done] 关闭.")


if __name__ == "__main__":
    main()
