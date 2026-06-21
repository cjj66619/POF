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
12 路薄膜压力采集器 (GT-FSR-12) 蓝牙串口实时读取 + 绘图 + CSV 记录

帧格式 (39 字节):
    [0..1]  帧头   0x40 0x5C
    [2..37] 数据   12 通道 × 3 字节 大端整数 (高字节通常恒为 0)
    [38]    校验   前 38 字节按字节累加和的低 8 位

用法:
    python fsr12_serial.py                  # 默认 COM11 @ 115200
    python fsr12_serial.py --port COM11 --baud 115200
    python fsr12_serial.py --no-plot        # 仅打印 + 落盘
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


def parse_frame(frame: bytes):
    """校验并解析一帧, 失败返回 None."""
    if len(frame) != FRAME_LEN or frame[:2] != HEADER:
        return None
    if (sum(frame[:-1]) & 0xFF) != frame[-1]:
        return None
    ch = [
        int.from_bytes(frame[2 + 3 * k : 5 + 3 * k], "big")
        for k in range(N_CHANNELS)
    ]
    return ch


class FrameReader:
    """从串口字节流里按帧头同步并产出整帧."""

    def __init__(self, ser: serial.Serial):
        self.ser = ser
        self.buf = bytearray()

    def read_frames(self):
        chunk = self.ser.read(self.ser.in_waiting or 1)
        if chunk:
            self.buf.extend(chunk)
        while True:
            i = self.buf.find(HEADER)
            if i < 0:
                # 留最后 1 字节, 防止帧头跨块
                if len(self.buf) > 1:
                    del self.buf[:-1]
                return
            if len(self.buf) - i < FRAME_LEN:
                if i > 0:
                    del self.buf[:i]
                return
            frame = bytes(self.buf[i : i + FRAME_LEN])
            channels = parse_frame(frame)
            if channels is None:
                # 校验失败, 丢掉这个伪帧头, 继续找下一个
                del self.buf[: i + 1]
                continue
            del self.buf[: i + FRAME_LEN]
            yield channels


def make_csv_writer(folder: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.now().strftime("FSR12_%Y%m%d_%H%M%S.csv"))
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["timestamp"] + [f"ch{i+1}" for i in range(N_CHANNELS)])
    print(f"[CSV] 记录到: {path}")
    return f, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM29")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv-dir", default=pof_config.FSR_RAW)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--window", type=float, default=10.0, help="绘图窗口秒数")
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
    except serial.SerialException as e:
        print(f"打开串口失败 {args.port}: {e}")
        sys.exit(1)
    print(f"[Serial] {args.port} @ {args.baud} 已连接, Ctrl+C 退出")

    csv_file, csv_writer = make_csv_writer(args.csv_dir)
    reader = FrameReader(ser)

    plot_enabled = not args.no_plot
    if plot_enabled:
        import matplotlib.pyplot as plt

        plt.ion()
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.set_title("GT-FSR-12 实时数据 (COM11)")
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel("ADC 读数")
        ax.grid(True, linestyle="--", alpha=0.4)
        t_buf = deque(maxlen=int(args.window * 200))
        ch_bufs = [deque(maxlen=int(args.window * 200)) for _ in range(N_CHANNELS)]
        lines = [ax.plot([], [], label=f"ch{i+1}")[0] for i in range(N_CHANNELS)]
        ax.legend(loc="upper right", ncol=4, fontsize=8)

    t0 = time.time()
    n_frames = 0
    last_report = t0

    try:
        while True:
            for channels in reader.read_frames():
                ts = time.time()
                csv_writer.writerow([f"{ts:.3f}"] + channels)
                n_frames += 1

                if plot_enabled:
                    rel = ts - t0
                    t_buf.append(rel)
                    for i, v in enumerate(channels):
                        ch_bufs[i].append(v)

            if plot_enabled and t_buf:
                for i, ln in enumerate(lines):
                    ln.set_data(t_buf, ch_bufs[i])
                ax.set_xlim(max(0, t_buf[-1] - args.window), max(args.window, t_buf[-1]))
                ymax = max((max(b) for b in ch_bufs if b), default=10)
                ax.set_ylim(0, max(10, ymax * 1.1))
                fig.canvas.draw_idle()
                fig.canvas.flush_events()

            now = time.time()
            if now - last_report >= 2.0:
                rate = n_frames / (now - t0)
                print(f"[Stat] 帧数={n_frames}  平均帧率={rate:.1f} Hz  缓冲={len(reader.buf)}")
                last_report = now

            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n用户中断, 退出.")
    finally:
        csv_file.close()
        ser.close()
        if plot_enabled:
            import matplotlib.pyplot as plt

            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()
