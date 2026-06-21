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
FSR 12 通道纯记录器
====================
只做: 串口读帧 -> 校验 -> 写 CSV.  不绘图, 不算相位, 最小开销.

帧 (39 字节): 帧头 0x40 0x5C + 12*3 字节大端 + 1 字节累加和.

常用参数直接改下面的 ===== 用户配置区 =====
也可以临时用命令行覆盖, 例如:
    python fsr_recorder.py --port COM12 -d 60 --tag walk1
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import serial

# ============================================================
#                     用户配置区  (改这里)
# ============================================================
PORT      = "COM11"        # 串口号
BAUD      = 115200         # 波特率
DURATION  = 30.0           # 采集时长(秒); 设为 0 表示一直跑到 Ctrl+C
TAG       = ""             # 文件名后缀, 例如 "walk1" / "sit"; 留空则不加
RECORD_ALL = False         # True = 记录 12 路; False = 只记 ch5-ch8 (4 路)
CSV_DIR   = pof_config.FSR_RAW     # CSV 输出目录
# ============================================================

HEADER = b"\x40\x5C"
FRAME_LEN = 39        # 帧头(2) + 12通道*3字节 + 校验(1) = 39, 不要改!
N_CHANNELS = 12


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


def main():
    # 默认值取自顶部用户配置区, 命令行可临时覆盖
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--csv-dir", default=CSV_DIR)
    ap.add_argument("--tag", default=TAG, help="文件名后缀, 比如 walk1 / sit / stand")
    ap.add_argument("--all", action="store_true", default=RECORD_ALL,
                    help="记录全部 12 通道, 默认只记 ch5-ch8")
    ap.add_argument("--duration", "-d", type=float, default=DURATION,
                    help="采集时长(秒); 0 = 直到 Ctrl+C")
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
    except serial.SerialException as e:
        print(f"打开串口失败 {args.port}: {e}")
        sys.exit(1)

    os.makedirs(args.csv_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"FSRrec_{stamp}" + (f"_{args.tag}" if args.tag else "") + ".csv"
    path = os.path.join(args.csv_dir, name)

    if args.all:
        cols = [f"ch{i+1}" for i in range(N_CHANNELS)]
        idx  = list(range(N_CHANNELS))
    else:
        cols = ["L_toe", "L_heel", "R_toe", "R_heel"]
        idx  = [4, 5, 6, 7]

    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["timestamp"] + cols)

    print(f"[Serial] {args.port} @ {args.baud}  ->  {path}")
    print(f"[Cols]   {cols}")
    if args.duration > 0:
        print(f"[Dur]    {args.duration:.1f} s 后自动停止 (或 Ctrl+C 提前结束)")
    else:
        print(f"按 Ctrl+C 停止.")

    reader = FrameReader(ser)
    t0 = time.time()
    n = 0
    last_report = t0
    stop_at = t0 + args.duration if args.duration > 0 else None

    try:
        while True:
            for ch in reader.read_frames():
                ts = time.time()
                w.writerow([f"{ts:.4f}"] + [ch[i] for i in idx])
                n += 1

            now = time.time()
            if stop_at is not None and now >= stop_at:
                print(f"\n[Done] 已到设定时长 {args.duration:.1f} s.")
                break
            if now - last_report >= 2.0:
                rate = n / max(1e-6, now - t0)
                remain = f"  剩余={stop_at-now:.1f}s" if stop_at else ""
                print(f"[Stat] frames={n}  ~{rate:.1f} Hz  buf={len(reader.buf)}{remain}")
                last_report = now
            time.sleep(0.002)
    except KeyboardInterrupt:
        print("\n[Done] 用户中断.")
    finally:
        f.close()
        ser.close()
        dur = time.time() - t0
        print(f"共 {n} 帧, 时长 {dur:.1f}s, 平均 {n/max(1e-6,dur):.1f} Hz")
        print(f"文件: {path}")


if __name__ == "__main__":
    main()
