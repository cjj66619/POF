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
Synchronized IMU + FSR acquisition (offline).
=============================================
Captures TWO Movella DOT IMUs (both on the shanks) over BLE and a 4/12-channel
FSR board over serial, started together, into ONE timestamped session folder.

- IMU logic follows acquisition/imu/left_leg_analysis/left_leg_collection.py
- FSR logic follows acquisition/fsr/fsr_recorder.py
- Each stream keeps its NATIVE sampling rate (IMU ~30 Hz, FSR ~45 Hz). No
  resampling at capture time -- align afterwards with sync/ using timestamps.
- BLE and serial cannot be hardware-synced sample-by-sample. Instead both
  streams are stamped with the same PC wall clock (time.time()) and a shared
  GO instant is recorded in session_meta.txt, which is enough for offline
  alignment / cross-correlation.

NOTE (encoding): comments and console messages here are in English on purpose,
to avoid the CJK corruption seen when this file was authored. The signal logic
is identical to the reference scripts.

Run (Windows):
    python collect_imu_fsr.py
    python collect_imu_fsr.py --port COM12 -d 60 --tag walk1
"""

import argparse
import asyncio
import csv
import threading
import time
from datetime import datetime

import numpy as np
from bleak import BleakScanner, BleakClient

try:
    import winsound
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False

# Make the bundled Movella SDK importable (same search path as left_leg_collection.py)
_imu_root = os.path.join(pof_config.PROJECT_ROOT, "acquisition", "imu")
for _p in (_imu_root, os.path.join(_imu_root, "left_leg_analysis")):
    if _p not in sys.path:
        sys.path.append(_p)

try:
    from movella_dot_py.core.sensor import MovellaDOTSensor
    from movella_dot_py.models.data_structures import SensorConfiguration
    from movella_dot_py.models.enums import OutputRate, FilterProfile, PayloadMode
except ImportError:
    print("[ERROR] Could not import 'movella_dot_py' SDK.")
    print("        Make sure the 'movella_dot_py' package exists under acquisition/imu/.")
    sys.exit(1)


# ============================================================
#                  USER CONFIG  (edit here)
# ============================================================
# --- IMU (BLE) ---
# Both sensors are on the shanks. Tail :30 = LEFT leg, :3A = RIGHT leg.
SENSOR_MAP = {
    "D4:22:CD:00:7F:30": "Left_Shank",
    "D4:22:CD:00:7F:3A": "Right_Shank",
}
IMU_OUTPUT_RATE = OutputRate.RATE_30   # 30 Hz. Change suffix to tune (e.g. RATE_60).
IMU_FILTER      = FilterProfile.DYNAMIC
IMU_PAYLOAD     = PayloadMode.CUSTOM_MODE_5

# --- FSR (serial) ---
PORT        = "COM11"      # FSR serial port
BAUD        = 115200       # baud rate
RECORD_ALL_FSR = False     # False = only ch5-ch8 (L_toe,L_heel,R_toe,R_heel); True = all 12

# --- shared ---
DURATION_SEC        = 30   # capture length in seconds
PRE_START_COUNTDOWN = 5    # beep countdown before GO
TAG                 = ""   # optional filename suffix, e.g. "walk1"
# Output: one folder per session under data/raw/sessions/
SESSIONS_DIR = os.path.join(pof_config.RAW_DIR, "sessions")
# ============================================================


# ---- physical constants (from left_leg_collection.py) ----
G_CONST = 9.7949
DEG_TO_RAD = np.pi / 180.0

# ---- FSR frame format (from fsr_recorder.py) ----
FSR_HEADER = b"\x40\x5C"
FSR_FRAME_LEN = 39          # header(2) + 12ch*3 + checksum(1)
FSR_N_CHANNELS = 12


def quaternion_to_euler_rad(q):
    """Quaternion (w, x, y, z) -> Euler (roll, pitch, yaw) in rad."""
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    if np.abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def parse_fsr_frame(frame: bytes):
    if len(frame) != FSR_FRAME_LEN or frame[:2] != FSR_HEADER:
        return None
    if (sum(frame[:-1]) & 0xFF) != frame[-1]:
        return None
    return [int.from_bytes(frame[2 + 3 * k: 5 + 3 * k], "big") for k in range(FSR_N_CHANNELS)]


class FsrFrameReader:
    def __init__(self, ser):
        self.ser = ser
        self.buf = bytearray()

    def read_frames(self):
        chunk = self.ser.read(self.ser.in_waiting or 1)
        if chunk:
            self.buf.extend(chunk)
        while True:
            i = self.buf.find(FSR_HEADER)
            if i < 0:
                if len(self.buf) > 1:
                    del self.buf[:-1]
                return
            if len(self.buf) - i < FSR_FRAME_LEN:
                if i > 0:
                    del self.buf[:i]
                return
            frame = bytes(self.buf[i: i + FSR_FRAME_LEN])
            ch = parse_fsr_frame(frame)
            if ch is None:
                del self.buf[: i + 1]
                continue
            del self.buf[: i + FSR_FRAME_LEN]
            yield ch


def fsr_capture_thread(port, baud, csv_path, record_all, duration, stop_event, started_event, result):
    """Runs in a worker thread. Opens serial, waits for GO, records until stop/duration.
    Writes rows live with absolute time.time() stamps (same clock as IMU pc_timestamps)."""
    import serial  # local import so a missing pyserial only breaks FSR, not the whole script
    try:
        ser = serial.Serial(port, baud, timeout=0.05)
    except Exception as e:
        result["error"] = f"open serial {port} failed: {e}"
        started_event.set()
        return

    if record_all:
        cols = [f"ch{i+1}" for i in range(FSR_N_CHANNELS)]
        idx = list(range(FSR_N_CHANNELS))
    else:
        cols = ["L_toe", "L_heel", "R_toe", "R_heel"]
        idx = [4, 5, 6, 7]

    f = open(csv_path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["timestamp"] + cols)

    reader = FsrFrameReader(ser)
    ser.reset_input_buffer()          # drop anything buffered before GO
    t0 = time.time()
    result["t0_epoch"] = t0
    n = 0
    started_event.set()               # signal main that FSR is live
    stop_at = t0 + duration if duration > 0 else None
    try:
        while not stop_event.is_set():
            for ch in reader.read_frames():
                ts = time.time()
                w.writerow([f"{ts:.4f}"] + [ch[i] for i in idx])
                n += 1
            now = time.time()
            if stop_at is not None and now >= stop_at:
                break
            time.sleep(0.002)
    finally:
        f.close()
        ser.close()
        result["frames"] = n
        result["cols"] = cols
        result["path"] = csv_path
        result["rate_hz"] = n / max(1e-6, time.time() - t0)


async def connect_sensor_with_retry(address, role, config):
    """Single robust BLE connect (copied from left_leg_collection.py)."""
    sensor = MovellaDOTSensor(config)
    sensor.custom_role = role
    sensor.custom_mac = address
    max_retries = 5
    for attempt in range(max_retries):
        try:
            print(f"  [{role}] connecting (try {attempt+1}/{max_retries}) ...", end=" ", flush=True)
            device = await BleakScanner.find_device_by_address(address, timeout=10.0)
            if not device:
                print("not found, retrying ...")
                await asyncio.sleep(2.0)
                continue
            sensor.client = BleakClient(device)
            await sensor.client.connect(timeout=25.0)
            if sensor.client.is_connected:
                print("OK")
                print(f"    -> configuring {role} ...", end=" ")
                await sensor.identify_sensor()
                await sensor.configure_sensor()
                print("done.")
                return sensor
            else:
                print("connection state not ready.")
        except Exception as e:
            print(f"\n    [WARN] failed: {e}")
            try:
                if sensor.client:
                    await sensor.client.disconnect()
            except Exception:
                pass
            if attempt < max_retries - 1:
                wait_time = 4.0 + attempt
                print(f"    waiting {wait_time:.1f}s ...")
                await asyncio.sleep(wait_time)
            else:
                print(f"    [ERROR] could not connect {role}.")
    return None


def save_imu_csv(sensor, save_dir, timestamp_str, global_t0):
    data = sensor.get_collected_data()
    if not data or len(data.get('timestamps', [])) == 0:
        print(f"  [WARN] {sensor.custom_role}: no data")
        return None
    filename = os.path.join(save_dir, f"{sensor.custom_role}_{timestamp_str}.csv")
    timestamps = data['timestamps']
    pc_timestamps = data.get('pc_timestamps', None)
    quats = data['quaternions']
    accs = data['accelerations']
    gyros = data['angular_velocities']
    use_pc = pc_timestamps is not None and len(pc_timestamps) == len(timestamps) and global_t0 is not None
    t0_local = timestamps[0]
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Time(s)",
            "Acc_X(g)", "Acc_Y(g)", "Acc_Z(g)",
            "Gyr_X(rad/s)", "Gyr_Y(rad/s)", "Gyr_Z(rad/s)",
            "Roll(rad)", "Pitch(rad)", "Yaw(rad)",
            "Quat_W", "Quat_X", "Quat_Y", "Quat_Z",
        ])
        for i in range(len(timestamps)):
            acc_g = accs[i] / G_CONST
            gyr_rad = gyros[i] * DEG_TO_RAD
            r, p, y = quaternion_to_euler_rad(quats[i])
            q = quats[i]
            if use_pc:
                t_rel = pc_timestamps[i] - global_t0
            else:
                t_rel = (timestamps[i] - t0_local) / 1e6
            writer.writerow([
                f"{t_rel:.6f}",
                f"{acc_g[0]:.6f}", f"{acc_g[1]:.6f}", f"{acc_g[2]:.6f}",
                f"{gyr_rad[0]:.6f}", f"{gyr_rad[1]:.6f}", f"{gyr_rad[2]:.6f}",
                f"{r:.6f}", f"{p:.6f}", f"{y:.6f}",
                f"{q[0]:.6f}", f"{q[1]:.6f}", f"{q[2]:.6f}", f"{q[3]:.6f}",
            ])
    print(f"  [OK] saved {os.path.basename(filename)} ({len(timestamps)} rows)")
    return filename


async def main():
    ap = argparse.ArgumentParser(description="Synchronized IMU + FSR capture")
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--duration", "-d", type=float, default=DURATION_SEC)
    ap.add_argument("--tag", default=TAG, help="optional filename suffix")
    ap.add_argument("--all", action="store_true", default=RECORD_ALL_FSR,
                    help="record all 12 FSR channels (default: only ch5-ch8)")
    args = ap.parse_args()

    print("=== Synchronized IMU + FSR acquisition (offline) ===")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    session_dir = os.path.join(SESSIONS_DIR, f"session_{stamp}{suffix}")
    os.makedirs(session_dir, exist_ok=True)
    print(f"[DIR] session folder: {session_dir}")
    print("-" * 50)

    # 1. pre-scan for IMUs
    print("\n[1/6] scanning for IMUs ...")
    target = set(SENSOR_MAP.keys())
    devices = await BleakScanner.discover(timeout=5.0)
    found = [d for d in devices if d.address in target]
    print(f"  -> found {len(found)}/{len(target)} target sensors")
    if not found:
        print("[ERROR] no target IMU found. Check power / MAC addresses.")
        return

    # 2. configure + connect IMUs
    config = SensorConfiguration(
        output_rate=IMU_OUTPUT_RATE,
        filter_profile=IMU_FILTER,
        payload_mode=IMU_PAYLOAD,
    )
    sensors = []
    print("\n[2/6] connecting IMUs ...")
    for address, role in SENSOR_MAP.items():
        s = await connect_sensor_with_retry(address, role, config)
        if s:
            sensors.append(s)
            if len(sensors) < len(SENSOR_MAP):
                print("  (BLE cooldown 3s ...)")
                await asyncio.sleep(3.0)
    if not sensors:
        print("[ERROR] no IMU connected.")
        return

    # 3. prepare FSR worker thread (opens serial, waits for GO)
    print("\n[3/6] preparing FSR serial ...")
    fsr_csv = os.path.join(session_dir, f"FSRrec_{stamp}{suffix}.csv")
    stop_event = threading.Event()
    fsr_started = threading.Event()
    fsr_result = {}
    loop = asyncio.get_running_loop()

    try:
        # 4. countdown
        print(f"\n[4/6] ready. Beeping for {PRE_START_COUNTDOWN}s, then GO.")
        for i in range(PRE_START_COUNTDOWN, 0, -1):
            print(f"  countdown {i} ...", end="\r", flush=True)
            if _HAS_WINSOUND:
                winsound.Beep(600, 200)
            await asyncio.sleep(0.8)

        # 5. GO: start FSR thread and IMU measurement together
        go_epoch = time.time()
        print(f"\n[5/6] GO! recording {args.duration:.0f}s  (t0={go_epoch:.4f})")
        if _HAS_WINSOUND:
            loop.run_in_executor(None, winsound.Beep, 1000, 800)

        fsr_future = loop.run_in_executor(
            None, fsr_capture_thread,
            args.port, args.baud, fsr_csv, args.all, args.duration,
            stop_event, fsr_started, fsr_result,
        )
        # wait until the FSR thread is actually live (serial opened + buffer flushed)
        await loop.run_in_executor(None, fsr_started.wait, 5.0)
        if fsr_result.get("error"):
            print(f"  [WARN] FSR not recording: {fsr_result['error']}")

        start_ts = datetime.now()
        for s in sensors:
            await s.start_measurement()
            await asyncio.sleep(0.1)

        # capture loop
        for i in range(int(args.duration), 0, -1):
            print(f"  recording: {i}s left ...", end="\r")
            await asyncio.sleep(1)
        print("\n  time up, stopping ...")

        for s in sensors:
            await s.stop_measurement()
            await asyncio.sleep(0.1)
        stop_event.set()
        await fsr_future
        await asyncio.sleep(0.5)

        # 6. save
        print("\n[6/6] saving ...")
        timestamp_str = start_ts.strftime("%Y%m%d_%H%M%S")
        global_t0 = None
        for s in sensors:
            d = s.get_collected_data()
            pc_ts = d.get('pc_timestamps', []) if d else []
            if len(pc_ts) > 0:
                global_t0 = pc_ts[0] if global_t0 is None else min(global_t0, pc_ts[0])

        imu_files = []
        for s in sensors:
            try:
                fn = save_imu_csv(s, session_dir, timestamp_str, global_t0)
                if fn:
                    imu_files.append((s.custom_role, fn))
            except Exception as e:
                print(f"  [ERROR] saving {s.custom_role}: {e}")

        # session metadata for alignment
        meta_path = os.path.join(session_dir, "session_meta.txt")
        with open(meta_path, "w", encoding="utf-8") as m:
            m.write("# IMU + FSR session metadata (all epochs are time.time() seconds)\n")
            m.write(f"session_folder = {session_dir}\n")
            m.write(f"go_epoch = {go_epoch:.6f}\n")
            m.write(f"imu_global_t0_epoch = {global_t0}\n")
            m.write(f"fsr_t0_epoch = {fsr_result.get('t0_epoch')}\n")
            m.write(f"duration_sec = {args.duration}\n")
            m.write(f"imu_output_rate = {IMU_OUTPUT_RATE}\n")
            m.write(f"fsr_port = {args.port}\n")
            m.write(f"fsr_measured_rate_hz = {fsr_result.get('rate_hz')}\n")
            m.write(f"fsr_frames = {fsr_result.get('frames')}\n")
            m.write(f"fsr_columns = {fsr_result.get('cols')}\n")
            for role, fn in imu_files:
                m.write(f"imu_file[{role}] = {os.path.basename(fn)}\n")
            for addr, role in SENSOR_MAP.items():
                m.write(f"sensor_map[{addr}] = {role}\n")
        print(f"  [OK] wrote {os.path.basename(meta_path)}")
        print(f"\nDone. IMU rows use Time(s); to put IMU on the FSR wall clock add imu_global_t0_epoch.")
        print(f"All files in: {session_dir}")

    finally:
        print("\ndisconnecting IMUs ...")
        stop_event.set()
        for s in sensors:
            if getattr(s, "client", None):
                try:
                    await s.client.disconnect()
                except Exception:
                    pass


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
