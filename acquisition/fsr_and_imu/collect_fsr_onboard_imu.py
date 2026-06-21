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
PC-triggered ONBOARD 120 Hz IMU recording + FSR serial capture (offline).
=========================================================================
One PC script starts BOTH streams together, so the phone only has to film the
POF end-faces:

  * IMU  -> Movella DOT *onboard* recording at 120 Hz, started over BLE with
            ``startTimedRecording`` (logic from
            acquisition/imu/left_leg_analysis/left_leg_record.py). The samples
            are written to each DOT's internal flash with the sensor's own
            hardware clock -> no Bluetooth packet loss, true 120 Hz. After the
            run you still pull the data off over USB with ``left_leg_export.py``.
  * FSR  -> 12/4-channel serial board, recorded live on the PC wall clock
            (logic from acquisition/fsr_and_imu/collect_imu_fsr.py).

Why two clocks is fine: BLE/serial cannot be hardware-synced sample-by-sample.
Both streams share one ``go_epoch`` (time.time()) recorded in session_meta.txt,
and sync/align_fsr_imu.py refines the offset by cross-correlating the gait
events, so a few tens of ms of BLE command latency does not matter.

Workflow:
  1. python collect_fsr_onboard_imu.py --port COM11 -d 200 --tag walk1
     (films POF on the phone over the same window)
  2. Plug each DOT in over USB, then:  python left_leg_export.py
  3. sync/align_fsr_imu.py to align everything.

Run (Windows):
    python collect_fsr_onboard_imu.py
    python collect_fsr_onboard_imu.py --port COM11 -d 60 --tag walk1 --all
"""

import argparse
import csv
import threading
import time
from datetime import datetime

try:
    import winsound
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False

try:
    import movelladot_pc_sdk
except ImportError:
    print("[ERROR] Could not import 'movelladot_pc_sdk'.")
    print("        Install the official Movella DOT PC SDK wheel (same one")
    print("        left_leg_record.py uses) before running this script.")
    sys.exit(1)


# ============================================================
#                  USER CONFIG  (edit here)
# ============================================================
# --- IMU (BLE onboard recording) ---
# Standard MAC->leg mapping for this project:  tail :30 = LEFT, :3A = RIGHT.
SENSOR_MAP = {
    "D4:22:CD:00:7F:30": "L_Shank",
    "D4:22:CD:00:7F:3A": "R_Shank",
}
TARGET_ADDRESSES = set(a.upper() for a in SENSOR_MAP.keys())
IMU_OUTPUT_RATE = 120          # Hz - onboard recording is loss-free at 120 Hz
IMU_FILTER      = "Dynamic"    # onboard filter profile
SCAN_TIMEOUT_SEC = 12

# --- FSR (serial) ---
PORT        = "COM11"          # FSR serial port
BAUD        = 115200           # baud rate
RECORD_ALL_FSR = False         # False = only ch5-ch8 (L_toe,L_heel,R_toe,R_heel); True = all 12

# --- shared ---
DURATION_SEC        = 20     # capture length in seconds (also the DOT timed-recording length)
PRE_START_COUNTDOWN = 5        # beep countdown before GO
TAG                 = ""       # optional filename suffix, e.g. "walk1"
# One session = one folder, same layout as the old online collect_imu_fsr.py:
#   data/raw/sessions/session_<stamp>[_tag]/
#     FSRrec_<stamp>.csv     (FSR, written here at capture time)
#     session_meta.txt       (go_epoch, fsr info, sensor map)
#     L_Shank_<stamp>_*.csv  (IMU, dropped here later by export_imu.py)
#     R_Shank_<stamp>_*.csv
# export_imu.py learns the target folder from data/raw/imu/_last_recording.txt.
SESSIONS_DIR = os.path.join(pof_config.RAW_DIR, "sessions")
# ============================================================


# ---- FSR frame format (from fsr_recorder.py / collect_imu_fsr.py) ----
FSR_HEADER = b"\x40\x5C"
FSR_FRAME_LEN = 39             # header(2) + 12ch*3 + checksum(1)
FSR_N_CHANNELS = 12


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
    """Worker thread: open serial, wait for GO, record until stop/duration.
    Rows are stamped with absolute time.time() (the same wall clock as go_epoch)."""
    import serial  # local import so a missing pyserial only breaks FSR, not the whole run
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
    ser.reset_input_buffer()           # drop anything buffered before GO
    t0 = time.time()
    result["t0_epoch"] = t0
    n = 0
    started_event.set()                # signal main that FSR is live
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


class RecordCallback(movelladot_pc_sdk.XsDotCallback):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.detected_ports = []
        self.recording_stopped = set()   # set of MACs
        self.error = False

    def onAdvertisementFound(self, port_info):
        mac = port_info.bluetoothAddress().upper()
        if mac in TARGET_ADDRESSES:
            if not any(p.bluetoothAddress().upper() == mac for p in self.detected_ports):
                self.detected_ports.append(port_info)
                print(f"  -> found target: {mac} ({SENSOR_MAP.get(mac, '?')})")

    def onRecordingStopped(self, device):
        mac = device.bluetoothAddress().upper()
        with self._lock:
            self.recording_stopped.add(mac)
        print(f"  [{SENSOR_MAP.get(mac, mac)}] recording done")

    def onError(self, result, errorString):
        print(f"[SDK ERROR] {movelladot_pc_sdk.XsResultValueToString(result)}: {errorString}")
        self.error = True


def main():
    ap = argparse.ArgumentParser(description="PC-triggered onboard IMU + FSR capture")
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--duration", "-d", type=float, default=DURATION_SEC)
    ap.add_argument("--rate", type=int, default=IMU_OUTPUT_RATE, help="DOT onboard output rate (Hz)")
    ap.add_argument("--tag", default=TAG, help="optional filename suffix")
    ap.add_argument("--all", action="store_true", default=RECORD_ALL_FSR,
                    help="record all 12 FSR channels (default: only ch5-ch8)")
    args = ap.parse_args()
    duration = int(args.duration)

    print("=== PC-triggered onboard IMU (120 Hz) + FSR capture ===")
    v = movelladot_pc_sdk.XsVersion()
    movelladot_pc_sdk.xsdotsdkDllVersion(v)
    print(f"SDK: {v.toXsString()}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    session_dir = os.path.join(SESSIONS_DIR, f"session_{stamp}{suffix}")
    os.makedirs(session_dir, exist_ok=True)
    os.makedirs(pof_config.IMU_RAW, exist_ok=True)
    print(f"[DIR] session folder: {session_dir}")
    print("-" * 56)

    cb = RecordCallback()
    manager = movelladot_pc_sdk.XsDotConnectionManager()
    if manager is None:
        print("[ERROR] could not create XsDotConnectionManager")
        return
    manager.addXsDotCallbackHandler(cb)

    fsr_started = threading.Event()
    stop_event = threading.Event()
    fsr_result = {}
    fsr_thread = None
    go_epoch = None

    try:
        # 1. scan
        print("\n[1/5] scanning for DOTs ...")
        manager.enableDeviceDetection()
        t0 = time.time()
        while time.time() - t0 < SCAN_TIMEOUT_SEC:
            time.sleep(0.2)
            if len(cb.detected_ports) >= len(TARGET_ADDRESSES):
                break
        manager.disableDeviceDetection()
        if not cb.detected_ports:
            print("[ERROR] no target DOT found. Check power / MAC addresses.")
            return
        print(f"  -> found {len(cb.detected_ports)}/{len(TARGET_ADDRESSES)} target sensors")

        # 2. connect
        print("\n[2/5] opening ports ...")
        connected = []
        for port in cb.detected_ports:
            mac = port.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            print(f"  [{role}] openPort {mac} ...", end=" ", flush=True)
            ok = manager.openPort(port) or manager.openPort(port)
            if not ok:
                print(f"FAIL: {manager.lastResultText()}")
                continue
            dev = manager.device(port.deviceId())
            if dev is None:
                print("FAIL: null device handle")
                continue
            connected.append(dev)
            print("OK")
        if not connected:
            print("[ERROR] no device connected, aborting.")
            return

        # 3. configure (filter + 120 Hz output rate)
        print("\n[3/5] configuring sensors ...")
        for dev in connected:
            mac = dev.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            ok1 = dev.setOnboardFilterProfile(IMU_FILTER)
            ok2 = dev.setOutputRate(args.rate)
            print(f"  [{role}] Filter={IMU_FILTER}({'OK' if ok1 else 'FAIL'}), "
                  f"Rate={args.rate}Hz({'OK' if ok2 else 'FAIL'})")

        # 4. prepare FSR worker (opens serial, waits for GO)
        print("\n[4/5] preparing FSR serial ...")
        fsr_csv = os.path.join(session_dir, f"FSRrec_{stamp}{suffix}.csv")

        # countdown
        print(f"\n[5/5] ready. Beeping for {PRE_START_COUNTDOWN}s, then GO "
              f"(record {duration}s, film POF on the phone now).")
        for i in range(PRE_START_COUNTDOWN, 0, -1):
            print(f"  countdown {i} ...", end="\r", flush=True)
            if _HAS_WINSOUND:
                try: winsound.Beep(600, 200)
                except Exception: pass
            time.sleep(0.8)

        # GO: start FSR thread and DOT onboard recording together
        go_epoch = time.time()
        print(f"\nGO! recording {duration}s  (go_epoch={go_epoch:.4f})            ")
        if _HAS_WINSOUND:
            try: winsound.Beep(1000, 600)
            except Exception: pass

        fsr_thread = threading.Thread(
            target=fsr_capture_thread,
            args=(args.port, args.baud, fsr_csv, args.all, duration,
                  stop_event, fsr_started, fsr_result),
            daemon=True,
        )
        fsr_thread.start()
        fsr_started.wait(5.0)
        if fsr_result.get("error"):
            print(f"  [WARN] FSR not recording: {fsr_result['error']}")
        else:
            print("  [OK] FSR serial live")

        start_dt = datetime.now()
        # How many recordings are already on each DOT's flash? The new recording
        # this run creates will be index (pre_count + 1). This lets us record many
        # short segments (rec1, rec2, ...) and batch-export them all at the end,
        # mapping each flash recording back to its own session folder.
        pre_count = None
        for dev in connected:
            try:
                c = dev.recordingCount()
                if c is not None and c >= 0:
                    pre_count = c if pre_count is None else max(pre_count, c)
            except Exception:
                pass

        start_failed = []
        for dev in connected:
            mac = dev.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            if not dev.startTimedRecording(duration):
                err = dev.lastResultText()
                print(f"  [{role}] startTimedRecording FAILED: {err}")
                start_failed.append((role, err))
            else:
                print(f"  [{role}] onboard recording started")

        if start_failed:
            stop_event.set()
            print("\n" + "=" * 56)
            print("ABORTED: a DOT failed to start onboard recording:")
            for role, err in start_failed:
                print(f"   - [{role}] {err}")
            if any("could not start recording" in e.lower() for _, e in start_failed):
                print('\n"A device could not start recording" usually means the DOT')
                print("flash is full. Plug it in over USB and run: python erase_flash.py")
            return

        # clear stale onRecordingStopped events from a previous interrupted run
        time.sleep(0.5)
        with cb._lock:
            cb.recording_stopped.clear()

        # wait out the recording window (DOT uses its own hardware clock; we time locally)
        record_start = time.time()
        deadline = record_start + duration + 30
        last_report = 0
        while time.time() < deadline:
            time.sleep(0.2)
            with cb._lock:
                done_count = len(cb.recording_stopped)
            if done_count >= len(connected):
                break
            now = time.time()
            if now - record_start >= duration and not stop_event.is_set():
                stop_event.set()   # stop FSR right at the nominal end
            if now - last_report >= 1.0:
                last_report = now
                remain = max(0, duration - (now - record_start))
                print(f"  recording: {remain:5.1f}s left  "
                      f"(IMU done {done_count}/{len(connected)})", end="\r", flush=True)
        print()

        stop_event.set()
        if fsr_thread is not None:
            fsr_thread.join(timeout=5.0)

        with cb._lock:
            done = len(cb.recording_stopped)
        print(f"\nrecording finished: IMU {done}/{len(connected)} done, "
              f"FSR {fsr_result.get('frames')} frames "
              f"(~{(fsr_result.get('rate_hz') or 0):.1f} Hz)")

        # full session metadata, lives in the session folder (matches old layout)
        meta_path = os.path.join(session_dir, "session_meta.txt")
        with open(meta_path, "w", encoding="utf-8") as m:
            m.write("# onboard-IMU + FSR session metadata (all epochs are time.time() seconds)\n")
            m.write(f"session_folder={session_dir}\n")
            m.write(f"timestamp={stamp}\n")
            m.write(f"go_epoch={go_epoch:.6f}\n")
            m.write(f"fsr_t0_epoch={fsr_result.get('t0_epoch')}\n")
            m.write(f"duration_sec={duration}\n")
            m.write("imu_mode=onboard (flash), export over USB with export_imu.py\n")
            m.write(f"imu_output_rate={args.rate}\n")
            m.write(f"fsr_port={args.port}\n")
            m.write(f"fsr_measured_rate_hz={fsr_result.get('rate_hz')}\n")
            m.write(f"fsr_frames={fsr_result.get('frames')}\n")
            m.write(f"fsr_columns={fsr_result.get('cols')}\n")
            m.write(f"fsr_file={os.path.basename(fsr_csv)}\n")
            for mac, role in SENSOR_MAP.items():
                m.write(f"sensor_map[{mac.upper()}]={role}\n")
        print(f"[OK] FSR saved: {fsr_csv}")
        print(f"[OK] wrote {meta_path}")

        # append to the multi-recording manifest so export_imu.py can map THIS
        # flash recording (rec{N}) back to THIS session folder. Reset on erase.
        manifest_path = os.path.join(pof_config.IMU_RAW, "_session_manifest.tsv")
        existing_rows = 0
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as mf:
                    existing_rows = sum(1 for ln in mf
                                        if ln.strip() and not ln.startswith("#"))
            except Exception:
                existing_rows = 0
        rec_index = (pre_count + 1) if pre_count is not None else (existing_rows + 1)
        if pre_count is not None and pre_count != existing_rows:
            print(f"  [WARN] flash already holds {pre_count} recording(s) but manifest "
                  f"has {existing_rows} row(s); using flash index {rec_index}. If export "
                  f"mismaps, erase flash (resets the manifest) and start over.")
        try:
            os.makedirs(pof_config.IMU_RAW, exist_ok=True)
            new_file = not os.path.isfile(manifest_path)
            with open(manifest_path, "a", encoding="utf-8") as mf:
                if new_file:
                    mf.write("# rec_index\ttimestamp\ttag\tsession_folder\tgo_epoch\tduration_sec\n")
                mf.write(f"{rec_index}\t{stamp}\t{args.tag}\t{session_dir}\t"
                         f"{go_epoch:.6f}\t{duration}\n")
            print(f"[OK] manifest: this run = flash recording #{rec_index} "
                  f"-> {os.path.basename(session_dir)}")
        except Exception as _e:
            print(f"[WARN] could not write manifest: {_e}")

        # handoff pointer in IMU_RAW so export_imu.py knows which session folder
        # to drop the exported IMU CSVs into (keeps one session = one folder).
        try:
            os.makedirs(pof_config.IMU_RAW, exist_ok=True)
            info_path = os.path.join(pof_config.IMU_RAW, "_last_recording.txt")
            with open(info_path, "w", encoding="utf-8") as f:
                f.write(f"timestamp={stamp}\n")
                f.write(f"session_folder={session_dir}\n")
                f.write(f"duration_sec={duration}\n")
                f.write(f"output_rate={args.rate}\n")
                for mac, role in SENSOR_MAP.items():
                    f.write(f"{role}={mac}\n")
        except Exception as _e:
            print(f"[WARN] could not write _last_recording.txt: {_e}")

        print("\nNext steps (you can keep recording more short segments first):")
        print("  - Run this script again for the next segment; it becomes flash "
              "recording #N+1 (no export/erase needed between segments).")
        print("  - When done with ALL segments, export them all at once:")
        print("      1) Plug each DOT into USB (long-press the button for USB mode).")
        print("      2) python export_imu.py        (exports every rec into its session folder)")
        print("      3) python erase_flash.py       (clears flash AND resets the manifest)")
        print("  - Align each session: python ../../sync/align_fsr_imu.py --save")
        print(f"\nFSR + meta saved in: {session_dir}")

    finally:
        stop_event.set()
        print("\n[cleanup] closing BLE ...")
        try:
            manager.close()
        except Exception as e:
            print(f"  close error: {e}")
        print("done.")


if __name__ == "__main__":
    main()
