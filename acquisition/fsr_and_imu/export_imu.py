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
左腿步态采集 - 阶段 2：USB 导出板载录制
============================================

把 DOT 通过 USB 线接到电脑（每台 DOT 长按按钮进入 USB 模式，LED 显示 USB 图标），
本脚本自动检测所有 USB 连接的 DOT，导出最近一次录制为 CSV。

输出 CSV 格式与 BLE 实时采集脚本保持一致：
    Time(s), Acc(g), Gyr(rad/s), Roll/Pitch/Yaw(rad), Quat(w,x,y,z)
Time(s) 以该传感器自身首帧为 0（板载时基，每台 DOT 时钟独立）。

依赖：movelladot_pc_sdk, numpy
"""

import os
import sys
import csv
import time
import threading
from datetime import datetime
from collections import defaultdict

import numpy as np
import movelladot_pc_sdk

try:
    import serial.tools.list_ports as _list_ports
except ImportError:
    _list_ports = None

# ==========================================
# 配置
# ==========================================
MAC_TO_ROLE = {
    "D4:22:CD:00:7F:30": "L_Shank",   # tail :30 = LEFT leg
    "D4:22:CD:00:7F:3A": "R_Shank",   # tail :3A = RIGHT leg
}

G_CONST = 9.7949
DEG_TO_RAD = np.pi / 180.0
EXPORT_TIMEOUT_SEC = 120  # 单台导出最长等待


def quaternion_to_euler_rad(q):
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = np.copysign(np.pi / 2, sinp) if np.abs(sinp) >= 1 else np.arcsin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


# ==========================================
# 回调：缓存 USB 导出过来的 packets
# ==========================================
class ExportCallback(movelladot_pc_sdk.XsDotCallback):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.packets = defaultdict(list)  # device_id_str -> [XsDataPacket]
        self.export_done = set()          # device_id_str
        self.error = False

    def onRecordedDataAvailable(self, device, packet):
        try:
            did = device.deviceId().toXsString()
        except Exception:
            did = str(device)
        with self._lock:
            self.packets[did].append(movelladot_pc_sdk.XsDataPacket(packet))

    def onRecordedDataDone(self, device):
        try:
            did = device.deviceId().toXsString()
        except Exception:
            did = str(device)
        with self._lock:
            self.export_done.add(did)
        print(f"\n  [{did}] 导出完成")

    def onError(self, result, errorString):
        print(f"[SDK ERROR] {movelladot_pc_sdk.XsResultValueToString(result)}: {errorString}")
        self.error = True


def _vec3(v):
    if v is None: return None
    for getter in (
        lambda: (v[0], v[1], v[2]),
        lambda: (v.x(), v.y(), v.z()),
        lambda: (v.value(0), v.value(1), v.value(2)),
    ):
        try:
            a, b, c = getter()
            return float(a), float(b), float(c)
        except Exception:
            continue
    return None


def _quat(q):
    if q is None: return None
    for getter in (
        lambda: (q.w(), q.x(), q.y(), q.z()),
        lambda: (q[0], q[1], q[2], q[3]),
    ):
        try:
            w, x, y, z = getter()
            return float(w), float(x), float(y), float(z)
        except Exception:
            continue
    return None


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = pof_config.IMU_RAW
    os.makedirs(save_dir, exist_ok=True)

    # 读取阶段 1 的会话标记，用于 CSV 命名
    sess_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_folder = None
    info_path = os.path.join(pof_config.IMU_RAW, "_last_recording.txt")
    if os.path.isfile(info_path):
        try:
            for line in open(info_path, encoding="utf-8"):
                if line.startswith("timestamp="):
                    sess_ts = line.split("=", 1)[1].strip()
                elif line.startswith("session_folder="):
                    session_folder = line.split("=", 1)[1].strip()
        except Exception:
            pass
    # one session = one folder: if the capture recorded a session folder,
    # export the IMU CSVs into it (next to FSRrec_*.csv + session_meta.txt).
    if session_folder and os.path.isdir(session_folder):
        save_dir = session_folder

    # multi-recording manifest: maps each flash recording index -> its own
    # session folder + timestamp. Lets you accumulate many short onboard
    # recordings (rec1, rec2, ...) and export them all at once, with each one
    # landing in the correct session folder next to its FSR + meta.
    rec_manifest = {}
    manifest_path = os.path.join(pof_config.IMU_RAW, "_session_manifest.tsv")
    if os.path.isfile(manifest_path):
        try:
            for line in open(manifest_path, encoding="utf-8"):
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                try:
                    idx = int(parts[0])
                except ValueError:
                    continue
                rec_manifest[idx] = {
                    "timestamp": parts[1],
                    "tag": parts[2],
                    "session_folder": parts[3],
                }
        except Exception as _e:
            print(f"[WARN] could not read manifest: {_e}")
    if rec_manifest:
        print(f"📒 manifest: {len(rec_manifest)} recording(s) mapped to session folders")

    print("=== 左腿步态采集 - 阶段 2：USB 导出 ===")
    v = movelladot_pc_sdk.XsVersion()
    movelladot_pc_sdk.xsdotsdkDllVersion(v)
    print(f"🔧 SDK: {v.toXsString()}")
    print(f"📂 输出目录: {save_dir}")
    print(f"🕒 会话时间戳: {sess_ts}")
    print("-" * 56)

    cb = ExportCallback()
    manager = movelladot_pc_sdk.XsDotConnectionManager()
    if manager is None:
        print("❌ 无法创建 manager"); return
    manager.addXsDotCallbackHandler(cb)

    try:
        # 1. 列出系统里所有 Movella DOT FTDI 端口（VID=0403, PID=6015）
        print("\n[1/3] 扫描 Movella DOT USB 端口...", flush=True)
        if _list_ports is None:
            print("❌ 缺少 pyserial。请先 `pip install pyserial`。")
            return
        com_candidates = []
        for p in _list_ports.comports():
            hwid = (p.hwid or "").upper()
            if "VID:PID=0403:6015" in hwid or "VID_0403&PID_6015" in hwid:
                com_candidates.append(p.device)
        # 也能让用户手动覆盖，比如设环境变量 POF_DOT_COMS=COM24,COM23
        env_override = os.environ.get("POF_DOT_COMS", "").strip()
        if env_override:
            com_candidates = [s.strip().upper() for s in env_override.replace("，", ",").split(",") if s.strip()]
            print(f"  使用环境变量 POF_DOT_COMS = {com_candidates}")
        if not com_candidates:
            print("❌ 没找到 Movella DOT FTDI 端口 (VID:PID=0403:6015)。")
            print("   把 DOT 放回充电盒，盒子接 USB；或者 DOT 用数据线直连。")
            print("   也可设环境变量 POF_DOT_COMS=COM24 来强制指定。")
            return
        print(f"  -> 找到 {len(com_candidates)} 个候选端口: {', '.join(com_candidates)}")

        # 2. 对每个 COM 端口 openPort（先试 921600，再试其他常见 baud）
        print("\n[2/3] 打开 USB 端口...")
        usb_devices = []
        BAUDS_TO_TRY = (921600, 2000000, 460800, 230400, 115200)
        seen_dids = set()  # 避免重复打开同一个 deviceId
        for com in com_candidates:
            opened = False
            for baud in BAUDS_TO_TRY:
                try:
                    pi = movelladot_pc_sdk.XsPortInfo(com, baud)
                except Exception as e:
                    print(f"  {com} 构造 XsPortInfo 失败: {e}")
                    break
                if manager.openPort(pi):
                    dev = manager.usbDevice(pi.deviceId())
                    if dev is None:
                        try: manager.closePort(pi)
                        except Exception: pass
                        continue
                    did = dev.deviceId().toXsString()
                    if did in seen_dids:
                        try: manager.closePort(pi)
                        except Exception: pass
                        opened = True
                        break
                    seen_dids.add(did)
                    usb_devices.append(dev)
                    print(f"  {com} @ {baud} ✅ id={did}, productCode={dev.productCode()}")
                    opened = True
                    break
            if not opened:
                print(f"  {com} ❌ 所有波特率失败（可能是空槽 / 其它 FTDI 设备）")

        if not usb_devices:
            print("❌ 没成功打开任何 USB 设备")
            return

        # 准备导出字段
        exportData = movelladot_pc_sdk.XsIntArray()
        exportData.push_back(movelladot_pc_sdk.RecordingData_Timestamp)
        # 优先 Quaternion；同时拿 Acceleration 和 AngularVelocity
        try:
            exportData.push_back(movelladot_pc_sdk.RecordingData_Quaternion)
        except Exception:
            print("  ⚠️ RecordingData_Quaternion 不可用，回退 Euler")
            exportData.push_back(movelladot_pc_sdk.RecordingData_Euler)
        exportData.push_back(movelladot_pc_sdk.RecordingData_Acceleration)
        exportData.push_back(movelladot_pc_sdk.RecordingData_AngularVelocity)
        try:
            exportData.push_back(movelladot_pc_sdk.RecordingData_Status)
        except Exception:
            pass

        # 3. 逐台、逐段录制全部导出
        # 通过环境变量控制只导某些 rec_idx：POF_REC_IDX=3,4,5
        rec_filter = os.environ.get("POF_REC_IDX", "").strip()
        rec_filter_set = None
        if rec_filter:
            rec_filter_set = set()
            for tok in rec_filter.replace("，", ",").split(","):
                tok = tok.strip()
                if tok.isdigit(): rec_filter_set.add(int(tok))
            print(f"  仅导出录制 #{sorted(rec_filter_set)}")

        print("\n[3/3] 导出录制...")
        for dev in usb_devices:
            did = dev.deviceId().toXsString()
            mac = ":".join(did[i:i+2] for i in range(0, len(did), 2))[-17:]  # 兜底
            try:
                bt = dev.bluetoothAddress() if hasattr(dev, "bluetoothAddress") else None
                if bt: mac = bt.upper()
            except Exception:
                pass
            if mac.upper() not in MAC_TO_ROLE:
                print(f"  [skip] 非目标 DOT: id={did} mac={mac}")
                continue
            role = MAC_TO_ROLE[mac.upper()]

            rec_count = dev.recordingCount()
            if rec_count <= 0:
                print(f"  [{role}] ❌ 无可用录制")
                continue
            print(f"  [{role}] 板载共 {rec_count} 段录制")

            for rec_idx in range(1, rec_count + 1):
                if rec_filter_set is not None and rec_idx not in rec_filter_set:
                    continue

                recInfo = dev.getRecordingInfo(rec_idx)
                if recInfo.empty():
                    print(f"    #{rec_idx} ⚠️ 录制信息为空，跳过")
                    continue

                # 用录制自身时长 + 索引区分多段
                dur_s = recInfo.totalRecordingTime() or 0
                tag = f"rec{rec_idx:02d}_{dur_s}s"

                # route this recording into its own session folder via the manifest
                m = rec_manifest.get(rec_idx)
                if m and os.path.isdir(m["session_folder"]):
                    out_dir = m["session_folder"]
                    out_ts = m["timestamp"]
                    print(f"    #{rec_idx} -> session {os.path.basename(out_dir)}")
                elif m:
                    out_dir = save_dir
                    out_ts = m["timestamp"]
                    print(f"    #{rec_idx} ⚠️ session folder missing ({m['session_folder']}), "
                          f"saving to {out_dir}")
                else:
                    out_dir = save_dir
                    out_ts = sess_ts
                    if rec_manifest:
                        print(f"    #{rec_idx} ⚠️ not in manifest, saving to {out_dir}")
                print(f"    #{rec_idx} 导出中  ({dur_s}s, {recInfo.storageSize()} bytes) ...")

                # 清空该设备旧 packets
                with cb._lock:
                    cb.packets[did].clear()
                    cb.export_done.discard(did)

                if not dev.selectExportData(exportData):
                    print(f"      ❌ selectExportData 失败: {dev.lastResultText()}")
                    continue

                backup_csv = os.path.join(out_dir, f"_raw_{role}_{out_ts}_{tag}.csv")
                dev.enableLogging(backup_csv)

                if not dev.startExportRecording(rec_idx):
                    print(f"      ❌ startExportRecording 失败: {dev.lastResultText()}")
                    dev.disableLogging()
                    continue

                # 等导出完成
                t0 = time.time()
                while time.time() - t0 < EXPORT_TIMEOUT_SEC:
                    with cb._lock:
                        if did in cb.export_done:
                            break
                        n = len(cb.packets[did])
                    print(f"      packets={n} ({int(time.time()-t0)}s)   ", end="\r")
                    time.sleep(0.3)
                print()

                dev.stopExportRecording()
                dev.disableLogging()

                with cb._lock:
                    pkts = list(cb.packets[did])

                csv_path = os.path.join(out_dir, f"{role}_{out_ts}_{tag}.csv")
                n_written = _write_csv(pkts, csv_path)
                rate = n_written / dur_s if dur_s else 0
                print(f"      ✅ {n_written} 行 ({rate:.1f} Hz) -> {os.path.basename(csv_path)}")

    finally:
        print("\n[清理] 关闭连接...")
        try:
            manager.close()
        except Exception as e:
            print(f"  关闭异常: {e}")
        print("完成。")


def _write_csv(pkts, path):
    if not pkts:
        return 0
    # 找最早 sampleTimeFine 作为 0 点
    t0 = None
    for p in pkts:
        try:
            t = p.sampleTimeFine()
            t0 = t if t0 is None else min(t0, t)
        except Exception:
            pass
    if t0 is None:
        return 0

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Time(s)",
            "Acc_X(g)", "Acc_Y(g)", "Acc_Z(g)",
            "Gyr_X(rad/s)", "Gyr_Y(rad/s)", "Gyr_Z(rad/s)",
            "Roll(rad)", "Pitch(rad)", "Yaw(rad)",
            "Quat_W", "Quat_X", "Quat_Y", "Quat_Z",
        ])
        n = 0
        for p in pkts:
            try:
                t_us = p.sampleTimeFine()
            except Exception:
                continue
            t_rel = (t_us - t0) / 1e6

            q = None
            try: q = _quat(p.orientationQuaternion())
            except Exception: q = None

            acc = None
            for name in ("calibratedAcceleration", "freeAcceleration"):
                getter = getattr(p, name, None)
                if callable(getter):
                    try:
                        acc = _vec3(getter())
                        if acc is not None: break
                    except Exception: pass

            gyr = None
            getter = getattr(p, "calibratedGyroscopeData", None)
            if callable(getter):
                try: gyr = _vec3(getter())
                except Exception: gyr = None

            if q is None and acc is None and gyr is None:
                continue

            qw, qx, qy, qz = q if q else (1.0, 0.0, 0.0, 0.0)
            ax, ay, az = acc if acc else (0.0, 0.0, 0.0)
            gx, gy, gz = gyr if gyr else (0.0, 0.0, 0.0)

            ax_g, ay_g, az_g = ax / G_CONST, ay / G_CONST, az / G_CONST
            gx_r, gy_r, gz_r = gx * DEG_TO_RAD, gy * DEG_TO_RAD, gz * DEG_TO_RAD
            r, pt, y = quaternion_to_euler_rad((qw, qx, qy, qz))

            writer.writerow([
                f"{t_rel:.6f}",
                f"{ax_g:.6f}", f"{ay_g:.6f}", f"{az_g:.6f}",
                f"{gx_r:.6f}", f"{gy_r:.6f}", f"{gz_r:.6f}",
                f"{r:.6f}", f"{pt:.6f}", f"{y:.6f}",
                f"{qw:.6f}", f"{qx:.6f}", f"{qy:.6f}", f"{qz:.6f}",
            ])
            n += 1
    return n


if __name__ == "__main__":
    main()
