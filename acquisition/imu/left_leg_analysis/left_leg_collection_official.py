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
左小腿步态数据采集 - 官方 Movella DOT PC SDK 版本（硬件 Sync）
================================================================

特点：
  - 使用官方 movelladot_pc_sdk，PC 自带蓝牙连接（无需 USB dongle）
  - 多设备硬件同步 (manager.startSync)，跨传感器时间轴亚毫秒级对齐
  - 30 Hz CustomMode5：quat + acc(原始) + gyro
  - CSV 字段与 bleak 版本保持一致：Time(s), Acc(g), Gyr(rad/s), Euler(rad), Quat
  - Time(s) 来自 packet.sampleTimeFine()（硬件同步时基），以两路最早样本为 0

依赖：
  pip install movelladot_pc_sdk-2023.6.0-cp38-none-win_amd64.whl pynput
  (wheel 位于 C:\\Program Files\\Movella\\DOT PC SDK 2023.6\\SDK Files\\Python\\x64\\)
"""

import os
import sys
import csv
import time
import threading
from collections import defaultdict
from datetime import datetime

import numpy as np
import movelladot_pc_sdk
import winsound

# ==========================================
# ⚙️ 配置
# ==========================================
SENSOR_MAP = {
    "D4:22:CD:00:7F:2D": "Left_Shank",
    "D4:22:CD:00:7F:3A": "Left_Foot",
}
TARGET_ADDRESSES = set(SENSOR_MAP.keys())

OUTPUT_RATE = 60                # Hz
COLLECTION_TIME_SEC = 30        # 秒
FILTER_PROFILE = "General"      # 可选 "General" / "Dynamic"
PAYLOAD_MODE = movelladot_pc_sdk.XsPayloadMode_CustomMode5  # quat + acc + gyro
SCAN_TIMEOUT_SEC = 12

# ==========================================
# 物理常量
# ==========================================
G_CONST = 9.7949
DEG_TO_RAD = np.pi / 180.0


def quaternion_to_euler_rad(q):
    """四元数 (w, x, y, z) -> Roll, Pitch, Yaw (rad)"""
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


# ==========================================
# 回调：缓冲实时数据 + 仅收录目标 MAC
# ==========================================
class GaitCallback(movelladot_pc_sdk.XsDotCallback):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.detected_ports = []   # XsPortInfo 列表（仅目标 MAC）
        self.packets = defaultdict(list)  # mac(str, 大写) -> List[XsDataPacket]
        self.error = False

    def onAdvertisementFound(self, port_info):
        mac = port_info.bluetoothAddress().upper()
        if mac in TARGET_ADDRESSES:
            # 避免重复添加同一台
            if not any(p.bluetoothAddress().upper() == mac for p in self.detected_ports):
                self.detected_ports.append(port_info)
                print(f"  -> 发现目标设备: {mac} ({SENSOR_MAP.get(mac, '?')})")

    def onLiveDataAvailable(self, device, packet):
        mac = device.portInfo().bluetoothAddress().upper()
        with self._lock:
            # 拷贝一份 packet（onLiveDataAvailable 的 packet 引用会被复用）
            self.packets[mac].append(movelladot_pc_sdk.XsDataPacket(packet))

    def onError(self, result, errorString):
        print(f"[SDK ERROR] {movelladot_pc_sdk.XsResultValueToString(result)}: {errorString}")
        self.error = True

    def onDeviceStateChanged(self, device, newState, oldState):
        if newState == movelladot_pc_sdk.XDS_Destructing:
            mac = device.bluetoothAddress()
            print(f"[STATE] {mac} 已下电 / 断开")


# ==========================================
# 主流程
# ==========================================
def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = pof_config.IMU_RAW
    os.makedirs(save_dir, exist_ok=True)

    print("=== 左小腿步态数据采集 (官方 SDK + 硬件 Sync) ===")
    print(f"📂 数据存储路径: {save_dir}")

    # SDK 版本
    v = movelladot_pc_sdk.XsVersion()
    movelladot_pc_sdk.xsdotsdkDllVersion(v)
    print(f"🔧 Movella DOT SDK: {v.toXsString()}")
    print("-" * 56)

    cb = GaitCallback()
    manager = movelladot_pc_sdk.XsDotConnectionManager()
    if manager is None:
        print("❌ 无法创建 XsDotConnectionManager")
        return
    manager.addXsDotCallbackHandler(cb)

    try:
        # 1. 扫描
        print("\n[1/5] 扫描蓝牙广播...")
        manager.enableDeviceDetection()
        t0 = time.time()
        while time.time() - t0 < SCAN_TIMEOUT_SEC:
            time.sleep(0.2)
            if len(cb.detected_ports) >= len(TARGET_ADDRESSES):
                break
        manager.disableDeviceDetection()
        if not cb.detected_ports:
            print("❌ 没扫到目标传感器，检查开机和距离。")
            return
        print(f"  -> 共扫到 {len(cb.detected_ports)} / {len(TARGET_ADDRESSES)} 台目标设备")

        # 2. 连接
        print("\n[2/5] 建立连接...")
        connected_devices = []
        for port in cb.detected_ports:
            mac = port.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            print(f"  [{role}] openPort {mac} ...", end=" ", flush=True)
            ok = manager.openPort(port)
            if not ok:
                # 重试一次
                ok = manager.openPort(port)
            if not ok:
                print(f"❌ 失败: {manager.lastResultText()}")
                continue
            dev = manager.device(port.deviceId())
            if dev is None:
                print("❌ 无法获取 device 对象")
                continue
            connected_devices.append(dev)
            print("✅")

        if len(connected_devices) < len(TARGET_ADDRESSES):
            print(f"⚠️ 仅连接 {len(connected_devices)} 台，期望 {len(TARGET_ADDRESSES)} 台。继续？(yes/no): ", end="")
            if input().strip().lower() != "yes":
                return

        # 3. 配置（同 profile / 同采样率）
        print("\n[3/5] 配置传感器...")
        for dev in connected_devices:
            mac = dev.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            if dev.setOnboardFilterProfile(FILTER_PROFILE):
                print(f"  [{role}] Filter -> {FILTER_PROFILE}")
            else:
                print(f"  [{role}] ⚠️ 设置 filter 失败")
            if dev.setOutputRate(OUTPUT_RATE):
                print(f"  [{role}] OutputRate -> {OUTPUT_RATE} Hz")
            else:
                print(f"  [{role}] ⚠️ 设置采样率失败")

        # 4. 硬件同步（约 14 秒）
        print("\n[4/5] 启动硬件 Sync (~14s)...")
        # root 选择最后一台（与官方示例一致，且 root 最后进入 measurement）
        root_addr = connected_devices[-1].bluetoothAddress()
        print(f"   Root: {root_addr}")
        if not manager.startSync(root_addr):
            print(f"   首次 startSync 失败: {manager.lastResultText()}")
            if manager.lastResult() != movelladot_pc_sdk.XRV_SYNC_COULD_NOT_START:
                print("   不可恢复，退出。")
                return
            # 之前可能已在 sync，先停一次再重试
            manager.stopSync()
            if not manager.startSync(root_addr):
                print(f"   重试 startSync 仍失败: {manager.lastResultText()}，退出。")
                return
        print("   ✅ 硬件同步完成")

        # 5. 采集
        print("\n[5/5] 准备采集。倒计时 5 秒...")
        for i in range(5, 0, -1):
            print(f"⏰ {i}", end="\r", flush=True)
            try: winsound.Beep(600, 200)
            except: pass
            time.sleep(0.8)
        print(f"🚀 GO! 记录 {COLLECTION_TIME_SEC} 秒")
        try: winsound.Beep(1000, 600)
        except: pass

        start_ts = datetime.now()

        # 启动测量。Root 最后启动（官方示例约定）
        non_root = [d for d in connected_devices if d.bluetoothAddress() != root_addr]
        ordered = non_root + [d for d in connected_devices if d.bluetoothAddress() == root_addr]
        for dev in ordered:
            mac = dev.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            if not dev.startMeasurement(PAYLOAD_MODE):
                print(f"  [{role}] ❌ startMeasurement 失败: {dev.lastResultText()}")
            else:
                print(f"  [{role}] 测量已启动")

        # 采集主循环（驱动 SDK，packets 通过回调累积）
        loop_start = time.time()
        last_report = loop_start
        while time.time() - loop_start < COLLECTION_TIME_SEC:
            time.sleep(0.05)
            if time.time() - last_report >= 1.0:
                last_report = time.time()
                remaining = COLLECTION_TIME_SEC - int(time.time() - loop_start)
                with cb._lock:
                    counts = {SENSOR_MAP.get(m, m): len(p) for m, p in cb.packets.items()}
                print(f"  剩余 {remaining:2d}s | 累计 {counts}", end="\r")
        print("\n时间到，停止测量...")

        for dev in connected_devices:
            if not dev.stopMeasurement():
                print(f"  ⚠️ stopMeasurement 失败 ({dev.bluetoothAddress()}): {dev.lastResultText()}")

        print("停止 Sync...")
        if not manager.stopSync():
            print(f"  ⚠️ stopSync 失败: {manager.lastResultText()}")

        # 6. 保存 CSV
        print("\n[保存] 写入 CSV...")
        timestamp_str = start_ts.strftime("%Y%m%d_%H%M%S")

        # 全局 t0：取所有传感器中最早的 sampleTimeFine
        global_t0_us = None
        with cb._lock:
            for mac, pkts in cb.packets.items():
                if pkts:
                    t = pkts[0].sampleTimeFine()
                    global_t0_us = t if global_t0_us is None else min(global_t0_us, t)
        if global_t0_us is None:
            print("❌ 没收到任何数据。")
            return

        def _vec3(v):
            """兼容多种 XsVector 接口"""
            if v is None:
                return None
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
            if q is None:
                return None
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

        with cb._lock:
            # 诊断：打印第一个 packet 的字段情况
            for mac, pkts in cb.packets.items():
                if not pkts:
                    continue
                p0 = pkts[0]
                role = SENSOR_MAP.get(mac, mac)
                checks = [
                    "containsOrientation", "containsCalibratedData",
                    "containsCalibratedAcceleration", "containsCalibratedGyroscopeData",
                    "containsFreeAcceleration", "containsSdiData",
                    "containsSampleTimeFine",
                ]
                info = {}
                for name in checks:
                    fn = getattr(p0, name, None)
                    if callable(fn):
                        try:
                            info[name] = bool(fn())
                        except Exception as e:
                            info[name] = f"err:{e}"
                print(f"  [diag {role}] {info}")
                break  # 只打一次

            for mac, pkts in cb.packets.items():
                role = SENSOR_MAP.get(mac, mac.replace(":", "-"))
                filename = os.path.join(save_dir, f"{role}_{timestamp_str}.csv")
                if not pkts:
                    print(f"  ❌ {role} 无数据")
                    continue

                with open(filename, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "Time(s)",
                        "Acc_X(g)", "Acc_Y(g)", "Acc_Z(g)",
                        "Gyr_X(rad/s)", "Gyr_Y(rad/s)", "Gyr_Z(rad/s)",
                        "Roll(rad)", "Pitch(rad)", "Yaw(rad)",
                        "Quat_W", "Quat_X", "Quat_Y", "Quat_Z",
                    ])

                    n_written = 0
                    for pkt in pkts:
                        try:
                            t_us = pkt.sampleTimeFine()
                        except Exception:
                            continue
                        t_rel = (t_us - global_t0_us) / 1e6

                        # 各字段独立尝试，缺失则填 0/NaN，不再 continue 整行
                        q = None
                        try:
                            q = _quat(pkt.orientationQuaternion())
                        except Exception:
                            q = None

                        acc = None
                        for getter_name in ("calibratedAcceleration", "freeAcceleration"):
                            getter = getattr(pkt, getter_name, None)
                            if callable(getter):
                                try:
                                    acc = _vec3(getter())
                                    if acc is not None:
                                        break
                                except Exception:
                                    pass

                        gyr = None
                        getter = getattr(pkt, "calibratedGyroscopeData", None)
                        if callable(getter):
                            try:
                                gyr = _vec3(getter())
                            except Exception:
                                gyr = None

                        if q is None and acc is None and gyr is None:
                            continue  # 完全空包才跳过

                        qw, qx, qy, qz = q if q else (1.0, 0.0, 0.0, 0.0)
                        ax, ay, az = acc if acc else (0.0, 0.0, 0.0)
                        gx, gy, gz = gyr if gyr else (0.0, 0.0, 0.0)

                        ax_g, ay_g, az_g = ax / G_CONST, ay / G_CONST, az / G_CONST
                        gx_r, gy_r, gz_r = gx * DEG_TO_RAD, gy * DEG_TO_RAD, gz * DEG_TO_RAD
                        r, p, y = quaternion_to_euler_rad((qw, qx, qy, qz))

                        writer.writerow([
                            f"{t_rel:.6f}",
                            f"{ax_g:.6f}", f"{ay_g:.6f}", f"{az_g:.6f}",
                            f"{gx_r:.6f}", f"{gy_r:.6f}", f"{gz_r:.6f}",
                            f"{r:.6f}", f"{p:.6f}", f"{y:.6f}",
                            f"{qw:.6f}", f"{qx:.6f}", f"{qy:.6f}", f"{qz:.6f}",
                        ])
                        n_written += 1

                rate = n_written / COLLECTION_TIME_SEC if COLLECTION_TIME_SEC else 0
                print(f"  ✅ {role}: {n_written} 行  ({rate:.1f} Hz)  -> {os.path.basename(filename)}")

    finally:
        print("\n[清理] 关闭连接...")
        try:
            manager.close()
        except Exception as e:
            print(f"  关闭异常: {e}")
        print("完成。")


if __name__ == "__main__":
    main()
