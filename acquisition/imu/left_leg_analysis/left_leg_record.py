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
左腿步态采集 - 阶段 1：板载 (Onboard) 录制
============================================

通过 BLE 给两台 DOT 下达 startTimedRecording 命令，让 DOT 把数据写到自身 flash。
录制完成后 BLE 关闭即可，下一步用 USB 导出 (left_leg_export.py)。

板载录制不依赖蓝牙带宽，理论 0 丢包，时间戳来自 DOT 内部硬件时钟。
"""

import os
import sys
import time
import threading
from datetime import datetime
from collections import defaultdict

import movelladot_pc_sdk
import winsound

# ==========================================
# ⚙️ 配置
# ==========================================
SENSOR_MAP = {
    "D4:22:CD:00:7F:3A": "R_Shank",   # tail :3A = RIGHT leg
    "D4:22:CD:00:7F:30": "L_Shank",   # tail :30 = LEFT leg
}
TARGET_ADDRESSES = set(SENSOR_MAP.keys())

OUTPUT_RATE = 120                 # Hz - 板载录制不丢包；与手机光强 120Hz 1:1 对齐
RECORDING_TIME_SEC = 200

FILTER_PROFILE = "Dynamic"
SCAN_TIMEOUT_SEC = 12


class RecordCallback(movelladot_pc_sdk.XsDotCallback):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.detected_ports = []
        self.recording_stopped = set()  # MAC 集合
        self.error = False

    def onAdvertisementFound(self, port_info):
        mac = port_info.bluetoothAddress().upper()
        if mac in TARGET_ADDRESSES:
            if not any(p.bluetoothAddress().upper() == mac for p in self.detected_ports):
                self.detected_ports.append(port_info)
                print(f"  -> 发现目标设备: {mac} ({SENSOR_MAP.get(mac, '?')})")

    def onRecordingStopped(self, device):
        mac = device.bluetoothAddress().upper()
        with self._lock:
            self.recording_stopped.add(mac)
        print(f"  [{SENSOR_MAP.get(mac, mac)}] 录制完成")

    def onError(self, result, errorString):
        print(f"[SDK ERROR] {movelladot_pc_sdk.XsResultValueToString(result)}: {errorString}")
        self.error = True


def main():
    print("=== 左腿步态采集 - 阶段 1：板载录制 ===")
    v = movelladot_pc_sdk.XsVersion()
    movelladot_pc_sdk.xsdotsdkDllVersion(v)
    print(f"🔧 SDK: {v.toXsString()}")
    print("-" * 56)

    cb = RecordCallback()
    manager = movelladot_pc_sdk.XsDotConnectionManager()
    if manager is None:
        print("❌ 无法创建 XsDotConnectionManager")
        return
    manager.addXsDotCallbackHandler(cb)

    try:
        # 1. 扫描
        print("\n[1/4] 扫描蓝牙广播...")
        manager.enableDeviceDetection()
        t0 = time.time()
        while time.time() - t0 < SCAN_TIMEOUT_SEC:
            time.sleep(0.2)
            if len(cb.detected_ports) >= len(TARGET_ADDRESSES):
                break
        manager.disableDeviceDetection()
        if not cb.detected_ports:
            print("❌ 没扫到目标传感器")
            return
        print(f"  -> 共扫到 {len(cb.detected_ports)} / {len(TARGET_ADDRESSES)} 台")

        # 2. 连接
        print("\n[2/4] 建立连接...")
        connected = []
        for port in cb.detected_ports:
            mac = port.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            print(f"  [{role}] openPort {mac} ...", end=" ", flush=True)
            ok = manager.openPort(port) or manager.openPort(port)
            if not ok:
                print(f"❌ {manager.lastResultText()}")
                continue
            dev = manager.device(port.deviceId())
            if dev is None:
                print("❌ device 句柄为空")
                continue
            connected.append(dev)
            print("✅")

        if not connected:
            print("❌ 没有可用设备，退出")
            return

        # 3. 配置
        print("\n[3/4] 配置传感器...")
        for dev in connected:
            mac = dev.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            ok1 = dev.setOnboardFilterProfile(FILTER_PROFILE)
            ok2 = dev.setOutputRate(OUTPUT_RATE)
            print(f"  [{role}] Filter={FILTER_PROFILE}({'OK' if ok1 else 'FAIL'}), "
                  f"Rate={OUTPUT_RATE}Hz({'OK' if ok2 else 'FAIL'})")

        # 4. 启动板载录制
        print(f"\n[4/4] 启动板载录制 ({RECORDING_TIME_SEC} 秒)")
        print("=" * 56)

        # 倒计时
        for i in range(5, 0, -1):
            print(f"⏰ {i}", end="\r", flush=True)
            try: winsound.Beep(600, 200)
            except: pass
            time.sleep(0.8)
        print(f"🚀 GO! 录制 {RECORDING_TIME_SEC} 秒                ")
        try: winsound.Beep(1000, 600)
        except: pass

        start_dt = datetime.now()

        start_failed = []
        for dev in connected:
            mac = dev.bluetoothAddress().upper()
            role = SENSOR_MAP.get(mac, mac)
            if not dev.startTimedRecording(RECORDING_TIME_SEC):
                err = dev.lastResultText()
                print(f"  [{role}] ❌ startTimedRecording 失败: {err}")
                start_failed.append((role, err))
            else:
                print(f"  [{role}] 录制启动 ✅")

        # 任意一台启动失败都立即中止，避免事后才发现没数据
        if start_failed:
            print()
            print("=" * 56)
            print("🛑 启动失败，本次录制中止。原因清单：")
            for role, err in start_failed:
                print(f"   - [{role}] {err}")
            if any("could not start recording" in e.lower() for _, e in start_failed):
                print()
                print("👉 \"A device could not start recording\" 几乎都是 DOT 板载录制条目过多 / flash 满。")
                print("   解决：把 DOT 放回盒子接 USB 后，跑 `python erase_flash.py` 清空板载录制。")
            try:
                for _ in range(3):
                    winsound.Beep(400, 250); time.sleep(0.1)
            except Exception:
                pass
            return

        # 清空"上一次录制"残留的 onRecordingStopped 事件。
        # 例如上次 Ctrl-C 中断后，DOT 板载继续完成了上一段录制，重连时
        # SDK 会补送 recording_stopped 事件，会让本次等待循环立即退出。
        time.sleep(0.5)  # 让残留回调先到
        with cb._lock:
            cb.recording_stopped.clear()

        # 等录制结束（onRecordingStopped 回调）
        # 注：DOT 的 getRecordingTime() 在 BLE 模式下返回的是"上一段录制"的信息，
        # 不是当前活跃录制的剩余时间，所以这里用本地时钟计时。
        record_start = time.time()
        deadline = record_start + RECORDING_TIME_SEC + 30  # 多给 30s 余量
        last_report = 0
        while time.time() < deadline:
            time.sleep(0.2)
            with cb._lock:
                done_count = len(cb.recording_stopped)
            if done_count >= len(connected):
                break
            if time.time() - last_report >= 1.0:
                last_report = time.time()
                elapsed = time.time() - record_start
                remain = max(0, RECORDING_TIME_SEC - elapsed)
                print(f"  剩余 {remain:5.1f}s  "
                      f"(已完成 {done_count}/{len(connected)})", end="\r", flush=True)
        print()

        with cb._lock:
            done = len(cb.recording_stopped)
        print(f"\n录制结束：{done}/{len(connected)} 台完成")

        # 写一个会话信息文件，便于阶段 2 关联
        save_dir = pof_config.IMU_RAW
        os.makedirs(save_dir, exist_ok=True)
        info_path = os.path.join(save_dir, "_last_recording.txt")
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(f"timestamp={start_dt.strftime('%Y%m%d_%H%M%S')}\n")
            f.write(f"duration_sec={RECORDING_TIME_SEC}\n")
            f.write(f"output_rate={OUTPUT_RATE}\n")
            for mac, role in SENSOR_MAP.items():
                f.write(f"{role}={mac}\n")
        print(f"📝 会话信息已写入: {info_path}")

        print("\n下一步：")
        print("  1) 用 USB 数据线把每台 DOT 接到电脑（DOT 长按按钮进入 USB 模式）")
        print("  2) 运行: python left_leg_export.py")

    finally:
        print("\n[清理] 关闭连接...")
        try:
            manager.close()
        except Exception as e:
            print(f"  关闭异常: {e}")
        print("完成。")


if __name__ == "__main__":
    main()
