"""
清空 Movella DOT 板载 flash（删除所有录制条目）
================================================
用途：
    Movella DOT 板载 flash 容量有限。录制次数多了之后会出现
    "A device could not start recording"。本脚本一次性清空。

使用：
    1) 把 DOT 全部放回充电盒，盒子接电脑 USB
    2) python erase_flash.py
    3) 默认会清空 MAC_TO_ROLE 里登记的目标 DOT；若要强制清空全部
       插着的 DOT，加 --all
"""
import os
import sys
import time

import movelladot_pc_sdk

try:
    import serial.tools.list_ports as _list_ports
except ImportError:
    print("缺少 pyserial，请先 `pip install pyserial`")
    sys.exit(1)

# 与 left_leg_record.py 保持一致
MAC_TO_ROLE = {
    "D4:22:CD:00:7F:30": "Left_Foot",
    "D4:22:CD:00:7F:3A": "Left_Shank",
}


def main():
    erase_all = "--all" in sys.argv
    print(f"目标: {'全部插着的 DOT' if erase_all else list(MAC_TO_ROLE.values())}")

    # 1. 列出 FTDI 端口
    com_candidates = []
    for p in _list_ports.comports():
        hwid = (p.hwid or "").upper()
        if "VID:PID=0403:6015" in hwid or "VID_0403&PID_6015" in hwid:
            com_candidates.append(p.device)
    if not com_candidates:
        print("❌ 没找到 FTDI USB 端口。请把 DOT 放回盒子接 USB。")
        return
    print(f"找到 {len(com_candidates)} 个候选端口: {', '.join(com_candidates)}")

    manager = movelladot_pc_sdk.XsDotConnectionManager()
    if manager is None:
        print("❌ 无法创建 manager"); return

    BAUDS = (921600, 2000000, 460800, 230400, 115200)
    devices = []  # [(dev, role)]
    try:
        for com in com_candidates:
            opened = False
            for baud in BAUDS:
                pi = movelladot_pc_sdk.XsPortInfo(com, baud)
                if manager.openPort(pi):
                    dev = manager.usbDevice(pi.deviceId())
                    if dev is None:
                        try: manager.closePort(pi)
                        except Exception: pass
                        continue
                    mac = ""
                    try:
                        mac = dev.bluetoothAddress().upper()
                    except Exception:
                        pass
                    role = MAC_TO_ROLE.get(mac, "")
                    if not erase_all and not role:
                        print(f"  {com} [skip] 非目标 DOT (mac={mac})")
                        try: manager.closePort(pi)
                        except Exception: pass
                        opened = True
                        break
                    role = role or f"DOT_{dev.deviceId().toXsString()}"
                    print(f"  {com} ✅ {role} mac={mac}")
                    devices.append((dev, role))
                    opened = True
                    break
            if not opened:
                pass

        if not devices:
            print("❌ 没识别到任何要清空的 DOT")
            return

        print()
        print("即将清空以下 DOT 的板载录制：")
        for dev, role in devices:
            try:
                rec = dev.recordingCount()
            except Exception:
                rec = "?"
            try:
                used = dev.usedFlashSizeTotal()
            except Exception:
                used = "?"
            print(f"  - {role}  录制段数={rec}  已用 flash={used} bytes")
        ans = input("\n确认清空？输入 YES 继续，其他取消： ").strip()
        if ans != "YES":
            print("已取消。")
            return

        for dev, role in devices:
            print(f"\n[{role}] eraseFlash() ...")
            t0 = time.time()
            ok = dev.eraseFlash()
            dt = time.time() - t0
            if ok:
                print(f"  ✅ 完成，用时 {dt:.1f}s")
            else:
                print(f"  ❌ 失败: {dev.lastResultText()}")

        print("\n全部完成。")
    finally:
        try:
            manager.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
