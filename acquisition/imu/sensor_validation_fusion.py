# --- POF project: portable path resolution (auto-added) ---
import os, sys
_pof_root = os.path.dirname(os.path.abspath(__file__))
while _pof_root != os.path.dirname(_pof_root) and not os.path.isfile(os.path.join(_pof_root, 'config.py')):
    _pof_root = os.path.dirname(_pof_root)
if _pof_root not in sys.path:
    sys.path.insert(0, _pof_root)
import config as pof_config
# --- end auto-added header ---
import asyncio
import sys
import os
import csv
import time
from datetime import datetime
import numpy as np
from bleak import BleakScanner, BleakClient
import winsound

# ==========================================
# 🔧 智能路径配置 (自动寻找 SDK)
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.dirname(current_dir)) 
sys.path.append(os.path.dirname(os.path.dirname(current_dir))) 

try:
    from movella_dot_py.core.sensor import MovellaDOTSensor
    from movella_dot_py.models.data_structures import SensorConfiguration
    from movella_dot_py.models.enums import OutputRate, FilterProfile, PayloadMode
except ImportError:
    print("❌ 严重错误: 无法找到 'movella_dot_py' SDK。")
    print(f"请确认 'movella_dot_py' 文件夹位于 {os.path.dirname(current_dir)} 或其附近。")
    sys.exit(1)

# ==========================================
# ⚙️ [配置区域] MAC 地址设置
# ==========================================
SENSOR_MAP = {
    # 格式: "MAC地址": "部位名称"
    "D4:22:CD:00:7F:3A": "Left_Shank",
    "D4:22:CD:00:7F:30": "Left_Foot"
}

TARGET_ADDRESSES = set(SENSOR_MAP.keys())
COLLECTION_TIME_SEC = 10  # 采集时长 (秒)
OUTPUT_RATE = OutputRate.RATE_60  # 采样率 60Hz

# ==========================================
# 物理常量与计算函数
# ==========================================
G_CONST = 9.7949
DEG_TO_RAD = np.pi / 180.0

def quaternion_to_euler_rad(q):
    """四元数 (w, x, y, z) 转欧拉角 (Roll, Pitch, Yaw)"""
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

async def connect_sensor_with_retry(address, role, config):
    """单独封装的连接函数，带有深度重试机制"""
    sensor = MovellaDOTSensor(config)
    sensor.custom_role = role
    sensor.custom_mac = address
    
    max_retries = 5
    
    for attempt in range(max_retries):
        try:
            print(f"  [{role}] 正在尝试连接 (第 {attempt+1}/{max_retries} 次)...", end=" ", flush=True)
            
            device = await BleakScanner.find_device_by_address(address, timeout=10.0)
            
            if not device:
                print("❌ 扫描未找到，稍后重试...")
                await asyncio.sleep(2.0)
                continue
                
            sensor.client = BleakClient(device)
            await sensor.client.connect(timeout=25.0)
            
            if sensor.client.is_connected:
                print("✅ 成功!")
                print(f"    -> 配置 {role}...", end=" ")
                await sensor.identify_sensor()
                await sensor.configure_sensor()
                print("完成。")
                return sensor
            else:
                print("⚠️ 连接状态未知。")
                
        except Exception as e:
            print(f"\n    ⚠️ 失败: {e}")
            try:
                if sensor.client: await sensor.client.disconnect()
            except: pass
            
            if attempt < max_retries - 1:
                wait_time = 4.0 + attempt
                print(f"    ⏳ 等待 {wait_time:.1f} 秒...")
                await asyncio.sleep(wait_time)
            else:
                print(f"    ❌ 连接 {role} 失败。")
                
    return None

async def main():
    print("=== 左小腿步态数据采集 (轻量化+对齐修复版) ===")
    
    save_dir = pof_config.IMU_RAW
    os.makedirs(save_dir, exist_ok=True)
    print(f"📂 数据存储路径: {save_dir}")
    print("-" * 50)

    # 1. 预扫描
    print("\n[1/5] 预扫描环境...")
    devices = await BleakScanner.discover(timeout=5.0)
    found = [d for d in devices if d.address in TARGET_ADDRESSES]
    print(f"  -> 发现 {len(found)} 个目标设备")

    if not found:
        print("❌ 未发现目标传感器，请检查开机。")
        return

    # 2. 配置: 采用 CUSTOM_MODE_3 减负带宽
    config = SensorConfiguration(
        output_rate=OUTPUT_RATE,
        filter_profile=FilterProfile.DYNAMIC,
        payload_mode=PayloadMode.CUSTOM_MODE_3  # 使用精简载荷
    )

    sensors = []

    # 3. 连接
    print("\n[2/5] 建立连接...")
    for address, role in SENSOR_MAP.items():
        sensor = await connect_sensor_with_retry(address, role, config)
        if sensor:
            sensors.append(sensor)
            if len(sensors) < len(SENSOR_MAP):
                print("  (蓝牙冷却 3s...)")
                await asyncio.sleep(3.0)

    if not sensors:
        return

    # 4. 采集 (带声音倒计时)
    try:
        print(f"\n[3/5] 准备就绪。")
        print("=" * 40)
        
        PRE_START_COUNTDOWN = 5
        print(f"🔊 听觉指令模式：将在 {PRE_START_COUNTDOWN} 秒后发出开始信号...")
        print("   (听到长音 '哔——' 请立即砸地并行走)")

        for i in range(PRE_START_COUNTDOWN, 0, -1):
            print(f"⏰ 倒计时: {i} ... ", end='\r', flush=True)
            winsound.Beep(600, 200)
            await asyncio.sleep(0.8)
            
        print(f"🚀 GO! 开始行走! (记录 {COLLECTION_TIME_SEC} 秒)        ")
        print("=" * 40)
        
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, winsound.Beep, 1000, 800)
        start_ts = datetime.now()

        # ==============================================================
        # 💡 【战术核心 1】：快照截断点
        # 记录发出 "GO" 声音这一瞬间，各传感器已经偷偷存了多少条垃圾数据
        # ==============================================================
        start_indices = {}
        for sensor in sensors:
            tmp_data = sensor.get_collected_data()
            start_indices[sensor.custom_mac] = len(tmp_data.get('timestamps', [])) if tmp_data else 0

        # 发送开始采集指令
        await asyncio.gather(*(sensor.start_measurement() for sensor in sensors), return_exceptions=True)

        # 采集循环
        for i in range(COLLECTION_TIME_SEC, 0, -1):
            print(f"正在采集: 剩余 {i} 秒...", end='\r')
            await asyncio.sleep(1)
        print("\n时间到! 正在停止...")

        await asyncio.gather(*(sensor.stop_measurement() for sensor in sensors), return_exceptions=True)
        await asyncio.sleep(1.0)

        # 5. 保存
        print("\n[4/5] 保存数据...")
        timestamp_str = start_ts.strftime("%Y%m%d_%H%M%S")

        for sensor in sensors:
            try:
                data = sensor.get_collected_data()
                
                # 读取我们记录的垃圾数据分界线
                start_idx = start_indices.get(sensor.custom_mac, 0)
                timestamps = data.get('timestamps', [])
                
                if not data or len(timestamps) <= start_idx:
                    print(f"  ❌ {sensor.custom_role} 实际有效数据为空")
                    continue

                filename = os.path.join(save_dir, f"{sensor.custom_role}_{timestamp_str}.csv")
                
                # ==============================================================
                # 💡 【战术核心 2】：一刀切掉前奏数据，并防崩溃读取字典
                # ==============================================================
                timestamps = timestamps[start_idx:]
               # 安全提取四元数
                quats = data.get('quaternions')
                quats = quats[start_idx:] if quats is not None and len(quats) > 0 else [[1.0, 0.0, 0.0, 0.0]] * len(timestamps)
                
                # 安全提取角速度
                gyros = data.get('angular_velocities')
                gyros = gyros[start_idx:] if gyros is not None and len(gyros) > 0 else [[0.0, 0.0, 0.0]] * len(timestamps)
                
                # 安全提取加速度
                accs = data.get('accelerations')
                accs = accs[start_idx:] if accs is not None and len(accs) > 0 else [[0.0, 0.0, 0.0]] * len(timestamps)
                
                # 重新计算相对时间 (秒)：强制让“GO”这一步的时间变成完美的 0.000 秒
                timestamps_array = np.array(timestamps)
                timestamps_rel_ms = (timestamps_array - timestamps_array[0]) / 1000.0

                with open(filename, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "Time_s",
                        "Acc_X(g)", "Acc_Y(g)", "Acc_Z(g)",
                        "Gyr_X(rad/s)", "Gyr_Y(rad/s)", "Gyr_Z(rad/s)",
                        "Roll(rad)", "Pitch(rad)", "Yaw(rad)",
                        "Quat_W", "Quat_X", "Quat_Y", "Quat_Z"
                    ])

                    for i in range(len(timestamps)):
                        # 取出数据，做单位转换
                        acc_g = np.array(accs[i]) / G_CONST
                        gyr_rad = np.array(gyros[i]) * DEG_TO_RAD
                        
                        # 无论有没有返回欧拉角，我们都在本地自己算！
                        r, p, y = quaternion_to_euler_rad(quats[i])
                        q = quats[i]

                        writer.writerow([
                            f"{timestamps_rel_ms[i]:.6f}",
                            f"{acc_g[0]:.6f}", f"{acc_g[1]:.6f}", f"{acc_g[2]:.6f}",
                            f"{gyr_rad[0]:.6f}", f"{gyr_rad[1]:.6f}", f"{gyr_rad[2]:.6f}",
                            f"{r:.6f}", f"{p:.6f}", f"{y:.6f}",
                            f"{q[0]:.6f}", f"{q[1]:.6f}", f"{q[2]:.6f}", f"{q[3]:.6f}"
                        ])
                print(f"  ✅ 保存成功: {os.path.basename(filename)}")
            
            except Exception as e:
                print(f"  ❌ 保存出错: {e}")

    finally:
        print("\n[5/5] 断开连接...")
        for s in sensors:
            if s.client: 
                try: await s.client.disconnect()
                except: pass

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())