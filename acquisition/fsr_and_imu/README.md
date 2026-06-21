# acquisition/fsr_and_imu/ — synchronized IMU + FSR capture

`collect_imu_fsr.py` records **two shank IMUs** (Movella DOT, BLE) and the **FSR**
board (serial) in one go, started together, into a single timestamped session folder.

## Quick start (Windows)

```bash
python collect_imu_fsr.py                 # uses the config block defaults
python collect_imu_fsr.py -d 60 --tag walk1
python collect_imu_fsr.py --port COM12    # override serial port
```

## Tunable parameters (top of the file, "USER CONFIG")

| Param | Default | Meaning |
|---|---|---|
| `SENSOR_MAP` | `:30 -> Left_Shank`, `:3A -> Right_Shank` | IMU MAC -> role (both on shanks) |
| `IMU_OUTPUT_RATE` | `OutputRate.RATE_30` | IMU rate (~30 Hz); change suffix to retune |
| `PORT` / `BAUD` | `COM11` / `115200` | FSR serial |
| `RECORD_ALL_FSR` | `False` | False = ch5-ch8 (`L_toe,L_heel,R_toe,R_heel`); True = all 12 |
| `DURATION_SEC` | `30` | capture length |
| `PRE_START_COUNTDOWN` | `5` | beep countdown before GO |
| `TAG` | `""` | filename suffix |

Command-line flags (`--port`, `--baud`, `-d/--duration`, `--tag`, `--all`) override the block.

## Output

```
data/raw/sessions/session_<YYYYMMDD_HHMMSS>[_tag]/
├── Left_Shank_<stamp>.csv     # IMU: Time(s), Acc(g), Gyr(rad/s), Roll/Pitch/Yaw, Quat
├── Right_Shank_<stamp>.csv     # IMU, same columns
├── FSRrec_<stamp>.csv          # FSR: timestamp(epoch s), L_toe, L_heel, R_toe, R_heel
└── session_meta.txt            # go_epoch, imu_global_t0_epoch, fsr_t0_epoch, rates, MAC map
```

## How the two streams line up

- Each stream keeps its **native rate** (IMU ~30 Hz, FSR ~45 Hz) — no resampling at capture.
- FSR rows carry **absolute** `time.time()` epoch seconds. IMU rows carry **relative** `Time(s)`;
  add `imu_global_t0_epoch` (from `session_meta.txt`) to put IMU on the same wall clock.
- BLE and serial cannot be hardware-synced sample-by-sample; the shared GO instant + common PC
  clock is enough for offline alignment. Refine with `sync/align_fsr_imu.py` (cross-correlation).

## Caveats

- Needs the real hardware (two DOT sensors powered + paired, FSR board on the serial port) and the
  `movelladot_pc_sdk` / bundled `movella_dot_py` SDK. Cannot be tested without devices.
- `winsound` beeps are Windows-only; on other OSes the countdown runs silently.
- If a sensor won't connect, double-check its MAC in `SENSOR_MAP` and that it is awake.
