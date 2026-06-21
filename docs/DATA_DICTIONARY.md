# Data Dictionary

Schemas, units and sampling rates for every data file shipped in `data/`.
Column names below are taken directly from the file headers.

## Modalities & nominal sampling rates

| Modality | Device | Rate | Notes |
|---|---|---|---|
| POF (optical fiber) | smartphone camera reading fiber end-face brightness | ~120 fps | offline only; intensity = ROI grey level |
| IMU | Movella DOT (BLE) | 60 Hz | 9-axis; 2 sensors/leg (shank, foot) |
| FSR | GT-FSR-12 serial board | ~63 Hz | 4 channels used as foot-contact switches -> gold-standard labels |

---

## `data/raw/fsr/FSRrec_YYYYMMDD_HHMMSS.csv` — 4-channel foot switches (label source)

| Column | Unit | Meaning |
|---|---|---|
| `timestamp` | s (Unix epoch, float) | acquisition time |
| `L_toe`  | ADC counts | left forefoot FSR |
| `L_heel` | ADC counts | left heel FSR |
| `R_toe`  | ADC counts | right forefoot FSR |
| `R_heel` | ADC counts | right heel FSR |

Phase labels are derived by thresholding each channel to 0/1 and reading the 4-bit pattern
(see the 6-class table in `README.md`).

## `data/raw/fsr/FSR12_YYYYMMDD_HHMMSS.csv` — raw 12-channel board dump

| Column | Unit | Meaning |
|---|---|---|
| `timestamp` | s (Unix epoch, float) | acquisition time |
| `ch1`..`ch12` | ADC counts | all 12 board channels (only 4 are wired to FSRs) |

## `data/raw/fsr/2025-12-*.txt` — early serial text logs

Free-text serial dump: `YYYY-MM-DD HH:MM:SS.mmm  <addr>  <force> N` per line
(original device text is GBK-encoded Chinese). Superseded by the CSV recorders; kept as raw history.

---

## `data/raw/imu/<Side>_<Seg>_..._rec01_*.csv` — processed IMU export

| Column | Unit | Meaning |
|---|---|---|
| `Time(s)` | s | time from recording start |
| `Acc_X/Y/Z(g)` | g | acceleration |
| `Gyr_X/Y/Z(rad/s)` | rad/s | angular rate |
| `Roll/Pitch/Yaw(rad)` | rad | Euler orientation |
| `Quat_W/X/Y/Z` | – | orientation quaternion |

## `data/raw/imu/_raw_<...>.csv` — raw IMU export (pre-processing)

| Column | Unit | Meaning |
|---|---|---|
| `SampleTimeFine` | device ticks | hardware timestamp |
| `Acc_X/Y/Z` | m/s² (raw) | acceleration |
| `Gyr_X/Y/Z` | rad/s (raw) | angular rate |
| `Quat_W/X/Y/Z` | – | orientation quaternion |
| `Status` | – | device status flag |

---

## `data/raw/pof/pof_raw_signals.csv` — POF intensities extracted from video

| Column | Unit | Meaning |
|---|---|---|
| `Frame` | – | video frame index |
| `Time_s` | s | frame time |
| `Heel_Intensity` | grey level (0–255) | POF channel at heel |
| `5th_Meta_Intensity` | grey level | POF channel at 5th metatarsal |
| `Big_Toe_Intensity` | grey level | POF channel at big toe |

---

## `data/processed/aligned_FSRrec_*.csv` — FSR+IMU aligned by cross-correlation

| Column group | Meaning |
|---|---|
| `t` | common time base (s) |
| `L_toe,L_heel,R_toe,R_heel` | FSR channels (counts) |
| `Lshk_Ax..Lshk_Gz` | left-shank IMU acc (g) + gyro (rad/s) |
| `Rshk_Ax..Rshk_Gz` | right-shank IMU acc + gyro |

## `data/processed/aligned_evt_FSRrec_*.csv` — same, aligned by gait events (HS/TO)

Identical columns to `aligned_FSRrec_*`; alignment method differs (event matching vs. xcorr).

---

## `data/calibration/calibration_summary.csv` — POF load calibration

| Column | Unit | Meaning |
|---|---|---|
| `Video_Name` | – | calibration clip (named by applied load, e.g. `test_18kg.mp4`) |
| `Avg_Intensity_pt` | grey level | mean POF intensity over analyzed frames |
| `Std_Dev` | grey level | intensity std |
| `Analyzed_Frames` | count | frames used |

> **KNOWN ISSUE (P0):** the intensity↔load curve is **non-monotonic** (e.g. 0 kg = 148.1,
> 9 kg = 137.0, 18 kg = 101.2, 52 kg = 106.7, 64 kg = 113.6). Reviewers will question whether
> the POF can measure force. Recommend re-running calibration with locked camera
> exposure/focus, a fixed light source, and a drift-stable ROI before relying on absolute force.
