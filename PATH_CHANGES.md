# PATH_CHANGES.md - full change log of the directory reorg

This file records **every** change made during the reorganization so you can audit them one by one.
The untouched original project is preserved at `_original_backup/devin_project.zip` - if anything is wrong you can always roll back.

## 0. How paths work now (important)
- A new `config.py` at the project root centralizes all data/result paths; every path is resolved relative to the project root automatically.
- Every script that uses a data path got an 8-line header (pure ASCII, does not touch Chinese comments) that walks up the folders to find `config.py`. So the project works **on any computer / any drive letter** and no longer depends on `D:\Desktop\POF`.
- You can drop the whole `devin_project` into `D:\Desktop\POF\devin_project` and run it directly; moving it elsewhere also works.
- The header imports the path module as `import config as pof_config` and references e.g. `pof_config.IMU_RAW`. The alias avoids clashing with SDK code that uses a local variable named `config` (e.g. Movella `config = SensorConfiguration(...)`).
- **No algorithm/logic was changed** - only path strings/constants were edited. Each edit asserted it matched exactly once before replacing.

## 1. In-code path edits (line by line)

### `acquisition/fsr/foot_switch_realtime.py`
- `"--csv-dir", default="FSR_Data"`  ->  `"--csv-dir", default=pof_config.FSR_RAW`

### `acquisition/fsr/fsr12_serial.py`
- `"--csv-dir", default="FSR_Data"`  ->  `"--csv-dir", default=pof_config.FSR_RAW`

### `acquisition/fsr/fsr_recorder.py`
- `CSV_DIR   = "FSR_Data"`  ->  `CSV_DIR   = pof_config.FSR_RAW`

### `acquisition/fsr/gait_phase_realtime.py`
- `"--csv-dir", default="FSR_Data"`  ->  `"--csv-dir", default=pof_config.FSR_RAW`

### `acquisition/fsr/gait_phase_right.py`
- `"--csv-dir", default="FSR_Data"`  ->  `"--csv-dir", default=pof_config.FSR_RAW`

### `acquisition/imu/left_leg_analysis/left_leg_collection.py`
- `save_dir = os.path.join(current_dir, "data_log")`  ->  `save_dir = pof_config.IMU_RAW`

### `acquisition/imu/left_leg_analysis/left_leg_collection_official.py`
- `save_dir = os.path.join(current_dir, "data_log")`  ->  `save_dir = pof_config.IMU_RAW`

### `acquisition/imu/left_leg_analysis/left_leg_export.py`
- `save_dir = os.path.join(current_dir, "data_log")`  ->  `save_dir = pof_config.IMU_RAW`

### `acquisition/imu/left_leg_analysis/left_leg_record.py`
- `save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_log")`  ->  `save_dir = pof_config.IMU_RAW`

### `acquisition/imu/sensor_validation_fusion.py`
- `save_dir = os.path.join(current_dir, "data_log")`  ->  `save_dir = pof_config.IMU_RAW`

### `acquisition/pof/Calibration_Videos.py`
- `INPUT_DIR = 'Calibration_Videos'`  ->  `INPUT_DIR = os.path.join(pof_config.CALIB_DIR, 'videos')`
- `OUTPUT_CSV = 'calibration_summary.csv'`  ->  `OUTPUT_CSV = os.path.join(pof_config.CALIB_DIR, 'calibration_summary.csv')`

### `acquisition/pof/light_to_csv.py`
- `INPUT_PATH = 'Video_Data/VID_20260426_195101.mp4'`  ->  `INPUT_PATH = os.path.join(pof_config.VIDEO_RAW, 'VID_20260426_195101.mp4')`
- `OUTPUT_DIR = 'Video_CSV_Data'`  ->  `OUTPUT_DIR = pof_config.POF_RAW`

### `acquisition/pof/plot_video_30s.py`
- `VIDEO_DIR = os.path.join(HERE, "Video_Data")`  ->  `VIDEO_DIR = pof_config.VIDEO_RAW`
- `CSV_DIR   = os.path.join(HERE, "Video_CSV_Data")`  ->  `CSV_DIR   = pof_config.POF_RAW`

### `processing/fsr/Dual_Channel_Plot.py`
- `data_folder = 'Data'`  ->  `data_folder = pof_config.FSR_RAW`

### `processing/fsr/FSR_Plot.py`
- `data_folder = 'Data'`  ->  `data_folder = pof_config.FSR_RAW`

### `processing/fsr/extract_FSR.py`
- `file_path = 'FSR_Data/2026-1-20.csv'`  ->  `file_path = os.path.join(pof_config.FSR_RAW, '2026-1-20.csv')`

### `processing/fsr/fsr_offline_analyze.py`
- `CSV_DIR   = "FSR_Data"`  ->  `CSV_DIR   = pof_config.FSR_RAW`

### `processing/imu/check_video_fps.py`
- `PTS_CSV = r"d:\Desktop\POF\IMU\left_leg_analysis\data_log\test_frame_pts.csv"`  ->  `PTS_CSV = os.path.join(pof_config.IMU_RAW, "test_frame_pts.csv")`

### `processing/imu/gait_phase_analysis.py`
- `DATA_DIR = os.path.join(CURRENT_SCRIPT_DIR, "data_log")`  ->  `DATA_DIR = pof_config.IMU_RAW`

### `processing/imu/plot_gyr_30s.py`
- `DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_log")`  ->  `DATA_DIR  = pof_config.IMU_RAW`
- `out_png = os.path.join(DATA_DIR, "gyr_xyz_first30s.png")`  ->  `out_png = os.path.join(pof_config.FIGURES_DIR, "gyr_xyz_first30s.png")`

### `processing/pof/extract_gait.py`
- `VIDEO_PATH = 'Video_Data/30s_test_fast.mp4'`  ->  `VIDEO_PATH = os.path.join(pof_config.VIDEO_RAW, '30s_test_fast.mp4')`

### `processing/pof/extract_gait1.py`
- `VIDEO_PATH = 'Video_Data/test_video_5.mp4'`  ->  `VIDEO_PATH = os.path.join(pof_config.VIDEO_RAW, 'test_video_5.mp4')`
- `FSR_CSV_PATH = 'FSR_Data/2026-1-21.csv'`  ->  `FSR_CSV_PATH = os.path.join(pof_config.FSR_RAW, '2026-1-21.csv')`

### `sync/align_by_events.py`
- `r"d:\Desktop\POF\FSR\FSR_Data"`  ->  `pof_config.FSR_RAW`
- `r"d:\Desktop\POF\IMU\left_leg_analysis\data_log"`  ->  `pof_config.IMU_RAW`
- `os.path.dirname(fsr_path), f"aligned_evt_{base}.csv"`  ->  `pof_config.PROCESSED_DIR, f"aligned_evt_{base}.csv"`

### `sync/align_fsr_imu.py`
- `r"d:\Desktop\POF\FSR\FSR_Data"`  ->  `pof_config.FSR_RAW`
- `r"d:\Desktop\POF\IMU\left_leg_analysis\data_log"`  ->  `pof_config.IMU_RAW`
- `os.path.dirname(fsr_path), f"aligned_{base}.csv"`  ->  `pof_config.PROCESSED_DIR, f"aligned_{base}.csv"`

## 2. Chinese / mangled filenames -> English names (please sanity-check the meaning)
These assets originally had Chinese names (which corrupt easily across platforms/uploads - you hit this earlier). I renamed them to English based on their content. If any guess is wrong, just rename per the note.

| New path | Meaning (my best judgement) |
|---|---|
| `hardware/datasheets/RoboMaster_DevBoardC_manual.pdf` | RoboMaster Dev Board C manual |
| `hardware/datasheets/RoboMaster_DevBoard_usage_manual.pdf` | RoboMaster Dev Board usage manual |
| `hardware/insole_cad/insole.3MF` | insole mesh (3-FSR) |
| `hardware/insole_cad/insole.SLDPRT` | insole CAD (3-FSR) |
| `hardware/insole_cad/insole_4ch.3MF` | insole mesh (4-FSR) |
| `hardware/insole_cad/insole_4ch.SLDPRT` | insole CAD (4-FSR) |
| `hardware/vendor_tools/CMCU-05_config_tool_20251223.exe` | FSR board vendor config tool |
| `paper/draft/LiuLong_version.docx` | draft: named version |
| `paper/draft/contributions_and_novelty.docx` | draft: contributions & novelty |
| `paper/draft/materials_and_methods.docx` | draft: materials & methods |
| `paper/draft/outline_ideas.docx` | draft: outline/ideas |
| `paper/draft/proposal_scheme.docx` | draft: proposal/scheme |
| `paper/figures/cycle_after.png` | figure: cycle (after) |
| `paper/figures/cycle_before.png` | figure: cycle (before) |
| `paper/refs/Niu_2025_Cross_LSTM.pdf` | ref: Niu 2025 Cross-LSTM joint torque |
| `paper/refs/POF_sensor_design_validation.pdf` | ref: POF sensor design & validation |
| `paper/refs/ankle_imu_S0010482524001008.pdf` | ref: ankle-IMU (Comput Biol Med) |
| `paper/refs/ankle_imu_applsci-14-01964.pdf` | ref: ankle-IMU (Appl Sci) |
| `paper/refs/ankle_imu_sensors-18-00719.pdf` | ref: ankle-IMU (Sensors 18) |
| `paper/refs/ankle_imu_sensors-21-04240.pdf` | ref: ankle-IMU (Sensors 21) |
| `paper/refs/ankle_imu_sensors-24-00686.pdf` | ref: ankle-IMU (Sensors 24) |
| `paper/slides/first_illustration.pptx` | slides: first illustration |
| `paper/slides/gait_cycle.pptx` | slides: gait cycle |
| `paper/slides/hardware_framework.pptx` | slides: hardware framework |

## 3. Full move table (original -> new)

| Original path | New path |
|---|---|
| `FSR/foot_switch_realtime.py` | `acquisition/fsr/foot_switch_realtime.py` |
| `FSR/fsr12_serial.py` | `acquisition/fsr/fsr12_serial.py` |
| `FSR/fsr_recorder.py` | `acquisition/fsr/fsr_recorder.py` |
| `FSR/gait_phase_realtime.py` | `acquisition/fsr/gait_phase_realtime.py` |
| `FSR/gait_phase_right.py` | `acquisition/fsr/gait_phase_right.py` |
| `IMU/blind_connect.py` | `acquisition/imu/blind_connect.py` |
| `IMU/left_leg_analysis/erase_flash.py` | `acquisition/imu/left_leg_analysis/erase_flash.py` |
| `IMU/left_leg_analysis/left_leg_collection.py` | `acquisition/imu/left_leg_analysis/left_leg_collection.py` |
| `IMU/left_leg_analysis/left_leg_collection_official.py` | `acquisition/imu/left_leg_analysis/left_leg_collection_official.py` |
| `IMU/left_leg_analysis/left_leg_export.py` | `acquisition/imu/left_leg_analysis/left_leg_export.py` |
| `IMU/left_leg_analysis/left_leg_record.py` | `acquisition/imu/left_leg_analysis/left_leg_record.py` |
| `IMU/movella_dot_py/__init__.py` | `acquisition/imu/movella_dot_py/__init__.py` |
| `IMU/movella_dot_py/core/__init__.py` | `acquisition/imu/movella_dot_py/core/__init__.py` |
| `IMU/movella_dot_py/core/collector.py` | `acquisition/imu/movella_dot_py/core/collector.py` |
| `IMU/movella_dot_py/core/parser.py` | `acquisition/imu/movella_dot_py/core/parser.py` |
| `IMU/movella_dot_py/core/sensor.py` | `acquisition/imu/movella_dot_py/core/sensor.py` |
| `IMU/movella_dot_py/examples/IMU_data_collection.py` | `acquisition/imu/movella_dot_py/examples/IMU_data_collection.py` |
| `IMU/movella_dot_py/models/__init__.py` | `acquisition/imu/movella_dot_py/models/__init__.py` |
| `IMU/movella_dot_py/models/characteristics.py` | `acquisition/imu/movella_dot_py/models/characteristics.py` |
| `IMU/movella_dot_py/models/data_structures.py` | `acquisition/imu/movella_dot_py/models/data_structures.py` |
| `IMU/movella_dot_py/models/enums.py` | `acquisition/imu/movella_dot_py/models/enums.py` |
| `IMU/requirements.txt` | `acquisition/imu/requirements.txt` |
| `IMU/scan_devices.py` | `acquisition/imu/scan_devices.py` |
| `sensor_validation_fusion.py` | `acquisition/imu/sensor_validation_fusion.py` |
| `IMU/setup.py` | `acquisition/imu/setup.py` |
| `IMU/test_blue_scan.py` | `acquisition/imu/test_blue_scan.py` |
| `Calibration_Videos.py` | `acquisition/pof/Calibration_Videos.py` |
| `light_to_csv.py` | `acquisition/pof/light_to_csv.py` |
| `plot_video_30s.py` | `acquisition/pof/plot_video_30s.py` |
| `Final_Ankle_Angles.csv` | `archive/ankle_angle/Final_Ankle_Angles.csv` |
| `IMU/ankle_angle_get.py` | `archive/ankle_angle/ankle_angle_get.py` |
| `realtime_plot_1angle_Gry.py` | `archive/ankle_angle/realtime_plot_1angle_Gry.py` |
| `realtime_plot_1angle_quats.py` | `archive/ankle_angle/realtime_plot_1angle_quats.py` |
| `realtime_plot_3angle.py` | `archive/ankle_angle/realtime_plot_3angle.py` |
| `exo_encoder_record.py` | `archive/encoder/exo_encoder_record.py` |
| `IMU/movella_dot_py/examples/calibration_params_left_hip.npz` | `archive/imu_3imu/calibration_params_left_hip.npz` |
| `IMU/movella_dot_py/examples/calibration_params_right_hip.npz` | `archive/imu_3imu/calibration_params_right_hip.npz` |
| `IMU/movella_dot_py/examples/offline_analysis_3imu.py` | `archive/imu_3imu/offline_analysis_3imu.py` |
| `IMU/movella_dot_py/examples/offline_calibration_3imu.py` | `archive/imu_3imu/offline_calibration_3imu.py` |
| `IMU/movella_dot_py/examples/rc3508_3imu.py` | `archive/imu_3imu/rc3508_3imu.py` |
| `IMU/movella_dot_py/examples/rc3508_3imu_static.py` | `archive/imu_3imu/rc3508_3imu_static.py` |
| `IMU/movella_dot_py/examples/realtime_plot_3imu.py` | `archive/imu_3imu/realtime_plot_3imu.py` |
| `IMU/movella_dot_py/examples/verify_calibration_3imu.py` | `archive/imu_3imu/verify_calibration_3imu.py` |
| `realtime_sync_collection.py` | `archive/sync_imu_encoder/realtime_sync_collection.py` |
| `calibration_summary.csv` | `data/calibration/calibration_summary.csv` |
| `FSR/FSR_Data/aligned_FSRrec_20260511_183041.csv` | `data/processed/aligned_FSRrec_20260511_183041.csv` |
| `FSR/FSR_Data/aligned_evt_FSRrec_20260511_183041.csv` | `data/processed/aligned_evt_FSRrec_20260511_183041.csv` |
| `FSR/Data/2025-12-28.txt` | `data/raw/fsr/2025-12-28.txt` |
| `FSR/Data/2025-12-29.txt` | `data/raw/fsr/2025-12-29.txt` |
| `IMU/left_leg_analysis/FSR_Data/FSR12_20260508_164949.csv` | `data/raw/fsr/FSR12_20260508_164949.csv` |
| `IMU/left_leg_analysis/FSR_Data/FSR12_20260508_170803.csv` | `data/raw/fsr/FSR12_20260508_170803.csv` |
| `IMU/left_leg_analysis/FSR_Data/FSR12_20260508_170836.csv` | `data/raw/fsr/FSR12_20260508_170836.csv` |
| `IMU/left_leg_analysis/FSR_Data/FSR12_20260508_195256.csv` | `data/raw/fsr/FSR12_20260508_195256.csv` |
| `FSR/FSR_Data/FSRrec_20260511_183041.csv` | `data/raw/fsr/FSRrec_20260511_183041.csv` |
| `IMU/left_leg_analysis/data_log/L_Shank_20260511_190157_rec01_65535s.csv` | `data/raw/imu/L_Shank_20260511_190157_rec01_65535s.csv` |
| `IMU/left_leg_analysis/data_log/R_Shank_20260511_190157_rec01_65535s.csv` | `data/raw/imu/R_Shank_20260511_190157_rec01_65535s.csv` |
| `IMU/left_leg_analysis/data_log/_raw_Left_Foot_20260511_190157_rec01_65535s.csv` | `data/raw/imu/_raw_Left_Foot_20260511_190157_rec01_65535s.csv` |
| `IMU/left_leg_analysis/data_log/_raw_Left_Shank_20260511_190157_rec01_65535s.csv` | `data/raw/imu/_raw_Left_Shank_20260511_190157_rec01_65535s.csv` |
| `pof_raw_signals.csv` | `data/raw/pof/pof_raw_signals.csv` |
| `IMU/ENVIRONMENT_SETUP.md` | `docs/IMU_ENVIRONMENT_SETUP.md` |
| `RoboMaster  □□□ C □□□□□.pdf  *(Chinese original name)*` | `hardware/datasheets/RoboMaster_DevBoardC_manual.pdf` |
| `RoboMaster □□□A□□□□□.pdf  *(Chinese original name)*` | `hardware/datasheets/RoboMaster_DevBoard_usage_manual.pdf` |
| `FSR/□□.3MF  *(Chinese original name)*` | `hardware/insole_cad/insole.3MF` |
| `FSR/□□.SLDPRT  *(Chinese original name)*` | `hardware/insole_cad/insole.SLDPRT` |
| `FSR/4□□.3MF  *(Chinese original name)*` | `hardware/insole_cad/insole_4ch.3MF` |
| `FSR/4□□.SLDPRT  *(Chinese original name)*` | `hardware/insole_cad/insole_4ch.SLDPRT` |
| `FSR/CMCU-05 □□□□  (20251223).exe  *(Chinese original name)*` | `hardware/vendor_tools/CMCU-05_config_tool_20251223.exe` |
| `□□/□□□□□□□.docx  *(Chinese original name)*` | `paper/draft/LiuLong_version.docx` |
| `□□/□□□□□□.docx  *(Chinese original name)*` | `paper/draft/contributions_and_novelty.docx` |
| `□□/□□□□□.docx  *(Chinese original name)*` | `paper/draft/materials_and_methods.docx` |
| `□□/□□□□.docx  *(Chinese original name)*` | `paper/draft/outline_ideas.docx` |
| `□□/□□.docx  *(Chinese original name)*` | `paper/draft/proposal_scheme.docx` |
| `□□/□□□□□.png  *(Chinese original name)*` | `paper/figures/cycle_after.png` |
| `□□/□□□□□.png  *(Chinese original name)*` | `paper/figures/cycle_before.png` |
| `□□/□□/Niu □ - 2025 - Cross-LSTM Integrating Cross Attention With Long Short-Term Memory Neural Networks in Estimating Jo.pdf  *(Chinese original name)*` | `paper/refs/Niu_2025_Cross_LSTM.pdf` |
| `□□/POF □□□□□□□□□ - Google □□.pdf  *(Chinese original name)*` | `paper/refs/POF_sensor_design_validation.pdf` |
| `□□/IMU□□□□□□□□□/1-s2.0-S0010482524001008-main.pdf  *(Chinese original name)*` | `paper/refs/ankle_imu_S0010482524001008.pdf` |
| `□□/IMU□□□□□□□□□/applsci-14-01964-v2.pdf  *(Chinese original name)*` | `paper/refs/ankle_imu_applsci-14-01964.pdf` |
| `□□/IMU□□□□□□□□□/sensors-18-00719-v2.pdf  *(Chinese original name)*` | `paper/refs/ankle_imu_sensors-18-00719.pdf` |
| `□□/IMU□□□□□□□□□/sensors-21-04240-v2.pdf  *(Chinese original name)*` | `paper/refs/ankle_imu_sensors-21-04240.pdf` |
| `□□/IMU□□□□□□□□□/sensors-24-00686-v2.pdf  *(Chinese original name)*` | `paper/refs/ankle_imu_sensors-24-00686.pdf` |
| `□□/1's First Illustration (3).pptx  *(Chinese original name)*` | `paper/slides/first_illustration.pptx` |
| `□□/□□□□.pptx  *(Chinese original name)*` | `paper/slides/gait_cycle.pptx` |
| `□□/□□□□.pptx  *(Chinese original name)*` | `paper/slides/hardware_framework.pptx` |
| `FSR/Dual_Channel_Plot.py` | `processing/fsr/Dual_Channel_Plot.py` |
| `FSR/FSR_Plot.py` | `processing/fsr/FSR_Plot.py` |
| `FSR/extract_FSR.py` | `processing/fsr/extract_FSR.py` |
| `FSR/fsr_offline_analyze.py` | `processing/fsr/fsr_offline_analyze.py` |
| `IMU/left_leg_analysis/check_video_fps.py` | `processing/imu/check_video_fps.py` |
| `IMU/left_leg_analysis/gait_phase_analysis.py` | `processing/imu/gait_phase_analysis.py` |
| `IMU/left_leg_analysis/plot_gyr_30s.py` | `processing/imu/plot_gyr_30s.py` |
| `extract_gait.py` | `processing/pof/extract_gait.py` |
| `extract_gait1.py` | `processing/pof/extract_gait1.py` |
| `light_force_plot.py` | `processing/pof/light_force_plot.py` |
| `Figure_1.png` | `results/figures/Figure_1.png` |
| `Figure_2.png` | `results/figures/Figure_2.png` |
| `POF_Result_With_Peaks.png` | `results/figures/POF_Result_With_Peaks.png` |
| `sync/_paper.txt` | `sync/_paper.txt` |
| `sync/align_by_events.py` | `sync/align_by_events.py` |
| `sync/align_fsr_imu.py` | `sync/align_fsr_imu.py` |
| `sync/imu_gait_events.py` | `sync/imu_gait_events.py` |

## 4. Files intentionally dropped
- One Word temp lock file in the paper folder (filename starts with `~$`), no content - dropped.
- `IMU/.gitignore`, `IMU/.git/`, all `__pycache__/`, `.idea/`, `*.egg-info/`: dev cache / IDE / nested-repo metadata - dropped (still present in the original backup).
