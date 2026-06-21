# Integration Notes — merging cross-LSTM into the POF+IMU project

This project is the **merge** of two source projects, cleaned so that *every
remaining file serves the POF + IMU gait-phase task*.

## What was merged

| Source | What it contributed | Where it lives now |
|--------|--------------------|--------------------|
| `devin_project` (POF + IMU) | the whole acquisition / processing / sync / data / results / paper pipeline | the project root (base) |
| `cross_Lstm` (IMU + sEMG) | **only the algorithm** (cross-attention + LSTM) | `processing/recognition/` (adapted to 6-class classification) + `processing/recognition/reference_cross_lstm/` (original source, reference only) |

The cross-LSTM algorithm was **adapted**, not copied as-is:
- regression → 6-class classification (`CrossEntropyLoss`, 6 logits);
- IMU+sEMG → POF+IMU;
- single-direction attention → optional **symmetric** POF↔IMU cross-attention;
- added LOSO split, class weighting, F1/confusion-matrix evaluation, CPU/GPU support.

## What was removed (did NOT serve POF+IMU)

From `cross_Lstm` (an sEMG joint-moment project — its data is irrelevant here):
- all `.csv` data (`emg*`, `imu*`, `id*`, `selected_data*`, `ce_shi/`);
- all `.mat` data and per-subject folders (`emg_normal/`, `imu_normal/`, `id06…id30/`, …);
- all MATLAB preprocessing scripts (`emg_lv_bo.m`, `*_shu_ju_chu_li.m`, `divisor.m`, `fen_lie.m`).
  > Only the Python algorithm source was kept (in `reference_cross_lstm/`).

From `devin_project` (out-of-scope / redundant):
- `archive/` — DEPRECATED encoder / 3-IMU / ankle-angle / sync-imu-encoder experiments;
- `_original_backup/`, `__pycache__/`, `*.pyc`;
- redundant zips: `data/raw/data.zip`, `results/POF_processed_20sessions.zip`, `results/POF_processing_code.zip`;
- `hardware/datasheets/RoboMaster_DevBoard*.pdf` (per user request).

## What was kept and why it serves POF+IMU

- `acquisition/{pof,fsr,imu,fsr_and_imu}/` — capture the three modalities (POF video, FSR labels, IMU);
- `processing/{pof,imu,fsr,recognition}/` — offline processing + the classifier;
- `sync/` — FSR↔IMU/POF time alignment;
- `data/raw/{pof,imu,fsr,video}`, `data/processed`, `data/calibration` — the real data;
- `results/POF_processed_20sessions/` — 20 aligned + labelled sessions (model input) + QC/HANDOFF;
- `hardware/insole_cad/` (POF insole CAD) + `hardware/vendor_tools/` (FSR board config tool, kept per user);
- `paper/` — drafts / refs / slides (kept per user);
- `config.py`, `requirements.txt`, `docs/`.
