# `processing/pipeline/` — one-click offline gait-phase pipeline

Turn **one raw session** (FSR switch CSV + left/right shank IMU CSVs + POF light
intensity CSV *or* phone video) into **one labelled `merged.csv`** that is a
drop-in for `processing/recognition/dataset.py`. This is the canonical builder
for the per-session files under `results/POF_processed_20sessions/`.

## Quick start

```bash
# one session (POF auto-resolved: intensity CSV if present, else video + ROI)
python processing/pipeline/run_pipeline.py data/raw/sessions/<session_folder>

# a batch, keeping only some by name token
python processing/pipeline/run_pipeline.py data/raw/sessions/* --keep walk2 walk3 walk5

# point at an explicit POF source for a single session
python processing/pipeline/run_pipeline.py data/raw/sessions/walk2 \
    --pof-csv data/raw/pof/VID_20260621_155413.csv
# or:  --video data/raw/sessions/walk2/clip.mp4
```

Output (per session) goes to `config.SESSIONS_DIR/<session_id>/`:
- `merged.csv` — 100 Hz, schema below;
- `timeseries.png` — 5-panel QC (FSR raw + Otsu thr / IMU acc / IMU gyro /
  POF intensity with heel-strike + POF-trough markers / staircase phase).

## What a "session folder" must contain

| file | matched by | required |
|------|------------|:--------:|
| FSR switch CSV | `FSRrec_*.csv` (cols `timestamp,L_toe,L_heel,R_toe,R_heel`) | yes |
| left shank IMU | `L_Shank_*.csv` (Movella DOT export, `Time(s)`, `Acc_*`, `Gyr_*`) | yes |
| right shank IMU | `R_Shank_*.csv` | optional (emitted as NaN if absent) |
| POF intensity CSV | `*.csv` with `Time_s` + `Sensor_1_Heel/Sensor_2_5th_Meta/Sensor_3_Big_Toe` | optional |
| POF video | `*.mp4/.avi/.mov` (used only if no POF CSV) | optional |

For the intended "upload three files, get clean data" workflow, drop the FSR, IMU
and POF (CSV or video) into a single folder and run the command — everything else
is automatic. A POF CSV in `data/raw/pof/` is also picked up by name token.

### Acquisition protocol assumed
- 3 **left-foot start-stomps** at the very start of every recording (do **not**
  crop them off the video) — they define the single-anchor clock offset that
  aligns FSR, IMU and POF. No end-stomp is needed.

## `merged.csv` schema (canonical, 100 Hz)

```
time_s, POF_Heel, POF_5thMeta, POF_BigToe,
L_Acc_X, L_Acc_Y, L_Acc_Z, L_Gyr_X, L_Gyr_Y, L_Gyr_Z,
R_Acc_X, R_Acc_Y, R_Acc_Z, R_Gyr_X, R_Gyr_Y, R_Gyr_Z,
FSR_L_toe, FSR_L_heel, FSR_R_toe, FSR_R_heel,
phase_idx, phase_name [, ts_quality]
```
- `phase_idx`: 0..5 = LR, MST, TS, PSW, ISW, MTSW (left-leg phase).
- `ts_quality` (trailing extra, not read by training): `good` / `under_resolved`
  flags gait cycles whose TS segment is ≤1 FSR frame (FSR samples at ~62.5 Hz, so
  a real <16 ms terminal-stance is under-sampled, not missing).

## Algorithm (transplanted from the validated work, verbatim)

1. **Alignment** — detect the 3 start-stomps in FSR (left-pad pressure jump), IMU
   (|acc| peaks) and POF (synchronous 3-channel intensity dip); use each cluster
   centroid as a single-anchor offset to the FSR clock. Per-stomp residual is
   reported on the QC figure (typically a few ms). POF aligns the same way but is
   **validation-only** — it never enters the phase solve.
2. **6-phase FSM** — contralateral 4-bit code `[R_toe,R_heel,L_toe,L_heel]` →
   `CODE2PHASE` → cyclic FSM, run on Otsu switches, with two fixes:
   - heel pads **release near their own baseline** (`base + 0.30·range`) so the
     slow-releasing FSR heel does not eat the toe-only **TS** window;
   - each **LR onset is snapped to the L_heel rise-onset** (true initial contact)
     to remove the Otsu-midpoint + debounce latency.
3. **Crop + resample** — keep the clean gait-cycle span, resample IMU/POF/FSR to a
   uniform 100 Hz grid (linear) and the phase to the nearest FSR frame.

## Modules
- `gait_pipeline.py` — phase solve, alignment, resampling, QC figure, `process_session`.
- `pof_ingest.py` — POF CSV-or-video front-end with persistent ROI store
  (`data/raw/pof/pof_roi_store.json`); `cv2` imported lazily so the CSV path
  needs no OpenCV.
- `run_pipeline.py` — CLI entry point.

> The older per-stage scripts (`sync/align_fsr_imu.py`, `sync/align_by_events.py`,
> `processing/fsr/fsr_offline_analyze.py`, `processing/pof/extract_gait.py`) remain
> for standalone inspection/plotting, but this package is the canonical builder of
> the labelled `merged.csv` and supersedes their ad-hoc alignment for that purpose.
