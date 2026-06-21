# POF Insole + IMU — Gait Phase Recognition

**Working title:** *Multimodal Fusion of a Plastic Optical Fiber Insole and an IMU for Gait Phase Recognition*
(Chinese title locked in the project report; see notes below.)

Offline multimodal study: a camera-readout **plastic optical fiber (POF)** insole and an
**IMU** are fused to classify the gait cycle into **6 phases**. Foot-mounted **FSR**
switches provide the gold-standard labels (used only for labeling/training, not deployed).

> **This is the integrated project.** It merges the POF+IMU acquisition/processing
> pipeline with the **cross-LSTM** algorithm (cross-attention + LSTM) which now lives,
> adapted to 6-class classification, in `processing/recognition/`. Data unrelated to
> POF+IMU (the original cross-LSTM sEMG/`.mat` datasets and MATLAB preprocessing,
> deprecated encoder/3-IMU/ankle-angle experiments, backups and redundant zips) has
> been removed. See `processing/recognition/README.md` for the algorithm details.

> **Note on docs language:** the in-repo docs are written in English on purpose. The authoring
> tool used to assemble this folder corrupts CJK text, so English avoids silent data loss.
> All *source-code Chinese comments are byte-for-byte unchanged* from your original files.

---

## 1. The task in one picture

- **Inputs to the model:** POF (3 channels/foot) + IMU (shank/foot motion).
- **Labels (gold standard):** 4-channel FSR encoded as a 4-bit pattern.
- **Why fuse?** POF is informative during **stance** (foot loaded); the IMU is informative
  during **swing** (limb in motion). They are complementary, so fusion should win across all
  6 phases. This complementarity is the core scientific claim (prove via POF-only / IMU-only /
  Fusion ablation).
- **Everything is offline** — POF is captured by a smartphone camera (~120 fps), so real-time
  classification is out of scope.

### 6-class gait phase definition (FSR 4-bit code = L_heel L_toe R_heel R_toe convention from your diagram)

| Phase | Name | FSR code | Key event |
|------:|------|:--------:|-----------|
| 0 | LR  (Loading Response) | 1001 | contains HS (heel strike) |
| 1 | MST (Mid Stance)       | 0011 | |
| 2 | TS  (Terminal Stance)  | 0010 | |
| 3 | PSW (Pre-Swing)        | 0110 | contains TO (toe-off) |
| 4 | ISW (Initial Swing)    | 1100 | |
| 5 | MSW+TSW (Mid/Terminal Swing, merged) | 1000 | |

(Exact bit-to-foot mapping follows your annotated figure; verify against `data/raw/fsr/` headers.)

---

## 2. Folder structure

```
POF_IMU_GaitPhase/
├── README.md
├── config.py                 # central path config — EDIT HERE if layout changes
├── requirements.txt
├── .gitignore
├── PATH_CHANGES.md           # audit log of the original POF reorg (moves + code edits)
├── acquisition/              # data-collection scripts (need real hardware)
│   ├── pof/                  #   smartphone-video -> POF intensity
│   ├── fsr/                  #   GT-FSR-12 serial board capture + live gait FSM
│   ├── fsr_and_imu/          #   combined FSR+IMU capture
│   └── imu/                  #   Movella DOT capture + the movella SDK package
├── processing/               # offline signal processing & feature extraction
│   ├── pof/                  #   POF video -> gait features
│   ├── fsr/                  #   FSR analysis / plots / label derivation
│   ├── imu/                  #   IMU gait analysis / plots
│   └── recognition/          #   ★ gait-phase classifier (cross-LSTM, IMPLEMENTED)
│       ├── dataset.py        #     merged.csv -> sliding windows + LOSO groups
│       ├── models.py         #     POF-only / IMU-only / concat / CrossAttnLSTM
│       ├── train.py          #     LOSO training + early stopping
│       ├── evaluate.py       #     macro/per-phase F1 + confusion matrix
│       └── reference_cross_lstm/  # original cross-LSTM source (EMG regression), reference only
├── sync/                     # cross-modality alignment (FSR <-> IMU)
├── data/
│   ├── raw/{pof,imu,fsr,video}/   # all raw data, centralized here
│   ├── processed/                # aligned datasets / features / labels
│   └── calibration/              # POF calibration summary
├── results/                  # HANDOFF.md, QC, figures, and the 20 labelled sessions
│   └── POF_processed_20sessions/ # <session>/merged.csv (100 Hz, phase_idx labels)
├── hardware/                 # CAD (insole) + vendor config tool
├── paper/                    # draft/ slides/ figures/ refs/
└── docs/                     # DATA_DICTIONARY.md, environment setup notes
```

---

## 3. Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
pip install -r requirements.txt
```

Two dependencies need manual handling (see `requirements.txt`):
- **`movelladot_pc_sdk`** — Movella DOT PC SDK, a proprietary wheel from Movella (not on PyPI).
  Only needed to *collect* IMU data; offline processing of existing CSVs does not need it.
- **`winsound`** — Windows-only stdlib (used by some acquisition scripts for audible cues).

## 4. How paths work (read this if you move the folder)

All scripts import the path module via a short auto-added header that walks up the tree to find
`config.py`. It is imported as `import config as pof_config` and referenced as e.g.
`pof_config.IMU_RAW` — the alias avoids clashing with SDK code that uses a local variable named
`config` (e.g. Movella `config = SensorConfiguration(...)`).
So you can place `devin_project` anywhere (e.g. `D:\Desktop\POF\devin_project`) and it just works.
If you ever restructure `data/`, edit only `config.py`.

## 5. Typical offline pipeline

### 5.0 One-click build (recommended) — `processing/pipeline/`

Drop one session's three modalities (FSR switch CSV, left/right shank IMU CSVs,
and the POF intensity CSV **or** the phone video) into a single folder and run:

```bash
python processing/pipeline/run_pipeline.py data/raw/sessions/<session_folder>
```

This produces `results/POF_processed_20sessions/<session_id>/merged.csv` (100 Hz,
the schema in §2 / `dataset.py`) plus a 5-panel QC `timeseries.png`, doing
stomp single-anchor alignment, the 6-phase FSM (with the heel-release + LR-onset
fixes), POF alignment (validation only), crop and resample automatically. POF is
auto-resolved: an intensity CSV is used if present, otherwise the video is
processed (ROI boxes selected once and reused). It is the **canonical builder**
of the labelled per-session files and replaces hand-running steps 1–4 below. See
`processing/pipeline/README.md`.

The steps below remain available as standalone per-stage tools (inspection,
plots, alternative event-based alignment):

1. **POF**: `acquisition/pof/light_to_csv.py` turns a smartphone video into per-frame POF
   intensities (writes to `data/raw/pof/`).
2. **IMU**: collect with `acquisition/imu/...` (writes to `data/raw/imu/`), inspect with
   `processing/imu/gait_phase_analysis.py`.
3. **FSR**: capture with `acquisition/fsr/...` (writes to `data/raw/fsr/`); derive phase labels.
4. **Sync**: `sync/align_fsr_imu.py` / `sync/align_by_events.py` align modalities into
   `data/processed/`.
5. **Recognition** *(implemented)*: train the 6-class POF+IMU fusion classifier in
   `processing/recognition/` (cross-LSTM). Runs the POF-only / IMU-only / Fusion ablation
   under leave-one-session-out, reporting macro/per-phase F1 + confusion matrix:
   ```bash
   python processing/recognition/train.py --model cross_attn   # main fusion model
   python processing/recognition/train.py --model imu_only      # baseline
   python processing/recognition/train.py --model pof_only       # baseline
   ```
   See `processing/recognition/README.md` for details and flags.

## 6. See also

- `PATH_CHANGES.md` — every move and code edit, for auditing.
- `docs/DATA_DICTIONARY.md` — column schemas, units, sampling rates.
- Project report & literature review (delivered separately): scope, gaps, 5-stage plan.
