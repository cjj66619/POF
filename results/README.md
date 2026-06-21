# processing/recognition/ — offline alignment + 6-class labeling pipeline

This folder contains the **production offline pipeline** that turns raw per-session
recordings (POF + IMU L/R + FSR) into aligned, resampled, **6-class gait-phase labeled**
tables ready for model training.

> For the full design rationale, alignment history, and next steps, see the repo-root
> **`HANDOFF.md`** — it is the authoritative handoff document. This README is the
> code-level quick reference.

## Files

| File | Role |
|---|---|
| `build_session.py` | **Single-session pipeline.** Align 3 modalities → IMU clock, trim to walk, resample to 100 Hz, attach event-driven 6-class labels, write `merged.csv` + `overview.png` + `align_report.txt`, return `(merged_df, qc_dict)`. |
| `batch_build.py` | **Batch driver.** Discover/pair every `session_*` folder with its `VID_*.csv` by timestamp, run `build_session.run` on each, write `QC_summary.{csv,md}`. |

## Run

```bash
cd <repo_root>
python processing/recognition/batch_build.py     # all sessions (paths from config.py)
python processing/recognition/build_session.py    # one default session
```

Programmatic:
```python
import build_session as bs
merged_df, qc = bs.run(fsr, lshank, rshank, pof, meta, outdir, session_id,
                       pof_rate_override=None)   # rate is normally the locked constant
```

## How alignment works (short version — full version in HANDOFF.md §4)

- All modalities are warped to the **IMU master clock** with an affine `imu = a*t + b`.
- **`a` (rate) is LOCKED to the device constant `POF_RATE_DEFAULT = 1.0425` for BOTH POF and
  FSR, every session.** Camera (~115 fps, not 120) and FSR wall-clock both run ~+4.25% vs the
  Movella IMU clock (writes `Time=sample/30`, really ~28.8 Hz). Fitting `a` per session from
  near-periodic heel-strikes is ill-conditioned and was the cause of the old late-walk drift —
  **do not reintroduce per-session rate fitting.**
- **`b` (offset)** is fitted per session: POF from the 3 head stomps; FSR seeded from its head
  stomps then refined against the POF heel-strike train (`offset_match()`).
- **Tail stomps are optional** — when absent the session runs head-only (`HEAD_ONLY_ALIGN`,
  informational). The locked rate is what makes a single anchor cluster sufficient.
- POF and FSR share the same locked rate → **no relative drift by construction**; the only
  residual is a constant offset, reported as `pof_vs_fsr_med_ms` (the truth metric).
- **IMU HS/TO (Zhou jerk, `sync/imu_gait_events.py`)** is a *qualitative* cross-check only —
  undersampled at 28.8 Hz, never used as a label anchor or pass/fail metric.

## How labeling works

6 phases `LR, MST, TS, PSW, ISW, MTSW` (`phase_idx 0..5`), ipsi leg = left. The 4-bit
`CODE2PHASE` map is copied verbatim from `processing/fsr/fsr_offline_analyze.py`. Boundaries
are **event-anchored**: LR=ipsi `L_heel` rise (HS), TS=ipsi `L_heel` fall, ISW=ipsi `L_toe`
fall (TO); the 3 contralateral interior boundaries (MST/PSW/MTSW) use the right foot when
healthy, else are interpolated by gait-cycle fraction so every cycle keeps all 6 phases (no
`-1` gaps, no frozen phases).

## Outputs

- `data/processed/<session_id>/merged.csv` — 100 Hz aligned+labeled table (22 columns; schema
  in HANDOFF.md §6).
- `data/processed/<session_id>/overview.png` — sanity figure (phase bands + IMU HS/TO marks).
- `data/processed/<session_id>/align_report.txt` — affine params + cross-modal validation + QC.
- `data/processed/QC_summary.{csv,md}` — per-session GREEN/YELLOW/RED + flags + legend.

---

## Still to build: the classifier

The recognition **model** is not implemented yet (core paper deliverable). Target:

- **Inputs:** POF (3) + IMU L/R (12) + FSR (4) channels from the `merged.csv` files.
- **Headline experiment:** ablation **POF-only vs IMU-only vs Fusion** (expect Fusion wins —
  POF dominates stance, IMU dominates swing).
- **Metrics:** per-phase F1, macro-F1, confusion matrix, **LOSO** cross-validation.
- **Split by session** (no window leakage). Exclude/own-handle the RED session (170328).

Suggested layout when you start: `dataset.py` (window + label), `features.py`, `models.py`,
`train.py` (LOSO loop), `evaluate.py`. All paths via `import config as pof_config`.
