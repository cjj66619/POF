# AI Handoff — Offline Gait Pipeline (POF + IMU + FSR → aligned, 6-class labeled)

> **Read this first.** It is the single source of truth for picking up this work in a
> fresh session. It explains *what is done*, *why the design is the way it is*, *how to
> run it*, and *what to do next*. Pair it with `processing/recognition/README.md`
> (code-level detail) and the in-file docstrings of `build_session.py` / `batch_build.py`.

---

## 1. One-paragraph status

The offline pipeline is **complete and validated**. It ingests, per walking session, a
POF fiber CSV + left/right shank IMU CSVs + a 4-channel FSR CSV, time-aligns all three to
the IMU master clock, trims to the walking segment, resamples to a common 100 Hz grid, and
attaches **event-driven 6-class gait-phase labels**. All **20 sessions** in `data/raw` have
been processed → `data/processed/<session_id>/{merged.csv, overview.png, align_report.txt}`
plus a batch `QC_summary.{csv,md}`. Result: **4 GREEN / 15 YELLOW / 1 RED**, cross-modal
POF↔FSR heel-strike agreement **0–190 ms median, no drift**, and **every session has full
6-class labels with zero `phase_idx == -1` gaps**. The delivered archive is
`/home/ubuntu/POF_processed_20sessions.zip`. User has been sent the results and is reviewing.

**Next pending step (not started):** generate a windowed training dataset for a 6-class
classifier from the 20 `merged.csv` files (see §9). Do not start it until the user approves
the batch.

---

## 2. Repository map (what matters)

Project root: `/home/ubuntu/project/POF_out/devin_project/`

```
config.py                         # ALL paths derive from here (PROJECT_ROOT-relative). Edit only this to relocate.
processing/recognition/
    build_session.py              # ★ PRODUCTION single-session pipeline (align + label + QC + figure)
    batch_build.py                # ★ batch driver: pair sessions<->POF by timestamp, run all, write QC summary
    README.md                     # code-level explanation of the recognition pipeline
sync/
    imu_gait_events.py            # Zhou-2016 jerk/gyro HS-TO detector (used ONLY as qualitative cross-check)
    align_by_events.py, align_fsr_imu.py   # earlier experiments, superseded by build_session.py
processing/fsr/fsr_offline_analyze.py      # original 4-bit FSR->phase logic (CODE2PHASE copied verbatim into build_session)
acquisition/                      # capture scripts (POF video->csv, IMU Movella, FSR serial). Not needed for offline processing.
docs/DATA_DICTIONARY.md           # raw file/column definitions
data/raw/{sessions,pof}/          # INPUT (20 session folders + 20 POF csvs)
data/processed/                   # OUTPUT (20 session dirs + QC_summary.{csv,md})
```

Ignore `_original_backup/` and `archive/` — pre-reorg copies kept for safety.

---

## 3. How to run

```bash
cd /home/ubuntu/project/POF_out/devin_project
python processing/recognition/batch_build.py        # all sessions, paths from config.py
# or a single session:
python processing/recognition/build_session.py
# or programmatically:
#   import build_session as bs
#   merged_df, qc_dict = bs.run(fsr, lshank, rshank, pof, meta, outdir, session_id, pof_rate_override=None)
```

Deps: `numpy pandas matplotlib scipy` (see `requirements.txt`). No GPU, runs in seconds/session.

**Input layout the batch expects** (auto-paired by the `YYYYMMDD_HHMMSS` stamp in names):
```
data/raw/sessions/session_YYYYMMDD_HHMMSS/
        FSRrec_*.csv  Left_Shank_*.csv  Right_Shank_*.csv  session_meta.txt
data/raw/pof/VID_YYYYMMDD_HHMMSS.csv
```
`session_meta.txt` must contain `go_epoch=<unix_seconds>` (the shared GO instant) and
`imu_file[Left_Shank]=...`, `imu_file[Right_Shank]=...`. A missing shank file is tolerated
(the present side becomes the master clock); a missing POF is reported, not fatal.

---

## 4. The alignment design — READ THIS, it is the crux of the whole project

This is where 90% of the iteration went. The history (see §8) matters because it is easy to
"re-fix" a non-bug and reintroduce the drift.

### 4.1 The three clocks
- **IMU = master clock.** Movella writes `Time(s) = sample_index / 30`, but it really samples
  ~**28.8 Hz**, so the IMU clock itself runs **~4% slow**. We align everything *to* this clock
  and never "correct" it — it is the reference by definition.
- **POF (video):** `Time_s = frame / 120`, but the phone camera really runs ~**115 fps**, so
  POF looks **~+4.25% fast** vs the IMU clock.
- **FSR:** `time.time()` wall-clock per row, but with serial-buffer lag + 16 ms Windows clock
  quantization; it also looks **~+4% fast** vs the slow IMU clock.

### 4.2 THE KEY DECISION: rate is a LOCKED DEVICE CONSTANT, not a per-session fit
Both POF and FSR are warped to the IMU clock with an **affine** map `imu = a*t + b`.
- **`a` (rate) is LOCKED to `POF_RATE_DEFAULT = 1.0425` for BOTH modalities, EVERY session.**
- **Only `b` (offset) is fitted per session.**

**Why locked, not fitted (do not undo this):** fitting `a` per session from the near-periodic
heel-strikes is **ill-conditioned** — the period aliases and the fitted rate scattered wildly
(0.94–1.09 across sessions), which *was* the cause of the "walks fine early, drifts late"
problem the user kept seeing. The rate is genuinely a hardware constant (camera vs IMU clock),
so locking it is both more correct and well-conditioned. Because POF and FSR share the **same**
locked `a`, **there is zero relative drift between them by construction** — the only residual
alignment error possible is a constant offset, which we measure and report (`pof_vs_fsr_med_ms`).

### 4.3 How the offset `b` is determined
- **Head stomps (always present):** all sessions have 3 deliberate foot-stomps at the start.
  They give 3 sharp IMU impacts and matching POF-heel drops / FSR force-rises → seed `b`.
- **Tail stomps (sometimes absent — user warned us):** when present they bound the end of the
  walk and add anchors; when absent the pipeline falls back to **head-only** offset
  (`anchor_mode = head-only`, flagged `HEAD_ONLY_ALIGN`, informational not a defect). The
  locked rate is what makes head-only safe — with no rate to fit, one anchor cluster suffices.
- **FSR offset refinement:** FSR's `b` is seeded from its head stomps, then **refined against
  the POF heel-strike train** — POF heel-drop (HS) vs FSR `L_heel` rising edge, both on the IMU
  clock, paired 1:1 across the whole walk (`offset_match()` in build_session.py). This is the
  "truth tier": both are real physical heel-strikes, matched event-to-event.

### 4.4 Truth tier vs cross-check — never confuse them
- **POF ↔ FSR heel-strike agreement = the truth metric.** Both are direct foot-force/contact
  signals; matched at HS across the walk; sample median +65 ms, batch 0–190 ms, no drift.
  This is what proves alignment+labels are correct.
- **IMU HS/TO (Zhou jerk method) = QUALITATIVE cross-check ONLY.** At ~28.8 Hz the <30 ms
  heel-strike impact is badly undersampled; IMU events are *structurally* right (HS after the
  mid-swing gyro trough, TO before the next) but drift up to several hundred ms in the late
  walk. **Do not use IMU events as a label anchor or as a pass/fail alignment metric.** The
  user explicitly probed this and agreed. They are drawn on `overview.png` only to confirm
  nothing is mislabeled (HS not swapped with TO).

---

## 5. The labeling design — event-driven, all 6 phases every cycle

Phases (fixed, **do not redefine**): `LR, MST, TS, PSW, ISW, MTSW` → `phase_idx 0..5`.
The ipsilateral (labeled) leg is **left** (`IPSI = "L"`).

- The 4-bit FSR code → phase map (`CODE2PHASE`) is **copied verbatim** from the user's
  `fsr_offline_analyze.py` and must not change.
- **But** boundaries are **event-anchored**, not pure FSM, because the raw FSM stalled
  (froze on illegal transition codes and on contralateral sensor faults):
  - **LR onset = ipsi `L_heel` rising edge (heel-strike / HS)** — the cycle anchor.
  - **TS onset = ipsi `L_heel` falling edge (heel-off).**
  - **ISW onset = ipsi `L_toe` falling edge (toe-off / TO).**
  - These 3 ipsilateral edges are clean hard anchors.
  - **MST / PSW / MTSW** need the contralateral (right) foot. When the right channel is healthy
    we use its real edges; when it is faulty (e.g. `R_heel` dropout) we **interpolate those 3
    interior boundaries by gait-cycle fraction** so every cycle still emits all 6 phases in
    order rather than dropping/merging them. `boundaries_interp` counts how many were filled.
- Net effect: **no `phase_idx == -1` gaps**, no frozen multi-second phases, sensible phase
  duration mix (MST longest, LR/TS short — physiologically correct).

---

## 6. Output schemas

**`merged.csv`** (one row per 100 Hz sample, model-ready):
```
time_s,
POF_Heel, POF_5thMeta, POF_BigToe,
L_Acc_X, L_Acc_Y, L_Acc_Z, L_Gyr_X, L_Gyr_Y, L_Gyr_Z,
R_Acc_X, R_Acc_Y, R_Acc_Z, R_Gyr_X, R_Gyr_Y, R_Gyr_Z,
FSR_L_toe, FSR_L_heel, FSR_R_toe, FSR_R_heel,
phase_idx (0-5), phase_name
```

**`QC_summary.csv`** columns (per session):
`session_id, pof_file, status, flags, anchor_mode, tail_stomps, n_cycles, n_samples,
walk_start_s, walk_end_s, walk_dur_s, pof_a, pof_b, pof_rate_pct, pof_resid_max_ms,
fsr_a, fsr_b, fsr_rate_pct, fsr_resid_max_ms, pof_vs_fsr_med_ms, pof_vs_fsr_p90_ms,
pof_vs_fsr_max_ms, pof_vs_fsr_outliers, boundaries_interp, phase_min_samples,
neg1_in_window, rheel_fault_pct, n_LR..n_MTSW, imu_master, imu_missing`

**Status flags (see `QC_summary.md` legend):**
- `GREEN` clean dual-anchor, low cross-modal offset.
- `HEAD_ONLY_ALIGN` (YELLOW) no tail stomp → rate locked to constant; low median proves it's fine. **Informational, not a defect.**
- `ALIGN_NOISE` (YELLOW) a few late/edge cycles have >200 ms cross-modal spread (edge-detection noise, not drift).
- `RHEEL_FAULT` (YELLOW 25–50%) / `RHEEL_FAULT_SEVERE` (RED >50%) right-heel FSR dropout → contralateral phases partly interpolated.
- `IMU_L_MISSING` / `IMU_R_MISSING` (YELLOW) one shank file absent; present side used as master.
- `ALIGN_OFFSET` (RED) systematic median offset >200 ms (genuine). `MANY_INTERP` many contra boundaries interpolated.

---

## 7. Final batch result (20 sessions)

`GREEN 4 / YELLOW 15 / RED 1`. Cross-modal median 0–190 ms, no drift, all sessions
`neg1_in_window = 0`.

| session | status | flags | mode | cyc | med ms | p90 ms | rheel% |
|---|---|---|---|---|---|---|---|
| 164538 | GREEN | - | head+tail | 10 | 95 | 121 | 3.7 |
| 164813 | YELLOW | RHEEL_FAULT | head+tail | 10 | 80 | 91 | 30.8 |
| 164948 | YELLOW | HEAD_ONLY_ALIGN | head-only | 10 | 180 | 190 | 11.2 |
| 165130 | GREEN | - | head+tail | 10 | 20 | 40 | 13.8 |
| 165408 | YELLOW | HEAD_ONLY_ALIGN | head-only | 11 | 80 | 99 | 14.2 |
| 165621 | YELLOW | HEAD_ONLY_ALIGN | head-only | 11 | 60 | 79 | 3.1 |
| 165812 | YELLOW | HEAD_ONLY_ALIGN | head-only | 12 | 40 | 58 | 0.0 |
| 170007 | YELLOW | HEAD_ONLY_ALIGN | head-only | 10 | 50 | 60 | 0.0 |
| 170145 | YELLOW | HEAD_ONLY_ALIGN | head-only | 10 | 40 | 50 | 3.7 |
| **170328** | **RED** | RHEEL_FAULT_SEVERE;ALIGN_NOISE;HEAD_ONLY_ALIGN;MANY_INTERP | head-only | 11 | 0 | 387 | **62.0** |
| 170502 | YELLOW | ALIGN_NOISE;HEAD_ONLY_ALIGN | head-only | 10 | 190 | 220 | 0.0 |
| 170651 | YELLOW | ALIGN_NOISE;HEAD_ONLY_ALIGN | head-only | 10 | 160 | 250 | 0.1 |
| 170904 | YELLOW | HEAD_ONLY_ALIGN | head-only | 10 | 80 | 90 | 5.2 |
| 171107 | YELLOW | ALIGN_NOISE;HEAD_ONLY_ALIGN | head-only | 9 | 70 | 484 | 0.1 |
| 171302 | YELLOW | ALIGN_NOISE;IMU_L_MISSING | head+tail | 6 | 70 | 228 | 0.1 |
| 171520 | GREEN | - | head+tail | 9 | 100 | 110 | 0.0 |
| 171710 | YELLOW | HEAD_ONLY_ALIGN | head-only | 10 | 40 | 60 | 0.0 |
| 171848 | GREEN | - | head+tail | 10 | 85 | 91 | 0.0 |
| 172057 | YELLOW | HEAD_ONLY_ALIGN | head-only | 11 | 20 | 60 | 0.0 |
| 172335 | YELLOW | IMU_R_MISSING | head+tail | 11 | 25 | 187 | 0.0 |

**The one RED (170328):** right-heel FSR channel 62% dropout → contralateral phases heavily
interpolated. This is a **data-quality** problem, not a pipeline bug. Recommend excluding it
(or using ipsilateral-only features) for training; do not "fix" by changing the pipeline.

---

## 8. History of dead-ends (so you don't repeat them)

1. **FSR `-1.0s` offset** — bug: FSR timestamps are 16 ms-quantized with duplicates, blew up a
   `np.gradient`. Fixed by resample-then-difference. (Then the whole offset approach was
   superseded by event matching anyway.)
2. **"FSR has no rate drift, only a constant offset"** — WRONG assumption that caused late-walk
   drift. FSR drifts ~+4% just like POF. Fixed by giving FSR the same affine.
3. **Per-session rate fitting (POF and FSR)** — ill-conditioned, scattered 0.94–1.09, *the*
   root cause of recurring drift. **Fixed permanently by locking rate to the device constant
   1.0425 and fitting only offset.** ← the single most important fix; see §4.2.
4. **Pure 4-bit FSM labeling** — froze on illegal codes, on `max_advance=2`, and on
   contralateral sensor faults (15–20 s "lost phases"). Fixed by event-anchored boundaries +
   fractional interpolation of contra interior boundaries (§5).
5. **Trusting IMU HS/TO as truth** — undersampled at 28.8 Hz, drifts hundreds of ms. Demoted to
   qualitative cross-check (§4.4).
6. **`max(|residual|)` cross-modal metric** — a single missed edge faked an "ALIGN_DRIFT" RED.
   Fixed: gate inliers to ±700 ms (<one gait cycle), report median + p90 + outlier count.

**Things the user explicitly told us (honor these):**
- "有的数据可能没有后面部分的跺脚对齐，但是可以保证都有前面部分的跺脚对齐" — some sessions
  lack tail stomps, all have head stomps → head-only fallback is required and expected.
- Don't change the 6-phase definitions or the 4-bit→phase map.
- Don't hide data-quality issues (surface them in QC).
- Phase onset must sit on the physical edge (LR exactly at `L_heel` rise) — the user rejected
  several earlier versions for onsets that lagged the heel-strike.

---

## 9. Next step: windowed dataset for the 6-class classifier (PENDING user OK)

When approved, build sliding windows from the 20 `merged.csv`:
- Suggested: fixed-length windows (e.g. 0.5–1.0 s) at the 100 Hz grid, stride ~50%, label =
  majority (or center-sample) `phase_idx`. Also consider per-cycle normalized windows.
- Feature columns: POF (3) + IMU L/R (12) + FSR (4) = 19 channels. Consider an **ipsi-only**
  variant (drop R_* / FSR_R_*) so RHEEL_FAULT sessions stay usable.
- **Split by session, not by window** (avoid leakage). Hold out whole sessions for val/test.
- **Exclude or down-weight RED 170328**; treat YELLOW `RHEEL_FAULT`/`ALIGN_NOISE` with care.
- Classes are imbalanced (MST largest; LR/TS/MTSW small) — report per-class and plan
  class-weighting/resampling.
- Output suggestion: `data/processed/windows/{X.npy,y.npy,groups.npy}` or an HDF5, + a short
  data-card. Confirm window length / stride / feature set with the user before generating.

---

## 10. Deliverables already produced
- `/home/ubuntu/POF_processed_20sessions.zip` — 20 session dirs + `QC_summary.{csv,md}`.
- `data/processed/QC_summary.md` — per-session table + flag legend + "how to read".
- `qc_contact.png` (in `/home/ubuntu/`) — 4 representative overviews (GREEN / head-only / sample / RED).
