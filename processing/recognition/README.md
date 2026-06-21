# processing/recognition/ — 6-class gait-phase classifier (cross-LSTM)

This module is the **core deliverable**: it recognises the 6 gait phases
(LR / MST / TS / PSW / ISW / MTSW) from the fused **POF + IMU** signal.

The algorithm is the **cross-LSTM** (cross-attention + LSTM, Niu 2025), here
**adapted from regression to 6-class classification** and from IMU+sEMG to
POF+IMU. The original source is kept verbatim under `reference_cross_lstm/` for
provenance (it predicts a joint moment from IMU+sEMG; see its README).

## Files

| File | Role |
|------|------|
| `dataset.py` | read per-session `merged.csv` (100 Hz, labelled) → sliding windows; centre-sample label; `groups` = session id for LOSO; `class_weights()` for imbalance |
| `models.py`  | `POFOnlyLSTM` / `IMUOnlyLSTM` / `ConcatLSTM` / **`CrossAttnLSTM`** (symmetric POF↔IMU cross-attention, main model) |
| `train.py`   | leave-one-session-out (LOSO) loop: per-fold standardisation, class-weighted `CrossEntropyLoss`, early stopping; device-agnostic (CPU/GPU) |
| `evaluate.py`| macro-F1 / per-phase F1 / classification report / confusion-matrix figure |
| `reference_cross_lstm/` | original cross-LSTM source (EMG regression) + its README, for reference only |

## Data flow

```
results/POF_processed_20sessions/<session>/merged.csv   (100 Hz, phase_idx labels)
      └─ dataset.build_windows()  → windows (POF 3ch + IMU 12ch) + labels + groups
            └─ train.py (LOSO)    → per-fold scale → train CrossAttnLSTM → predict held-out
                  └─ evaluate.py  → macro/per-phase F1 + confusion matrix
```

Input columns are defined in `dataset.py` (`POF_COLS`, `IMU_L_COLS`, `IMU_R_COLS`)
and documented in `docs/DATA_DICTIONARY.md`. The RED session (`170328`) is
excluded by default.

## How to run the headline ablation

```bash
# main fusion model
python processing/recognition/train.py --model cross_attn

# single-modality baselines (the paper's core comparison)
python processing/recognition/train.py --model imu_only
python processing/recognition/train.py --model pof_only

# fusion without attention (ablation)
python processing/recognition/train.py --model concat

# only left foot (keeps sessions with a right-foot FSR fault)
python processing/recognition/train.py --model cross_attn --ipsi_only
```

Useful flags: `--window_size 50` (0.5 s @100 Hz), `--stride 25`, `--hidden_dim`,
`--dropout`, `--lr`, `--epochs`, `--patience`. Confusion matrices are written to
`results/figures/recognition/`.

## Important notes (small-data regime)

- The current dataset is small (~19 usable sessions, ~1.8k windows, essentially
  one subject). Treat results as a **pipeline check, not a final claim**. Collect
  more subjects (target ≥5 for a meaningful LOSO) before reporting headline numbers.
- Classes are imbalanced (TS / MTSW small) → always read **per-phase F1**, not
  overall accuracy. Inverse-frequency class weights are on by default.
- Split is **by session** (LOSO) to avoid leakage from adjacent windows.
- `checkpoints/` holds saved weights; `data/processed/windows/` can cache windowed arrays.
