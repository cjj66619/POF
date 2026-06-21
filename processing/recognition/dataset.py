# -*- coding: utf-8 -*-
"""Windowed dataset builder for the 6-class gait-phase classifier.

Reads the per-session ``merged.csv`` files (100 Hz, already aligned + labelled by
the offline pipeline) and turns them into fixed-length sliding windows suitable
for the POF-only / IMU-only / cross-attention-fusion models in ``models.py``.

Design choices (see also processing/recognition/README.md):
- features = POF (3 ch) + IMU (12 ch); an ``ipsi_only`` variant keeps just the
  left foot (POF 3 + left-shank IMU 6) so sessions with a right-foot FSR fault
  remain usable;
- one window -> one label using the **centre sample** ``phase_idx`` (more stable
  near phase boundaries than majority vote);
- ``groups`` carries the session id so training can split **by session**
  (leave-one-session-out), never by random window -> no leakage.

Standardisation is intentionally NOT done here: it must be fit on the training
fold only. ``train.py`` fits a ``StandardScaler`` per fold.
"""
import os
import glob
import numpy as np
import pandas as pd

# ---- column groups in merged.csv -------------------------------------------
POF_COLS = ["POF_Heel", "POF_5thMeta", "POF_BigToe"]
IMU_L_COLS = ["L_Acc_X", "L_Acc_Y", "L_Acc_Z", "L_Gyr_X", "L_Gyr_Y", "L_Gyr_Z"]
IMU_R_COLS = ["R_Acc_X", "R_Acc_Y", "R_Acc_Z", "R_Gyr_X", "R_Gyr_Y", "R_Gyr_Z"]
LABEL_COL = "phase_idx"

PHASE_NAMES = ["LR", "MST", "TS", "PSW", "ISW", "MTSW"]  # phase_idx 0..5
N_CLASSES = 6

# Sessions to skip / handle with care (from results/.../QC_summary.md).
RED_SESSIONS = {"session_20260607_170328"}  # RED: severe RHEEL fault + align noise


def find_session_csvs(sessions_dir):
    """Return {session_id: path_to_merged.csv} for every session folder."""
    out = {}
    for csv_path in sorted(glob.glob(os.path.join(sessions_dir, "*", "merged.csv"))):
        sid = os.path.basename(os.path.dirname(csv_path))
        out[sid] = csv_path
    return out


def _windowize(values, labels, window_size, stride):
    """Slice (T, C) -> (N, window_size, C); label = centre-sample phase."""
    xs, ys = [], []
    centre = window_size // 2
    for start in range(0, len(values) - window_size + 1, stride):
        win = values[start:start + window_size]
        lab = labels[start + centre]
        if lab < 0:  # guard against any -1 gap (should not happen in this data)
            continue
        xs.append(win)
        ys.append(int(lab))
    if not xs:
        return (np.empty((0, window_size, values.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=np.int64))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def build_windows(sessions_dir, window_size=50, stride=25, ipsi_only=False,
                  exclude_red=True):
    """Build the full windowed dataset across all sessions.

    Returns
    -------
    Xp : (N, window_size, 3)   POF windows
    Xi : (N, window_size, 6 or 12)  IMU windows
    y  : (N,)  int64 labels in [0, 5]
    groups : (N,) array of session ids (for LOSO splitting)
    feat_names : (pof_cols, imu_cols) used
    """
    imu_cols = IMU_L_COLS if ipsi_only else IMU_L_COLS + IMU_R_COLS
    sess = find_session_csvs(sessions_dir)

    Xp_all, Xi_all, y_all, g_all = [], [], [], []
    for sid, path in sess.items():
        if exclude_red and sid in RED_SESSIONS:
            continue
        df = pd.read_csv(path)
        missing = [c for c in POF_COLS + imu_cols + [LABEL_COL] if c not in df.columns]
        if missing:
            # a session missing a whole IMU side (e.g. IMU_L_MISSING) is skipped
            print(f"[skip] {sid}: missing columns {missing}")
            continue
        pof = df[POF_COLS].to_numpy(dtype=np.float32)
        imu = df[imu_cols].to_numpy(dtype=np.float32)
        lab = df[LABEL_COL].to_numpy()

        xp, yp = _windowize(pof, lab, window_size, stride)
        xi, _ = _windowize(imu, lab, window_size, stride)
        if len(xp) == 0:
            continue
        # Drop windows with NaN (e.g. a session with a dead IMU leg has a whole
        # side filled with NaN). Done jointly so POF/IMU/label stay aligned.
        good = ~(np.isnan(xp).any(axis=(1, 2)) | np.isnan(xi).any(axis=(1, 2)))
        n_drop = int((~good).sum())
        if n_drop:
            print(f"[nan] {sid}: dropping {n_drop}/{len(good)} window(s) with NaN")
        xp, xi, yp = xp[good], xi[good], yp[good]
        if len(xp) == 0:
            print(f"[skip] {sid}: all windows contain NaN (missing IMU side?)")
            continue
        Xp_all.append(xp)
        Xi_all.append(xi)
        y_all.append(yp)
        g_all.append(np.array([sid] * len(yp)))

    if not Xp_all:
        raise RuntimeError(f"No usable sessions found under {sessions_dir}")

    Xp = np.concatenate(Xp_all)
    Xi = np.concatenate(Xi_all)
    y = np.concatenate(y_all)
    groups = np.concatenate(g_all)
    return Xp, Xi, y, groups, (POF_COLS, imu_cols)


def class_weights(y, n_classes=N_CLASSES):
    """Inverse-frequency class weights (for CrossEntropyLoss) -> handles imbalance."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return (w / w.mean()).astype(np.float32)


if __name__ == "__main__":
    # quick smoke test / data card
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    import config as pof_config

    Xp, Xi, y, groups, (pc, ic) = build_windows(pof_config.SESSIONS_DIR)
    print(f"sessions used : {len(set(groups))}")
    print(f"windows       : {len(y)}")
    print(f"POF window    : {Xp.shape}  cols={pc}")
    print(f"IMU window    : {Xi.shape}  cols={ic}")
    print("class counts  :", {PHASE_NAMES[i]: int(c) for i, c in enumerate(np.bincount(y, minlength=N_CLASSES))})
    print("class weights :", class_weights(y).round(3).tolist())
