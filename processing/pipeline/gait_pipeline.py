# -*- coding: utf-8 -*-
"""End-to-end offline gait-phase pipeline (FSR + IMU + POF -> labelled merged.csv).

Drop a single raw session (FSR switch CSV, left/right shank IMU CSVs, and the POF
light-intensity CSV *or* the phone video) into one folder and this module produces
a per-session ``merged.csv`` on a uniform 100 Hz grid carrying:

    phase_idx, phase, ts_quality, t_aligned,
    L_Acc_X..L_Gyr_Z [, R_Acc_X..R_Gyr_Z], POF_Heel, POF_5thMeta, POF_BigToe

which is exactly the schema consumed by ``processing/recognition/dataset.py``.
A QC ``timeseries.png`` (FSR raw / IMU acc / IMU gyro / POF / staircase phase) is
written next to it.

What it does, in order:
  1. detect the 3 start-stomps (left foot) in FSR, IMU and POF and use the stomp
     cluster centroid as a single-anchor clock offset (no affine; <15 s drift is
     negligible).  Per-stomp residual is reported for QC.
  2. solve the project's real 6-phase contralateral 4-bit FSM on the walking
     window, with two fixes carried over from the validation work:
       - heel RELEASE near its own baseline (base + 0.30*range) so the slow FSR
         heel pad does not eat the toe-only TS window;
       - LR onset snapped to the L_heel rise-onset (true initial contact) instead
         of the threshold-delayed midpoint.
  3. align POF to the FSR clock by the same stomps (POF is validation-only, it
     never enters the phase solve).
  4. crop to the clean gait-cycle span and resample everything to 100 Hz.

Paths come from ``config.py`` so the project stays portable; ``run_pipeline.py``
is the CLI entry point.
"""
import os
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import find_peaks

# ---------------------------------------------------------------- phase tables
PHASE_ORDER = ["LR", "MST", "TS", "PSW", "ISW", "MTSW"]
PHASE_IDX = {p: i for i, p in enumerate(PHASE_ORDER)}
# contralateral 4-bit code [R_toe, R_heel, L_toe, L_heel] -> phase (project's table)
CODE2PHASE = {0b1001: "LR", 0b0011: "MST", 0b0010: "TS",
              0b0110: "PSW", 0b1100: "ISW", 0b1000: "MTSW"}
PHASE_COLORS = {"LR": "#4C72B0", "MST": "#55A868", "TS": "#C44E52",
                "PSW": "#8172B3", "ISW": "#CCB974", "MTSW": "#64B5CD"}

FSR_COLS = ["L_toe", "L_heel", "R_toe", "R_heel"]
POF_CHANS = ["Sensor_1_Heel", "Sensor_2_5th_Meta", "Sensor_3_Big_Toe"]
POF_OUT = {"Sensor_1_Heel": "POF_Heel", "Sensor_2_5th_Meta": "POF_5thMeta",
           "Sensor_3_Big_Toe": "POF_BigToe"}
POF_COLORS = {"Sensor_1_Heel": "#0072BD", "Sensor_2_5th_Meta": "#D95319",
              "Sensor_3_Big_Toe": "#77AC30"}
IMU_ACC = ["Acc_X(g)", "Acc_Y(g)", "Acc_Z(g)"]
IMU_GYR = ["Gyr_X(rad/s)", "Gyr_Y(rad/s)", "Gyr_Z(rad/s)"]
# output column names in the canonical merged.csv schema
L_OUT_COLS = ["L_Acc_X", "L_Acc_Y", "L_Acc_Z", "L_Gyr_X", "L_Gyr_Y", "L_Gyr_Z"]
R_OUT_COLS = ["R_Acc_X", "R_Acc_Y", "R_Acc_Z", "R_Gyr_X", "R_Gyr_Y", "R_Gyr_Z"]
FSR_OUT_COLS = ["FSR_L_toe", "FSR_L_heel", "FSR_R_toe", "FSR_R_heel"]

# heel releases near its own baseline (see module docstring / validation notes)
HEEL_RELEASE_BETA = 0.30
OUT_HZ = 100.0


# =============================================================== FSR -> phase
def otsu_threshold(x, nbins=128):
    x = np.asarray(x, float); lo, hi = np.percentile(x, [1, 99])
    if hi - lo < 1e-6:
        return float(lo)
    hist, edges = np.histogram(x, bins=nbins, range=(lo, hi))
    p = hist.astype(float) / hist.sum(); centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p); mu = np.cumsum(p * centers); mu_T = mu[-1]
    denom = omega * (1 - omega); denom[denom == 0] = 1e-12
    sigma_b2 = (mu_T * omega - mu) ** 2 / denom
    return float(centers[np.argmax(sigma_b2)])


def auto_thresholds(df, factor=1.0):
    return {c: otsu_threshold(df[c].to_numpy()) * factor for c in FSR_COLS}


def apply_threshold_heelrelease(df, thr, off_ratio=0.5, beta_heel=HEEL_RELEASE_BETA):
    """Otsu ON-threshold for all pads; heel pads RELEASE at base + beta*range so
    the slow heel pad does not hold the toe-only TS window shut. Toe pads keep the
    plain 0.5*Otsu release."""
    out = {}
    for c in FSR_COLS:
        v = df[c].to_numpy(); on_thr = thr[c]
        if "heel" in c:
            base = np.percentile(v, 8); pk = np.percentile(v, 92)
            off_thr = base + beta_heel * (pk - base)
        else:
            off_thr = on_thr * off_ratio
        st = np.zeros(len(v), np.int8); s = 0
        for i, x in enumerate(v):
            if s == 0 and x >= on_thr:
                s = 1
            elif s == 1 and x <= off_thr:
                s = 0
            st[i] = s
        out[c] = st
    return pd.DataFrame(out)


def debounce_asym(arr, t, hold_on, hold_off):
    n = len(arr)
    if n == 0:
        return arr.copy()
    out = arr.copy(); state = int(arr[0]); cand = state; cand_since = t[0]; out[0] = state
    for i in range(1, n):
        v = int(arr[i])
        if v == state:
            cand = state; cand_since = t[i]
        else:
            if v != cand:
                cand = v; cand_since = t[i]
            else:
                need = hold_on if v == 1 else hold_off
                if t[i] - cand_since >= need:
                    state = v
        out[i] = state
    return out


def debounce(sw, t, hon, hoff):
    return pd.DataFrame({c: debounce_asym(sw[c].to_numpy(), t, hon, hoff) for c in sw.columns})


def encode_codes(sw, ipsi="L"):
    if ipsi == "L":
        c_t = sw["R_toe"].to_numpy(); c_h = sw["R_heel"].to_numpy()
        i_t = sw["L_toe"].to_numpy(); i_h = sw["L_heel"].to_numpy()
    else:
        c_t = sw["L_toe"].to_numpy(); c_h = sw["L_heel"].to_numpy()
        i_t = sw["R_toe"].to_numpy(); i_h = sw["R_heel"].to_numpy()
    return (c_t << 3) | (c_h << 2) | (i_t << 1) | i_h


def fsm_phases(codes, t, dwell=0.008, max_advance=2):
    state = None; cand = None; cand_since = None
    out = np.full(len(codes), "", dtype=object)
    for i in range(len(codes)):
        obs = CODE2PHASE.get(int(codes[i]))
        if obs is None:
            out[i] = state or ""; continue
        if state is None:
            state = obs; out[i] = state; continue
        if obs == state:
            cand = obs; cand_since = None; out[i] = state; continue
        delta = (PHASE_IDX[obs] - PHASE_IDX[state]) % len(PHASE_ORDER)
        if delta == 0 or delta > max_advance:
            out[i] = state; cand = state; cand_since = None; continue
        if obs != cand or cand_since is None:
            cand = obs; cand_since = t[i]; out[i] = state; continue
        if t[i] - cand_since >= dwell:
            state = obs; cand_since = None
        out[i] = state
    return out


def lheel_rise_onsets(sub, frac=0.05):
    """True heel-strike instants = where L_heel first lifts off its unloaded
    baseline (base + frac*range), before the higher Otsu level + debounce."""
    ts = sub["t"].to_numpy(); v = sub["L_heel"].to_numpy().astype(float)
    base = np.percentile(v, 8); pk = np.percentile(v, 92); rng = max(pk - base, 1.0)
    lvl = base + frac * rng
    b = (v >= lvl).astype(int)
    return ts[np.where((b[1:] == 1) & (b[:-1] == 0))[0] + 1]


def snap_lr_onset(idx_win, ts, rise_on, back=0.35):
    """Keep FSM phase identity but move each LR onset back to the preceding
    L_heel rise-onset (relabel intervening frames -> LR), removing detection
    latency so LR starts at the real heel-strike."""
    out = idx_win.copy()
    lr_on = np.where((out[:-1] != 0) & (out[1:] == 0))[0] + 1
    for i in lr_on:
        cand = rise_on[(rise_on <= ts[i]) & (rise_on >= ts[i] - back)]
        if len(cand):
            j = int(np.searchsorted(ts, cand.max()))
            out[j:i] = 0
    return out


def solve_real_phase(fsr, lo, hi, rheel_factor=1.0):
    """6-phase contralateral 4-bit FSM on the walking window [lo, hi].
    Returns (phase_idx over full fsr grid, thr dict, L heel-strike times)."""
    t = fsr["t"].to_numpy()
    win = (t >= lo) & (t <= hi)
    sub = fsr[win].reset_index(drop=True)
    ts = sub["t"].to_numpy()
    thr = auto_thresholds(sub, 1.0)
    thr["R_heel"] = thr["R_heel"] * rheel_factor
    sw = debounce(apply_threshold_heelrelease(sub, thr, 0.5), ts, 0.005, 0.03)
    ph = fsm_phases(encode_codes(sw, "L"), ts, 0.008)
    idx_win = np.array([PHASE_IDX.get(p, -1) for p in ph], float)
    rise_on = lheel_rise_onsets(sub)
    idx_win = snap_lr_onset(idx_win, ts, rise_on)
    idx = np.full(len(t), -1.0)
    idx[np.where(win)[0]] = idx_win
    return idx, thr, rise_on


# ====================================================== stomp detection / align
def imu_accmag(df):
    return np.sqrt(df["Acc_X(g)"] ** 2 + df["Acc_Y(g)"] ** 2 + df["Acc_Z(g)"] ** 2).to_numpy() - 1.0


def first_cluster(times, gap=0.9):
    if len(times) == 0:
        return np.array([])
    times = np.sort(times); grp = [times[0]]
    for x in times[1:]:
        if x - grp[-1] <= gap:
            grp.append(x)
        else:
            break
    return np.array(grp)


def detect_imu_stomps(tI, acc, fsI, win=5.0):
    m = tI <= win
    pk, _ = find_peaks(np.abs(acc[m]), height=2.5, distance=int(0.2 * fsI))
    return first_cluster(tI[m][pk])


def detect_fsr_stomps(fsr, fsF, win=6.0):
    t = fsr["t"].to_numpy(); m = t <= win
    lsum = (fsr["L_toe"] + fsr["L_heel"]).to_numpy().astype(float)
    d = np.diff(lsum, prepend=lsum[0])
    thr = max(np.percentile(d, 99) * 0.4, np.std(d) * 2.0)
    pk, _ = find_peaks(d[m], height=thr, distance=int(0.15 * fsF))
    return first_cluster(t[m][pk])


def _z(x):
    x = np.asarray(x, float); s = np.std(x)
    return (x - np.mean(x)) / s if s > 0 else x * 0.0


def detect_pof_stomps(t, df, fps, win=5.0, n=3):
    """Whole-foot start-stomp => all 3 POF channels' intensity dip synchronously."""
    sync = -(_z(df[POF_CHANS[0]]) + _z(df[POF_CHANS[1]]) + _z(df[POF_CHANS[2]]))
    pk, _ = find_peaks(sync, height=2.5, distance=int(0.18 * fps))
    early = pk[t[pk] < win]
    return t[early[:n]]


def single_anchor_offset(st_ref, st_src):
    """offset s.t. t_ref ~= t_src + offset, from start-stomp cluster centroids;
    returns (offset, residual_ms_or_None)."""
    if len(st_ref) == 0 or len(st_src) == 0:
        return 0.0, None
    offset = float(np.mean(st_ref) - np.mean(st_src))
    resid = None
    if len(st_ref) == len(st_src) and len(st_ref) >= 2:
        resid = float(np.std((st_ref - st_src) - offset) * 1000.0)
    return offset, resid


# ============================================================== resampling
def resample_linear(tg, t, v):
    return np.interp(tg, t, v, left=np.nan, right=np.nan)


def resample_phase_nearest(tg, tF, phase_idx):
    """Nearest-FSR-frame phase for each grid time (avoids fractional artefacts)."""
    valid = phase_idx >= 0
    if valid.sum() == 0:
        return np.full(len(tg), np.nan)
    tv = tF[valid]; pv = phase_idx[valid]
    j = np.searchsorted(tv, tg)
    j = np.clip(j, 1, len(tv) - 1)
    left = tv[j - 1]; right = tv[j]
    pick = np.where(np.abs(tg - left) <= np.abs(tg - right), j - 1, j)
    out = pv[pick].astype(float)
    out[(tg < tv[0]) | (tg > tv[-1])] = np.nan
    return out


def cycle_ts_quality(tg, phase_idx_grid, min_ts_frames=2, fsr_hz=62.5):
    """Per gait cycle (LR onset -> next LR onset) flag 'under_resolved' if the TS
    segment is <= 1 FSR frame, else 'good'. Returns a per-row string array."""
    q = np.array(["good"] * len(tg), dtype=object)
    pi = phase_idx_grid
    isLR = pi == PHASE_IDX["LR"]
    onsets = np.where(isLR[1:] & ~isLR[:-1])[0] + 1
    if len(onsets) < 2:
        return q
    min_ts_s = min_ts_frames / fsr_hz
    for a, b in zip(onsets[:-1], onsets[1:]):
        seg = slice(a, b)
        ts_mask = pi[seg] == PHASE_IDX["TS"]
        ts_dur = float(np.sum(ts_mask)) / OUT_HZ
        if ts_dur < min_ts_s:
            q[seg] = "under_resolved"
    return q


# ============================================================== file discovery
def _find_one(session_dir, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(session_dir, pat)))
        if hits:
            return hits[0]
    return None


def load_fsr(session_dir):
    p = _find_one(session_dir, ["FSRrec_*.csv", "*FSR*.csv", "*fsr*.csv"])
    if p is None:
        raise FileNotFoundError("no FSR csv (FSRrec_*.csv) in %s" % session_dir)
    fsr = pd.read_csv(p)
    if "timestamp" in fsr.columns:
        fsr["t"] = fsr["timestamp"] - fsr["timestamp"].iloc[0]
    elif "Time(s)" in fsr.columns:
        fsr["t"] = fsr["Time(s)"] - fsr["Time(s)"].iloc[0]
    else:
        raise ValueError("FSR csv missing timestamp/Time(s): %s" % p)
    missing = [c for c in FSR_COLS if c not in fsr.columns]
    if missing:
        raise ValueError("FSR csv missing columns %s in %s" % (missing, p))
    return fsr, p


def load_imu(session_dir, side):
    pats = {"L": ["L_Shank_*.csv", "Left_Shank_*.csv", "*L_Shank*.csv",
                  "*Left_Shank*.csv", "L_shank*.csv"],
            "R": ["R_Shank_*.csv", "Right_Shank_*.csv", "*R_Shank*.csv",
                  "*Right_Shank*.csv", "R_shank*.csv"]}[side]
    # avoid the unaligned/backup copies the pipeline itself may have written
    p = None
    for pat in pats:
        hits = [h for h in sorted(glob.glob(os.path.join(session_dir, pat)))
                if not os.path.basename(h).startswith("_raw_")]
        if hits:
            p = hits[0]
            break
    if p is None:
        return None, None
    df = pd.read_csv(p)
    if "Time(s)" not in df.columns:
        raise ValueError("IMU csv missing 'Time(s)': %s" % p)
    return df, p


# ============================================================== QC figure
def _draw_bands(a, tF, phase_idx, lo, hi, alpha=0.20):
    n = len(tF); i = 0
    while i < n:
        if phase_idx[i] < 0 or tF[i] < lo or tF[i] > hi:
            i += 1; continue
        j = i
        while j + 1 < n and phase_idx[j + 1] == phase_idx[i] and tF[j + 1] <= hi:
            j += 1
        ph = PHASE_ORDER[int(phase_idx[i])]
        a.axvspan(tF[i], tF[min(j + 1, n - 1)], color=PHASE_COLORS[ph], alpha=alpha, lw=0)
        i = j + 1


def qc_figure(out_png, name, fsr, tF, thr, phase_idx, lhs,
              L, tL_aln, dfP, tP_aln, fpsP, lo, hi, crop_lo, crop_hi,
              offset, resid, pof_offset, pof_resid):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, ax = plt.subplots(5, 1, figsize=(15, 13), sharex=True,
                           gridspec_kw={"height_ratios": [1.1, 1.0, 1.0, 1.0, 0.9]})
    # panel 0: FSR raw + Otsu thresholds + heel-strikes
    for c, col in zip(FSR_COLS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
        ax[0].plot(tF, fsr[c], lw=0.8, color=col, label=c)
        ax[0].axhline(thr[c], color=col, ls="--", alpha=0.3)
    for s in lhs:
        ax[0].axvline(s, color="purple", ls="-", alpha=0.4, lw=1.0)
    ax[0].set_ylabel("FSR ADC"); ax[0].legend(ncol=4, fontsize=7, loc="upper right")
    ax[0].set_title("%s  |  FSR raw (dashed=Otsu thr, purple=L heel-strike)   "
                    "align offset=%+.3fs  resid=%s ms"
                    % (name, offset, ("%.1f" % resid) if resid else "n/a"))
    # panel 1/2: IMU acc / gyro (left shank)
    _draw_bands(ax[1], tF, phase_idx, lo, hi)
    for c in IMU_ACC:
        ax[1].plot(tL_aln, L[c], lw=0.8, label=c)
    ax[1].set_ylabel("IMU Acc (g)"); ax[1].legend(ncol=3, fontsize=7, loc="upper right")
    ax[1].set_title("IMU L-Shank raw ACCELERATION")
    _draw_bands(ax[2], tF, phase_idx, lo, hi)
    for c in IMU_GYR:
        ax[2].plot(tL_aln, L[c], lw=0.8, label=c)
    ax[2].set_ylabel("IMU Gyr (rad/s)"); ax[2].legend(ncol=3, fontsize=7, loc="upper right")
    ax[2].set_title("IMU L-Shank raw ANGULAR VELOCITY (Gyr_Y = sagittal swing)")
    # panel 3: POF light intensity, aligned
    _draw_bands(ax[3], tF, phase_idx, lo, hi)
    if tP_aln is not None:
        for c in POF_CHANS:
            ax[3].plot(tP_aln, dfP[c], lw=0.9, color=POF_COLORS[c], label=c)
        heel = dfP[POF_CHANS[0]].to_numpy()
        vmin, _ = find_peaks(-heel, distance=int(0.40 * (fpsP or 120)))
        tmin = tP_aln[vmin]
        for s in lhs:
            if s < lo or s > hi:
                continue
            ax[3].axvline(s, color="purple", ls="-", alpha=0.45, lw=1.0)
            if len(tmin):
                j = int(np.argmin(np.abs(tmin - s)))
                if abs(tmin[j] - s) < 0.40:
                    ax[3].scatter([tmin[j]], [heel[vmin[j]]], color="purple",
                                  zorder=6, s=28, marker="v")
        ax[3].legend(ncol=3, fontsize=7, loc="upper right")
        ax[3].set_title("POF raw light intensity (lower = more pressure)   "
                        "align offset=%+.3fs  resid=%s ms  [v=POF heel trough]"
                        % (pof_offset, ("%.1f" % pof_resid) if pof_resid else "n/a"))
    else:
        ax[3].set_title("POF: no CSV/video found")
    ax[3].set_ylabel("POF intensity")
    # panel 4: staircase phase
    ystep = phase_idx.copy(); ystep[ystep < 0] = np.nan
    _draw_bands(ax[4], tF, phase_idx, lo, hi, alpha=0.25)
    ax[4].step(tF, ystep, where="post", color="k", lw=1.8)
    ax[4].set_yticks(range(6)); ax[4].set_yticklabels(PHASE_ORDER); ax[4].set_ylim(-0.5, 5.5)
    ax[4].set_ylabel("FSR gait phase"); ax[4].grid(axis="y", alpha=0.3)
    ax[4].set_title("FSR-solved gait phase (LR->MST->TS->PSW->ISW->MTSW)")
    ax[4].set_xlabel("time (s, aligned FSR clock)")
    ax[4].set_xlim(crop_lo - 0.15, crop_hi + 0.15)
    leg = [Patch(facecolor=PHASE_COLORS[p], alpha=0.5, label=p) for p in PHASE_ORDER]
    fig.legend(handles=leg, loc="lower center", ncol=6, fontsize=9, frameon=False)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(out_png, dpi=95); plt.close()


# ============================================================== main entry
def process_session(session_dir, out_dir, name=None, rheel_factor=1.0,
                    crop=True, pof_csv=None, video=None, roi_store=None,
                    write_fig=True):
    """Process one raw session folder -> out_dir/merged.csv (+ timeseries.png).

    out_dir is the per-session output folder (e.g. SESSIONS_DIR/<session_id>).
    Returns a QC summary dict.
    """
    from pof_ingest import get_pof  # local import keeps cv2 optional

    name = name or os.path.basename(os.path.normpath(session_dir))
    os.makedirs(out_dir, exist_ok=True)

    fsr, fsr_path = load_fsr(session_dir)
    L, lpath = load_imu(session_dir, "L")
    if L is None:
        raise FileNotFoundError("no left-shank IMU (L_Shank_*.csv) in %s" % session_dir)
    R, rpath = load_imu(session_dir, "R")

    tF = fsr["t"].to_numpy(); fsF = 1.0 / np.median(np.diff(tF))
    tL = L["Time(s)"].to_numpy(); fsL = 1.0 / np.median(np.diff(tL))
    accL = imu_accmag(L)

    # ---- single-anchor clock alignment from start stomps ----
    st_fsr = detect_fsr_stomps(fsr, fsF)
    st_L = detect_imu_stomps(tL, accL, fsL)
    offset, resid = single_anchor_offset(st_fsr, st_L)  # t_fsr ~= t_L + offset
    tL_aln = tL + offset

    offR = offset; tR_aln = None
    if R is not None:
        tR = R["Time(s)"].to_numpy(); fsR = 1.0 / np.median(np.diff(tR))
        st_R = detect_imu_stomps(tR, imu_accmag(R), fsR)
        oR, _ = single_anchor_offset(st_fsr, st_R)
        offR = oR if len(st_R) else offset
        tR_aln = tR + offR

    # ---- walking window: after stomps .. last strong gyro activity ----
    gy = np.sqrt(L["Gyr_X(rad/s)"] ** 2 + L["Gyr_Y(rad/s)"] ** 2 + L["Gyr_Z(rad/s)"] ** 2).to_numpy()
    stomp_end = (float(np.max(st_L)) + offset + 0.4) if len(st_L) else tF[0]
    active = gy > 0.5
    last_active = tL_aln[active][-1] if active.any() else tF[-1]
    walk_lo, walk_hi = stomp_end, last_active + 0.2

    # ---- FSR 6-phase ----
    phase_idx, thr, lhs = solve_real_phase(fsr, walk_lo, walk_hi, rheel_factor)

    # ---- POF ingest + align (validation-only) ----
    tP, dfP, fpsP = get_pof(session_dir, name, pof_csv=pof_csv, video=video,
                            roi_store=roi_store)
    pof_offset = None; pof_resid = None; tP_aln = None
    if tP is not None:
        st_pof = detect_pof_stomps(tP, dfP, fpsP, n=len(st_fsr) if len(st_fsr) else 3)
        pof_offset, pof_resid = single_anchor_offset(st_fsr, st_pof)
        tP_aln = tP + pof_offset

    # ---- crop to clean gait-cycle span ----
    wsel0 = (tF >= walk_lo) & (tF <= walk_hi) & (phase_idx >= 0)
    if crop and wsel0.sum() > 2:
        tw = tF[wsel0]; pw = phase_idx[wsel0]
        chg = np.where(pw[1:] != pw[:-1])[0]
        last_trans = tw[chg[-1] + 1] if len(chg) else tw[-1]
        crop_lo = max(walk_lo, tw[0] - 0.20)
        crop_hi = min(walk_hi, last_trans + 0.40)
    else:
        crop_lo, crop_hi = walk_lo, walk_hi

    # ---- resample everything to a uniform OUT_HZ grid over the crop window ----
    n = max(2, int(round((crop_hi - crop_lo) * OUT_HZ)) + 1)
    tg = crop_lo + np.arange(n) / OUT_HZ
    pi_grid = resample_phase_nearest(tg, tF, phase_idx)
    pi_int = np.where(np.isfinite(pi_grid), pi_grid, -1).astype(int)

    # Canonical merged.csv schema (matches the existing per-session files that the
    # recognition dataset loader reads): time_s, POF(3), L-IMU(6), R-IMU(6),
    # FSR raw(4), phase_idx, phase_name. POF / R-IMU are emitted as NaN when the
    # session has no such source, so the column layout stays identical everywhere.
    nan = np.full(len(tg), np.nan)
    merged = {"time_s": tg}
    for c in POF_CHANS:
        merged[POF_OUT[c]] = resample_linear(tg, tP_aln, dfP[c].to_numpy()) if tP_aln is not None else nan.copy()
    for src, dst in zip(IMU_ACC + IMU_GYR, L_OUT_COLS):
        merged[dst] = resample_linear(tg, tL_aln, L[src].to_numpy())
    for src, dst in zip(IMU_ACC + IMU_GYR, R_OUT_COLS):
        merged[dst] = resample_linear(tg, tR_aln, R[src].to_numpy()) if (R is not None and tR_aln is not None) else nan.copy()
    for src, dst in zip(FSR_COLS, FSR_OUT_COLS):
        merged[dst] = resample_linear(tg, tF, fsr[src].to_numpy())
    merged["phase_idx"] = pi_int
    merged["phase_name"] = [PHASE_ORDER[p] if p >= 0 else "" for p in pi_int]
    # extra (non-breaking) trailing column: per-cycle TS resolution flag
    merged["ts_quality"] = cycle_ts_quality(tg, pi_int, fsr_hz=fsF)

    csv_path = os.path.join(out_dir, "merged.csv")
    pd.DataFrame(merged).to_csv(csv_path, index=False)

    fig_path = os.path.join(out_dir, "timeseries.png")
    if write_fig:
        qc_figure(fig_path, name, fsr, tF, thr, phase_idx, lhs,
                  L, tL_aln, dfP, tP_aln, fpsP, walk_lo, walk_hi, crop_lo, crop_hi,
                  offset, resid, pof_offset, pof_resid)

    nstride = int(max(0, len(lhs) - 1))
    counts = {p: int(np.sum(pi_int == PHASE_IDX[p])) for p in PHASE_ORDER}
    return dict(session=name, out=out_dir, merged=csv_path,
                fig=(fig_path if write_fig else None),
                fsF=round(fsF, 1), fsL=round(fsL, 1),
                n_stomp_fsr=len(st_fsr), n_stomp_imu=len(st_L),
                offset_s=round(offset, 3), resid_ms=(round(resid, 1) if resid else None),
                pof_offset_s=(round(pof_offset, 3) if pof_offset is not None else None),
                pof_resid_ms=(round(pof_resid, 1) if pof_resid else None),
                has_R=R is not None, has_POF=tP_aln is not None,
                walk_lo=round(walk_lo, 2), walk_hi=round(walk_hi, 2),
                crop_lo=round(crop_lo, 2), crop_hi=round(crop_hi, 2),
                n_strides=nstride, n_rows=n, phase_counts=counts)
