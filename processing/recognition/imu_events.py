# -*- coding: utf-8 -*-
"""IMU as a gait-EVENT detector (not a fusion modality).

Repositions the shank IMU to the job it is physically good at: timing heel-strike
(HS) and toe-off (TO) from the sagittal shank angular velocity, independently of
FSR/POF.  We then quantify agreement with the FSR gold standard:
  HS  == onset of LR   (phase transition ->0)
  TO  == onset of ISW  (phase transition ->4)
Outputs timing-error stats (ms) + a demo trace figure + an error-distribution
figure.  Left leg only (the 6-phase FSM is the left-leg contralateral code, so
L_Shank is the matching sensor).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

# resolve project paths from the central config (repo root holds config.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config  # noqa: E402

DATA = os.environ.get("STAGE_DIR", config.STAGE_DIR)  # data/_stage_crop
OUT = os.path.join(config.FIGURES_DIR, "recognition", "imu_events")
os.makedirs(OUT, exist_ok=True)
L_GYR = ["L_Gyr_X", "L_Gyr_Y", "L_Gyr_Z"]
TOL_F1 = 0.15                                   # +-window (s) counted as a hit for F1
DEMO = "07_walk10"                              # trace figure session
GOLD = "fsr"                                    # "fsr" (raw edges) or "phase"
EXCLUDE = {"04_walk6", "13_walk16", "14_walk17"}  # IMU<->FSR alignment residual >85ms
R1_MIN = 0.35                                   # min score to accept HS jerk peak
R1_MIN_TO = 0.20                                # lower gate for the weaker TO push-off peak
R2_WIDTH = 0.28                                 # timing membership width (fraction of stride)


def lowpass(x, fs, fc=6.0, order=4):
    b, a = butter(order, fc / (fs / 2.0), btype="low")
    return filtfilt(b, a, x)


def _edges(x, t, rising):
    """Sub-sample threshold-crossing times of a contact channel (rising/falling).

    Threshold at base + 0.3*range (same rule as the pipeline FSM), with a small
    dead-band so noise near the threshold does not spawn duplicate edges.
    """
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    th = lo + 0.30 * (hi - lo)
    c = x > th
    if rising:
        idx = np.where(~c[:-1] & c[1:])[0]
    else:
        idx = np.where(c[:-1] & ~c[1:])[0]
    out = []
    for i in idx:
        x0, x1 = x[i], x[i + 1]
        frac = 0.0 if x1 == x0 else (th - x0) / (x1 - x0)
        out.append(t[i] + frac * (t[i + 1] - t[i]))
    out = np.asarray(out)
    if len(out):                                 # drop edges < 0.25 s apart
        keep = np.concatenate([[True], np.diff(out) > 0.25])
        out = out[keep]
    return out


def gold_events(df):
    """Gold HS/TO from the phase index (->LR / ->ISW transitions)."""
    p = df["phase_idx"].values.astype(int)
    t = df["time_s"].values
    trans = np.where(np.diff(p) != 0)[0] + 1     # first index of each new phase
    hs = [t[i] for i in trans if p[i] == 0]
    to = [t[i] for i in trans if p[i] == 4]
    return np.asarray(hs), np.asarray(to)


def gold_events_fsr(df):
    """Gold HS/TO from *raw* FSR edges (same physical quantity family as the
    IMU landmarks, so timing is more comparable than the FSM phase index):
      HS = left heel contact  = FSR_L_heel rising edge
      TO = left toe   release = FSR_L_toe  falling edge
    """
    t = df["time_s"].values
    hs = _edges(df["FSR_L_heel"].values.astype(float), t, rising=True)
    to = _edges(df["FSR_L_toe"].values.astype(float), t, rising=False)
    return hs, to


def pick_sagittal(df, fs):
    """Max-variance gyro axis, oriented so mid-swing is a big NEGATIVE trough."""
    stds = {c: np.nanstd(df[c].values) for c in L_GYR}
    ax = max(stds, key=stds.get)
    g = lowpass(df[ax].values.astype(float), fs)
    if abs(np.nanmax(g)) > abs(np.nanmin(g)):    # make the tallest excursion -ve
        g = -g
    return ax, g


def _zero_cross(g, t, rising):
    """Sub-sample-interpolated zero-crossing times (rising or falling)."""
    s = np.signbit(g)
    if rising:                                   # - -> +
        idx = np.where(s[:-1] & ~s[1:])[0]
    else:                                        # + -> -
        idx = np.where(~s[:-1] & s[1:])[0]
    out = []
    for i in idx:
        g0, g1 = g[i], g[i + 1]
        frac = 0.0 if g1 == g0 else -g0 / (g1 - g0)
        out.append(t[i] + frac * (t[i + 1] - t[i]))
    return np.asarray(out)


def jerk_signal(df, fs):
    """Smoothed |jerk| envelope of gravity-removed shank acceleration.

    Following Zhou et al. (Sensors 2016, 16:1634): heel-strike and toe-off both
    produce sharp acceleration transients, which the jerk (da/dt) sharpens into
    clean, well-localised peaks -- far more precise landmarks than gyro
    reversal peaks / zero-crossings.
    """
    a = np.sqrt(sum(df[f"L_Acc_{c}"].values.astype(float) ** 2 for c in "XYZ"))
    a = a - lowpass(a, fs, fc=3.0)               # remove gravity / slow trend
    j = np.gradient(a, 1.0 / fs)                 # jerk = da/dt
    return lowpass(np.abs(j), fs, fc=12.0)       # smoothed |jerk| envelope


def estimate_stride(g, fs):
    """Stride period = lag of the FIRST autocorrelation peak of the sagittal
    gyro (the fundamental gait period; robust to secondary within-cycle dips
    and to harmonics that trap a global-argmax search).  Clamped to a
    physiological range so a noisy/short session cannot corrupt the anchor.
    """
    x = g - np.mean(g)
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    if ac[0] == 0:
        return 1.1
    ac = ac / ac[0]
    pk, _ = find_peaks(ac, height=0.15, distance=int(0.4 * fs))
    pk = pk[(pk >= int(0.6 * fs)) & (pk <= int(1.8 * fs))]
    stride = pk[0] / fs if len(pk) else 1.1
    return float(np.clip(stride, 0.8, 1.6))


def detect_events(g, jerk, t, fs):
    """Per-cycle HS/TO detection: gyro-trough anchor + hybrid landmarks.

    * mid-swing = prominent negative gyro trough -> robust one-per-cycle anchor;
      trough-to-trough interval gives the stride duration used by the heuristic.
    * HS = jerk-envelope peak *after* the trough, scored by peak heuristics
      (Zhou 2016): r1 = amplitude membership (peak height / session median),
      r2 = timing membership (Gaussian on offset-from-anchor vs expected).
      Heel contact is a sharp impact -> clean, well-localised jerk peak.
    * TO = gyro *reversal* peak just before the trough.  Toe-off does NOT
      produce a clean jerk peak on the shank (the trace is dominated by the
      heel-strike impact), but the sagittal gyro reverses direction at push-off
      -> a robust positive local maximum preceding mid-swing.  Same r1/r2
      heuristic on the gyro-peak amplitude/timing.
    """
    sd = np.nanstd(g)
    stride = estimate_stride(g, fs)
    # one trough per gait cycle: enforce >=0.7*stride separation on the anchor
    troughs, _ = find_peaks(-g, prominence=0.6 * sd,
                            distance=max(int(0.7 * stride * fs), int(0.4 * fs)))
    jp, _ = find_peaks(jerk, prominence=0.15 * np.nanstd(jerk),
                       distance=int(0.12 * fs))
    jt, ja = t[jp], jerk[jp]
    med = np.median(ja) if len(ja) else 1.0

    # gyro reversal peaks (positive maxima of the sagittal gyro) -> TO candidates
    gp, _ = find_peaks(g, prominence=0.2 * sd, distance=int(0.15 * fs))
    gtt, gaa = t[gp], g[gp]
    gmed = np.median(gaa) if len(gaa) else 1.0

    def _pick(ct, ca, cmed, lo, hi, tp, exp_dt, min_score):
        m = (ct > lo) & (ct <= hi)
        if not m.any():
            return np.nan
        ct, ca = ct[m], ca[m]
        r1 = np.clip(ca / (cmed + 1e-9), 0, 1.5)            # amplitude membership
        r2 = np.exp(-(((ct - tp) - exp_dt) / (R2_WIDTH * stride)) ** 2)  # timing
        score = r1 * r2
        return ct[int(np.argmax(score))] if score.max() >= min_score else np.nan

    # timing rel. to mid-swing gyro trough (~75% GC): HS ~+0.25 stride (impact
    # jerk), TO ~-0.20 stride (push-off gyro reversal, just before mid-swing).
    cyc = []
    for p in troughs:
        tp = t[p]
        cyc.append(dict(
            trough=tp,
            hs=_pick(jt, ja, med, tp, tp + 0.6 * stride, tp, +0.25 * stride, R1_MIN),
            to=_pick(gtt, gaa, gmed, tp - 0.6 * stride, tp, tp, -0.20 * stride, R1_MIN_TO)))
    return cyc, stride


def match_events(det, gold, tol):
    """Global greedy nearest-neighbour matching (standard gait-event metric,
    as in Zhou 2016): each gold event is paired with its closest not-yet-used
    detection within +-tol.  Returns (tp, fp, fn, signed_errors[s]).
      TP = paired detection,  FP = detection with no gold partner,
      FN = gold event with no detection partner.
    """
    det = np.sort(np.asarray([x for x in det if not np.isnan(x)], float))
    gold = np.sort(np.asarray(gold, float))
    used = np.zeros(len(det), bool)
    tp, errs = 0, []
    for gt in gold:
        if not len(det):
            break
        d = np.abs(det - gt)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            tp += 1
            errs.append(det[j] - gt)
    return tp, int((~used).sum()), len(gold) - tp, errs


sessions = sorted(d for d in os.listdir(DATA)
                  if os.path.isdir(os.path.join(DATA, d)) and d[:2].isdigit())
HS_err, TO_err = [], []           # raw signed errors (s), matched within TOL_F1
HS_deb, TO_deb = [], []           # per-session de-biased errors (ms)
# F1 bookkeeping: TP = detection within +-TOL_F1 of its cycle gold; FP = detection
# with no gold in window; FN = cycle gold with no (in-window) detection.
cnt = dict(hs_tp=0, hs_fp=0, hs_fn=0, to_tp=0, to_fp=0, to_fn=0,
           hs_gold=0, to_gold=0)
demo = None
per_sess = []
sess_res = []                     # (session, median HS err ms, median TO err ms)


def f1_of(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f

for s in sessions:
    if s in EXCLUDE:
        continue
    fp = os.path.join(DATA, s, "merged.csv")
    if not os.path.exists(fp):
        continue
    df = pd.read_csv(fp)
    if df[L_GYR].isna().any().any():             # left sensor missing -> skip
        per_sess.append((s, "no L-IMU", "", ""))
        continue
    fs = 1.0 / np.median(np.diff(df["time_s"].values))
    ghs, gto = gold_events_fsr(df) if GOLD == "fsr" else gold_events(df)
    ax, g = pick_sagittal(df, fs)
    jerk = jerk_signal(df, fs)
    cyc, stride = detect_events(g, jerk, df["time_s"].values, fs)
    dhs_all = [c["hs"] for c in cyc if not np.isnan(c["hs"])]
    dto_all = [c["to"] for c in cyc if not np.isnan(c["to"])]
    # global greedy matching detections <-> FSR gold (Zhou 2016 metric)
    hs_tp, hs_fp, hs_fn, ehs_s = match_events(dhs_all, ghs, TOL_F1)
    to_tp, to_fp, to_fn, eto_s = match_events(dto_all, gto, TOL_F1)
    for k, v in dict(hs_tp=hs_tp, hs_fp=hs_fp, hs_fn=hs_fn,
                     to_tp=to_tp, to_fp=to_fp, to_fn=to_fn,
                     hs_gold=len(ghs), to_gold=len(gto)).items():
        cnt[k] += v
    HS_err.extend(ehs_s); TO_err.extend(eto_s)
    # per-session median error = residual IMU<->FSR alignment offset (same physical event)
    sess_res.append((s,
                     np.median(ehs_s) * 1000 if ehs_s else np.nan,
                     np.median(eto_s) * 1000 if eto_s else np.nan))
    if ehs_s:
        HS_deb.extend((np.array(ehs_s) - np.median(ehs_s)).tolist())
    if eto_s:
        TO_deb.extend((np.array(eto_s) - np.median(eto_s)).tolist())
    ms = lambda e: (np.mean(e) * 1000, np.std(e) * 1000) if e else (0, 0)
    hm, hsd = ms(ehs_s); tm, tsd = ms(eto_s)
    _, _, hf1 = f1_of(hs_tp, hs_fp, hs_fn)
    _, _, tf1 = f1_of(to_tp, to_fp, to_fn)
    per_sess.append((s,
                     f"HS tp{hs_tp} fp{hs_fp}/{len(ghs)}g ({hm:+.0f}+-{hsd:.0f}ms F1={hf1:.2f})",
                     f"TO tp{to_tp} fp{to_fp}/{len(gto)}g ({tm:+.0f}+-{tsd:.0f}ms F1={tf1:.2f})",
                     f"str={stride:.2f}s"))
    if s == DEMO:
        demo = dict(t=df["time_s"].values, g=g, jerk=jerk, ax=ax, ghs=ghs, gto=gto,
                    dhs=np.array(dhs_all), dto=np.array(dto_all))

HS_err = np.asarray(HS_err) * 1000.0             # ms
TO_err = np.asarray(TO_err) * 1000.0
HS_deb = np.asarray(HS_deb) * 1000.0
TO_deb = np.asarray(TO_deb) * 1000.0

print(f"==== gold source: {GOLD} | per-session detected/gold (mean+-SD) ====")
for r in per_sess:
    print(f"  {r[0]:10s}  {r[1]:40s} {r[2]:40s} {r[3]}")


def stats(e, deb, tp, fp, fn, gold, name):
    p, r, f = f1_of(tp, fp, fn)
    print(f"\n{name}: {tp} TP / {fp} FP / {fn} FN of {gold} gold  "
          f"(P={p:.3f} R={r:.3f} F1={f:.3f}, +-{int(TOL_F1*1000)}ms)")
    if len(e):
        print(f"   raw       bias={e.mean():+.1f} ms  SD={e.std():.1f} ms  "
              f"MAE={np.abs(e).mean():.1f} ms  median={np.median(e):+.1f} ms")
        print(f"   per-sess de-biased: SD={deb.std():.1f} ms  "
              f"|err|<50ms {100*np.mean(np.abs(deb)<50):.0f}%  "
              f"|err|<30ms {100*np.mean(np.abs(deb)<30):.0f}%")


stats(HS_err, HS_deb, cnt["hs_tp"], cnt["hs_fp"], cnt["hs_fn"],
      cnt["hs_gold"], "HS (heel strike / LR onset)")
stats(TO_err, TO_deb, cnt["to_tp"], cnt["to_fp"], cnt["to_fn"],
      cnt["to_gold"], "TO (toe off / ISW onset)")

print("\n==== per-session alignment residual (median IMU-FSR err, ms) ====")
for s, h, t2 in sess_res:
    print(f"  {s:<12} HS {h:+7.0f}   TO {t2:+7.0f}")
hr = np.array([h for _, h, _ in sess_res if not np.isnan(h)])
print(f"  --> HS residual spread: {hr.min():+.0f}..{hr.max():+.0f} ms  "
      f"(SD across sessions {hr.std():.0f} ms)")

# ---- figures ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fig 1: demo trace -- Zhou 2016 Fig.8 style. IMU detections = markers on the
# jerk envelope (HS = triangle, TO = star); FSR gold = vertical lines.
if demo is not None:
    t = demo["t"]
    j = demo["jerk"]
    m = (t >= t[0] + 3) & (t <= t[0] + 11)       # 8 s window
    lo, hi = t[m][0], t[m][-1]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t[m], j[m], color="0.35", lw=1.3, label="L-shank |jerk| envelope")

    def vlines(times, c, lab):
        first = True
        for x in times:
            if lo <= x <= hi:
                ax.axvline(x, color=c, ls="-", lw=1.3, alpha=0.55,
                           label=lab if first else None)
                first = False

    def markers(times, c, mk, lab):
        xs = [x for x in times if lo <= x <= hi]
        if not xs:
            return
        ys = np.interp(xs, t, j)
        ax.scatter(xs, ys, s=90, marker=mk, color=c, edgecolor="k",
                   linewidth=0.6, zorder=5, label=lab)

    vlines(demo["ghs"], "tab:green", "HS gold (FSR heel)")
    vlines(demo["gto"], "tab:red", "TO gold (FSR toe)")
    markers(demo["dhs"], "tab:green", "^", "HS IMU (jerk peak)")
    markers(demo["dto"], "tab:red", "*", "TO IMU (gyro reversal, coarse)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("|jerk|  (m/s^3, a.u.)")
    ax.set_title("IMU HS (jerk, precise) vs coarse TO (gyro) against FSR gold  [Zhou-2016 peak heuristics]")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "demo_trace.png"), dpi=130)
    print("\nsaved ->", os.path.join(OUT, "demo_trace.png"))

# Fig 2: error distributions
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for a, e, name, c in [(axs[0], HS_err, "HS (heel strike)", "tab:green"),
                      (axs[1], TO_err, "TO (toe off)", "tab:red")]:
    if len(e):
        a.hist(e, bins=25, color=c, alpha=0.75, edgecolor="w")
        a.axvline(e.mean(), color="k", ls="--", lw=1.2,
                  label=f"mean {e.mean():+.0f} ms\nSD {e.std():.0f} ms\nMAE {np.abs(e).mean():.0f} ms")
        a.axvline(0, color="0.4", lw=1)
        a.legend(fontsize=9)
    a.set_title(f"{name}: IMU - gold timing error")
    a.set_xlabel("error (ms)   (+ = IMU late)"); a.set_ylabel("count")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "error_hist.png"), dpi=130)
print("saved ->", os.path.join(OUT, "error_hist.png"))

# Fig 3: per-session alignment residual (median HS/TO error = IMU<->FSR offset)
names = [s for s, _, _ in sess_res]
hres = [h for _, h, _ in sess_res]
tres = [t2 for _, _, t2 in sess_res]
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(x - 0.2, hres, 0.4, color="tab:green", label="HS (acc impact vs FSR heel)")
ax.bar(x + 0.2, tres, 0.4, color="tab:red", label="TO (gyro peak vs FSR toe)")
ax.axhline(0, color="0.3", lw=1)
ax.axhspan(-50, 50, color="0.85", zorder=0, label="+-50 ms")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("median IMU - FSR error (ms)")
ax.set_title("Per-session IMU<->FSR alignment residual (from shared HS/TO physical events)")
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "align_residual.png"), dpi=130)
print("saved ->", os.path.join(OUT, "align_residual.png"))
