# -*- coding: utf-8 -*-
"""POF light-intensity ingest for the gait pipeline.

Two input forms are supported (the pipeline picks automatically):
  1. an already-extracted POF intensity CSV (Time_s + Sensor_1_Heel /
     Sensor_2_5th_Meta / Sensor_3_Big_Toe) -> fully automatic;
  2. the raw phone video -> extract the 3 fibre-endface light spots.  The 3 ROI
     boxes are selected once (cv2.selectROI) and PERSISTED to a JSON store so all
     later runs of the same fixed-camera rig reuse them with no prompt.

``get_pof`` returns (t, df, fps) or (None, None, None) if no POF source is found.
``cv2`` is imported lazily so the CSV path works on machines without OpenCV.
"""
import os
import re
import glob
import json

import numpy as np
import pandas as pd

CHANNEL_NAMES = ["Sensor_1_Heel", "Sensor_2_5th_Meta", "Sensor_3_Big_Toe"]


def _project_root(start):
    r = os.path.dirname(os.path.abspath(start))
    while r != os.path.dirname(r) and not os.path.isfile(os.path.join(r, "config.py")):
        r = os.path.dirname(r)
    return r


def _is_pof_csv(path):
    try:
        cols = pd.read_csv(path, nrows=1).columns
    except Exception:
        return False
    return ("Time_s" in cols) and all(c in cols for c in CHANNEL_NAMES)


def _load_pof_csv(path):
    df = pd.read_csv(path)
    t = df["Time_s"].to_numpy()
    fps = 1.0 / np.median(np.diff(t))
    return t, df, float(fps)


_TS_RE = re.compile(r"(\d{8})[_-]?(\d{6})")


def _parse_ts(text):
    """Return YYYYMMDDHHMMSS int parsed from a name, or None."""
    m = _TS_RE.search(str(text))
    return int(m.group(1) + m.group(2)) if m else None


def _rank_pof_pool(files, name, max_gap_s=600):
    """Rank a pool of POF csvs for a session.

    A session folder and its POF video usually share only the date token, so a
    plain token match is ambiguous.  When both names carry a YYYYMMDD_HHMMSS
    stamp we match by recording time: the POF clip is the one started closest to
    (and normally a little after) the session, within ``max_gap_s``.  Falls back
    to shared non-date filename tokens, then alphabetical.
    """
    sess_ts = _parse_ts(name)

    def proximity(p):
        pts = _parse_ts(os.path.basename(p))
        if sess_ts is None or pts is None:
            return None
        # crude seconds gap using the HHMMSS tail (same-day recordings)
        ss = sess_ts % 1000000
        ps = pts % 1000000
        gs = (ps // 10000) * 3600 + (ps // 100 % 100) * 60 + ps % 100
        gss = (ss // 10000) * 3600 + (ss // 100 % 100) * 60 + ss % 100
        return gs - gss  # >0 => POF started after session

    toks = [s for s in str(name).replace("_", " ").split()
            if s and not s.isdigit() or (s.isdigit() and len(s) not in (6, 8))]

    def key(p):
        d = proximity(p)
        if d is not None and abs(d) <= max_gap_s:
            # prefer the closest clip that starts at/after the session start
            return (0, 0 if d >= 0 else 1, abs(d))
        shared = sum(tk in os.path.basename(p) for tk in toks)
        return (1, -shared, os.path.basename(p))

    return sorted(files, key=key)


def _find_csv(session_dir, name, pof_raw):
    """Look for a POF intensity CSV: explicit/session-local first, then POF_RAW
    matched by recording timestamp (see _rank_pof_pool)."""
    cands = []
    if session_dir:
        cands += sorted(glob.glob(os.path.join(session_dir, "*.csv")))
    if pof_raw and os.path.isdir(pof_raw):
        cands += _rank_pof_pool(sorted(glob.glob(os.path.join(pof_raw, "*.csv"))),
                                name)
    for p in cands:
        if _is_pof_csv(p):
            return p
    return None


def _load_roi_store(store_path):
    if store_path and os.path.isfile(store_path):
        try:
            with open(store_path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_roi_store(store_path, store):
    if not store_path:
        return
    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    with open(store_path, "w") as f:
        json.dump(store, f, indent=2)


def _select_rois(first_frame, base_name):
    import cv2
    rois = []
    canvas = first_frame.copy()
    for nm in CHANNEL_NAMES:
        c = canvas.copy()
        cv2.putText(c, "Select: %s" % nm, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        r = cv2.selectROI("Select ROIs for %s" % base_name, c, False, True)
        if r[2] > 0 and r[3] > 0:
            rois.append([int(r[0]), int(r[1]), int(r[2]), int(r[3])])
            cv2.rectangle(canvas, (int(r[0]), int(r[1])),
                          (int(r[0]) + int(r[2]), int(r[1]) + int(r[3])), (0, 255, 0), 2)
        else:
            rois.append(None)
    cv2.destroyWindow("Select ROIs for %s" % base_name)
    return rois


def _extract_video(video_path, rois):
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video %s" % video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 120.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        row = {"Frame": i, "Time_s": round(i / fps, 4)}
        for ch, roi in zip(CHANNEL_NAMES, rois):
            if roi is not None:
                x, y, w, h = roi
                row[ch] = round(float(np.mean(gray[y:y + h, x:x + w])), 4)
            else:
                row[ch] = np.nan
        rows.append(row)
    cap.release()
    return pd.DataFrame(rows), float(fps)


def get_pof(session_dir, name, pof_csv=None, video=None, roi_store=None,
            pof_raw=None, video_raw=None, save_csv=True):
    """Return (t, df, fps) for the session's POF light intensity, or (None,)*3.

    Resolution order:
      1. explicit pof_csv;
      2. a POF csv found in the session dir / POF_RAW (matched by name);
      3. extract from explicit `video` or a video found in the session dir /
         VIDEO_RAW, reusing saved ROI boxes from `roi_store` (JSON) when present.
    """
    # resolve project paths from config when not supplied
    if pof_raw is None or video_raw is None or roi_store is None:
        try:
            root = _project_root(__file__)
            import sys
            if root not in sys.path:
                sys.path.insert(0, root)
            import config as cfg
            pof_raw = pof_raw or cfg.POF_RAW
            video_raw = video_raw or cfg.VIDEO_RAW
            roi_store = roi_store or os.path.join(cfg.POF_RAW, "pof_roi_store.json")
        except Exception:
            pass

    # 1 / 2: CSV path
    if pof_csv and _is_pof_csv(pof_csv):
        return _load_pof_csv(pof_csv)
    found = _find_csv(session_dir, name, pof_raw)
    if found:
        return _load_pof_csv(found)

    # 3: video path (needs cv2)
    vid = video
    if vid is None:
        vids = []
        if session_dir:
            for ext in ("*.mp4", "*.avi", "*.mov"):
                vids += sorted(glob.glob(os.path.join(session_dir, ext)))
        if not vids and video_raw and os.path.isdir(video_raw):
            toks = [s for s in str(name).replace("_", " ").split() if s]
            allv = sorted(glob.glob(os.path.join(video_raw, "*.mp4")))
            allv = sorted(allv, key=lambda p: -sum(tk in os.path.basename(p) for tk in toks))
            vids = allv
        vid = vids[0] if vids else None
    if vid is None:
        return None, None, None

    store = _load_roi_store(roi_store)
    rois = store.get("default")
    if rois is None:
        import cv2
        cap = cv2.VideoCapture(vid)
        ret, first = cap.read(); cap.release()
        if not ret:
            raise RuntimeError("cannot read first frame of %s" % vid)
        rois = _select_rois(first, os.path.basename(vid))
        store["default"] = rois
        _save_roi_store(roi_store, store)

    df, fps = _extract_video(vid, rois)
    if save_csv and pof_raw:
        os.makedirs(pof_raw, exist_ok=True)
        outp = os.path.join(pof_raw, os.path.splitext(os.path.basename(vid))[0] + ".csv")
        if not os.path.isfile(outp):
            df.to_csv(outp, index=False)
    t = df["Time_s"].to_numpy()
    return t, df, fps
