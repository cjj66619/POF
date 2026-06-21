# -*- coding: utf-8 -*-
"""Robust, human-friendly management layer around the gait pipeline.

Goal: drop raw recordings into ``data/raw/sessions/`` and one command turns the
*new, usable* ones into reviewed, ordered, training-ready data — leaving the
final "include in the dataset?" decision to the user.

It adds, on top of ``gait_pipeline.process_session``:
  * discovery + state detection (new / changed / staged / approved / legacy),
    so already-processed recordings are skipped unless their inputs changed;
  * an automatic usability check (missing inputs, right-foot FSR fault =>
    PSW/ISW never appear, too few cycles, poor alignment, no POF) that proposes
    a default include decision but never enforces it;
  * a per-session QC figure plus a single ``REVIEW.html`` gallery to eyeball;
  * a ``manifest.csv`` whose ``include`` column the user edits (or set it via
    the interactive ``review`` command);
  * a ``build`` step that numbers the approved sessions ``NN_<label>`` in
    recording order under ``data/_stage_crop/`` (directly readable by
    ``processing/recognition/dataset.py``).

Layout under STAGE (= ``config.STAGE_DIR`` = ``data/_stage_crop``)::

    _stage_crop/
        manifest.csv              <- the editable control table
        REVIEW.html               <- gallery of every processed session
        01_walk2/  merged.csv timeseries.png   <- approved + ordered (trainable)
        02_walk3/  ...
        _inbox/<session_id>/ merged.csv timeseries.png   <- processed, pending
        _inbox/_rejected/<session_id>/ ...               <- include=no, kept out

``dataset.py`` globs ``_stage_crop/*/merged.csv`` (one level), so the ``_inbox``
sessions (two levels deep) are invisible to training until approved.
"""
import os
import re
import csv
import glob
import json
import shutil
import datetime as _dt

import gait_pipeline as gp

# manifest columns, in order
COLS = ["number", "session_id", "label", "status", "include", "auto_quality",
        "reason", "n_cycles", "n_phases", "phases", "resid_ms", "pof_resid_ms",
        "has_pof", "has_R", "rows", "processed_at", "sig"]

REQUIRED_NOTE = "缺少必需输入"
_TS_RE = re.compile(r"(\d{8})[_-]?(\d{6})")


# --------------------------------------------------------------- small helpers
def _ts_key(session_id):
    """Sort key = recording time (YYYYMMDDHHMMSS) parsed from the folder name."""
    m = _TS_RE.search(session_id)
    return m.group(1) + m.group(2) if m else "99999999999999"


def _label(session_id):
    """Short, filename-safe label: the token after the date_time stamp, else
    the HHMMSS, else the whole id."""
    m = _TS_RE.search(session_id)
    if m:
        tail = session_id[m.end():].strip("_- ")
        lab = tail or m.group(2)
    else:
        lab = session_id
    return re.sub(r"[^A-Za-z0-9]+", "_", lab).strip("_") or "session"


def _input_files(session_dir):
    """The raw files that define a session's signature (FSR + IMU + local POF)."""
    pats = ["FSRrec_*.csv", "*FSR*.csv", "*fsr*.csv",
            "L_Shank_*.csv", "*L_Shank*.csv", "R_Shank_*.csv", "*R_Shank*.csv",
            "*.mp4", "*.avi", "*.mov"]
    seen = set()
    for pat in pats:
        for p in glob.glob(os.path.join(session_dir, pat)):
            seen.add(p)
    # session-local POF intensity csv (any csv that is not the FSR csv)
    for p in glob.glob(os.path.join(session_dir, "*.csv")):
        seen.add(p)
    return sorted(seen)


def _signature(session_dir):
    parts = []
    for p in _input_files(session_dir):
        try:
            st = os.stat(p)
            parts.append("%s:%d:%d" % (os.path.basename(p), st.st_size, int(st.st_mtime)))
        except OSError:
            pass
    return "|".join(parts)


def _has_required(session_dir):
    fsr = gp._find_one(session_dir, ["FSRrec_*.csv", "*FSR*.csv", "*fsr*.csv"])
    imu = None
    for pat in ["L_Shank_*.csv", "Left_Shank_*.csv", "*L_Shank*.csv", "*Left_Shank*.csv"]:
        hits = [h for h in sorted(glob.glob(os.path.join(session_dir, pat)))
                if not os.path.basename(h).startswith("_raw_")]
        if hits:
            imu = hits[0]
            break
    miss = []
    if not fsr:
        miss.append("FSR")
    if imu is None:
        miss.append("L-IMU")
    return miss


# --------------------------------------------------------------- manifest io
def load_manifest(stage_dir):
    path = os.path.join(stage_dir, "manifest.csv")
    rows = {}
    if os.path.isfile(path):
        with open(path, "r", newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows[r.get("session_id", "")] = r
    return rows


def save_manifest(stage_dir, rows):
    os.makedirs(stage_dir, exist_ok=True)
    path = os.path.join(stage_dir, "manifest.csv")
    ordered = sorted(rows.values(),
                     key=lambda r: (r.get("number") or "zz", _ts_key(r["session_id"])))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in ordered:
            w.writerow({c: r.get(c, "") for c in COLS})
    return path


# --------------------------------------------------------------- quality check
_SEV = {"good": 0, "review": 1, "bad": 2}


def _worse(a, b):
    return a if _SEV[a] >= _SEV[b] else b


def assess(summary, resid_max_ms=50.0, min_cycles=2):
    """Map a process_session summary to (auto_quality, reasons, default_include)."""
    c = summary["phase_counts"]
    present = [p for p in gp.PHASE_ORDER if c.get(p, 0) > 0]
    sev = "good"
    reasons = []

    if c.get("PSW", 0) == 0 or c.get("ISW", 0) == 0:
        sev = _worse(sev, "bad")
        reasons.append("缺少 PSW/ISW 相位 → 右脚 FSR 可能失效，无法解出完整步态周期")
    else:
        miss = [p for p in gp.PHASE_ORDER if c.get(p, 0) == 0]
        if miss:
            sev = _worse(sev, "review")
            reasons.append("缺少相位: " + ",".join(miss))

    if summary["n_strides"] < min_cycles:
        sev = _worse(sev, "review")
        reasons.append("仅 %d 个步态周期" % summary["n_strides"])

    resid = summary.get("resid_ms")
    if resid is None:
        sev = _worse(sev, "review")
        reasons.append("FSR/IMU 跺脚未配对 → 对齐未校验")
    elif resid > resid_max_ms:
        sev = _worse(sev, "review")
        reasons.append("FSR/IMU 对齐残差 %.0f ms（>%d）" % (resid, int(resid_max_ms)))

    if not summary.get("has_POF"):
        if sev == "good":
            sev = "review"
        reasons.append("无 POF（仅 IMU+FSR）")
    elif summary.get("pof_resid_ms") is not None and summary["pof_resid_ms"] > resid_max_ms:
        sev = _worse(sev, "review")
        reasons.append("POF 对齐残差 %.0f ms（>%d）" % (summary["pof_resid_ms"], int(resid_max_ms)))

    default_include = {"good": "yes", "review": "", "bad": "no"}[sev]
    return sev, reasons, present, default_include


# --------------------------------------------------------------- discovery
def discover(raw_dir, stage_dir, sessions_dir=None, dirs=None):
    """Return a list of dicts describing every raw session and its state.

    Scans ``raw_dir`` unless an explicit ``dirs`` list of session folders is
    given (then only those are considered)."""
    manifest = load_manifest(stage_dir)
    inbox = os.path.join(stage_dir, "_inbox")
    out = []
    cand = dirs if dirs is not None else sorted(glob.glob(os.path.join(raw_dir, "*")))
    for sd in cand:
        if not os.path.isdir(sd):
            continue
        sid = os.path.basename(sd)
        sig = _signature(sd)
        miss = _has_required(sd)
        prev = manifest.get(sid, {})
        approved_dir = None
        if prev.get("number") and prev.get("label"):
            cand = os.path.join(stage_dir, "%s_%s" % (prev["number"], prev["label"]))
            if os.path.isfile(os.path.join(cand, "merged.csv")):
                approved_dir = cand
        staged = os.path.isfile(os.path.join(inbox, sid, "merged.csv"))
        rejected = os.path.isfile(os.path.join(inbox, "_rejected", sid, "merged.csv"))
        legacy = bool(sessions_dir) and os.path.isfile(
            os.path.join(sessions_dir, sid, "merged.csv"))

        changed = bool(prev) and prev.get("sig", "") != sig
        if miss:
            status = "unusable"
        elif approved_dir and not changed:
            status = "approved"
        elif legacy and not prev:
            status = "legacy"
        elif (staged or rejected) and not changed:
            status = "rejected" if rejected else "staged"
        elif prev and changed:
            status = "changed"
        else:
            status = "new"
        out.append(dict(session_id=sid, dir=sd, sig=sig, missing=miss,
                        status=status, prev=prev))
    return out


# --------------------------------------------------------------- process
def process(raw_dir, stage_dir, sessions_dir=None, only=None, force=False,
            write_fig=True, pof_csv=None, video=None, roi_store=None,
            dirs=None, log=print):
    inbox = os.path.join(stage_dir, "_inbox")
    os.makedirs(inbox, exist_ok=True)
    manifest = load_manifest(stage_dir)
    found = discover(raw_dir, stage_dir, sessions_dir, dirs=dirs)
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    todo = []
    for s in found:
        sid = s["session_id"]
        if only and not any(tok in sid for tok in only):
            continue
        if s["status"] == "unusable":
            manifest[sid] = dict(session_id=sid, label=_label(sid), status="unusable",
                                 include="no", auto_quality="bad",
                                 reason=REQUIRED_NOTE + ": " + ",".join(s["missing"]),
                                 sig=s["sig"], processed_at=now,
                                 number=manifest.get(sid, {}).get("number", ""))
            log("跳过  %-34s 不可用（%s）" % (sid, ",".join(s["missing"])))
            continue
        if s["status"] == "legacy" and not force and sid not in manifest:
            # already part of the separate POF_processed_* dataset; report but do
            # not clutter the review manifest/gallery with these 20 rows
            log("跳过  %-34s 旧数据集（已在 results 中，未动）" % sid)
            continue
        if s["status"] in ("approved", "legacy") and not force:
            if sid not in manifest:
                manifest[sid] = dict(session_id=sid, label=_label(sid),
                                     status=s["status"], include="yes",
                                     auto_quality="", reason="已在数据集中",
                                     sig=s["sig"], processed_at="", number="")
            log("跳过  %-34s %s（已处理）" % (sid, s["status"]))
            continue
        if s["status"] == "staged" and not force:
            log("跳过  %-34s 已处理（待复核；--force 可重跑）" % sid)
            continue
        todo.append(s)

    results = []
    for s in todo:
        sid = s["session_id"]
        out_dir = os.path.join(inbox, sid)
        try:
            res = gp.process_session(s["dir"], out_dir, name=sid, crop=True,
                                     pof_csv=pof_csv, video=video,
                                     roi_store=roi_store, write_fig=write_fig)
        except Exception as e:  # noqa: BLE001 - report, keep going
            import traceback
            traceback.print_exc()
            manifest[sid] = dict(session_id=sid, label=_label(sid), status="error",
                                 include="no", auto_quality="bad",
                                 reason="处理出错: %s" % e, sig=s["sig"],
                                 processed_at=now, number=manifest.get(sid, {}).get("number", ""))
            log("失败  %-34s %s" % (sid, e))
            continue
        sev, reasons, present, default_inc = assess(res)
        prev_inc = (manifest.get(sid) or {}).get("include", "")
        include = prev_inc if prev_inc in ("yes", "no") else default_inc
        manifest[sid] = dict(
            number=manifest.get(sid, {}).get("number", ""),
            session_id=sid, label=_label(sid), status="staged", include=include,
            auto_quality=sev, reason="; ".join(reasons) if reasons else "正常",
            n_cycles=res["n_strides"], n_phases=len(present),
            phases="/".join(present), resid_ms=res.get("resid_ms"),
            pof_resid_ms=res.get("pof_resid_ms"), has_pof=res["has_POF"],
            has_R=res["has_R"], rows=res["n_rows"], processed_at=now, sig=s["sig"])
        results.append((sid, sev, include))
        log("完成  %-34s 质量=%-6s 周期=%d 相位=%d 纳入=%s"
            % (sid, sev, res["n_strides"], len(present), include or "(待定)"))

    save_manifest(stage_dir, manifest)
    write_review_html(stage_dir, manifest)
    return manifest, results


# --------------------------------------------------------------- build dataset
def build(stage_dir, log=print):
    """Apply the manifest's include column: number include=yes sessions in
    recording order under STAGE, move include=no to _inbox/_rejected."""
    manifest = load_manifest(stage_dir)
    inbox = os.path.join(stage_dir, "_inbox")
    rej = os.path.join(inbox, "_rejected")

    approved = [r for r in manifest.values() if r.get("include") == "yes"
                and r.get("status") not in ("unusable", "error")]
    approved.sort(key=lambda r: _ts_key(r["session_id"]))

    # free up the existing numbered folders we own, to renumber cleanly
    old_numbered = {}
    for d in glob.glob(os.path.join(stage_dir, "[0-9][0-9]_*")):
        if os.path.isdir(d):
            old_numbered[os.path.basename(d)] = d

    for i, r in enumerate(approved, 1):
        sid = r["session_id"]
        num = "%02d" % i
        label = r.get("label") or _label(sid)
        dest = os.path.join(stage_dir, "%s_%s" % (num, label))
        # source: existing approved folder (any number) or the inbox copy
        src = None
        if r.get("number"):
            cand = os.path.join(stage_dir, "%s_%s" % (r["number"], label))
            if os.path.isdir(cand):
                src = cand
        if src is None:
            cand = os.path.join(inbox, sid)
            if os.path.isdir(cand):
                src = cand
        if src is None:
            log("警告  %-34s 已纳入但找不到处理结果，请先跑 process" % sid)
            continue
        if os.path.abspath(src) != os.path.abspath(dest):
            if os.path.isdir(dest):
                shutil.rmtree(dest)
            shutil.move(src, dest)
        r["number"] = num
        r["status"] = "approved"
        old_numbered.pop(os.path.basename(dest), None)
        log("数据集  %s -> %s" % (num, os.path.basename(dest)))

    # any leftover numbered folder no longer approved -> back to inbox
    for name, d in old_numbered.items():
        sid = name.split("_", 1)[1] if "_" in name else name
        # find the manifest row whose label matches
        shutil.move(d, os.path.join(inbox, "_unlinked_" + name))
        log("移出  %s（不再纳入）" % name)

    # move include=no staged sessions into _rejected
    for r in manifest.values():
        if r.get("include") == "no":
            sid = r["session_id"]
            src = os.path.join(inbox, sid)
            if os.path.isdir(src):
                os.makedirs(rej, exist_ok=True)
                dest = os.path.join(rej, sid)
                if os.path.isdir(dest):
                    shutil.rmtree(dest)
                shutil.move(src, dest)
                r["status"] = "rejected"
                log("剔除  %s -> _inbox/_rejected" % sid)

    save_manifest(stage_dir, manifest)
    write_review_html(stage_dir, manifest)
    n = sum(1 for r in manifest.values() if r.get("include") == "yes")
    log("\n数据集当前共 %d 段，位于 %s" % (n, stage_dir))
    log("训练命令：  python processing/recognition/train.py --data \"%s\"" % stage_dir)
    return manifest


# --------------------------------------------------------------- review html
def _fig_rel(stage_dir, r):
    """Relative path (from stage_dir) to a session's QC figure, if present."""
    sid = r["session_id"]
    label = r.get("label") or _label(sid)
    cands = []
    if r.get("number"):
        cands.append(os.path.join("%s_%s" % (r["number"], label), "timeseries.png"))
    cands.append(os.path.join("_inbox", sid, "timeseries.png"))
    cands.append(os.path.join("_inbox", "_rejected", sid, "timeseries.png"))
    for c in cands:
        if os.path.isfile(os.path.join(stage_dir, c)):
            return c.replace("\\", "/")
    return None


QUALITY_CN = {"good": "可用", "review": "待复核", "bad": "不可用", "": "-"}
STATUS_CN = {"staged": "待复核", "approved": "已纳入", "rejected": "已剔除",
             "unusable": "不可用", "legacy": "旧数据集", "error": "出错", "changed": "已变更",
             "new": "新", "": ""}


def _inc_cn(v):
    return {"yes": "是", "no": "否"}.get(v, "（待定）")


def write_review_html(stage_dir, manifest):
    rows = sorted(manifest.values(),
                  key=lambda r: (r.get("number") or "zz", _ts_key(r["session_id"])))
    badge = {"good": "#2e7d32", "review": "#ef6c00", "bad": "#c62828",
             "": "#666", None: "#666"}
    html = ["<!doctype html><meta charset='utf-8'><title>POF 流水线 - 复核与决定</title>",
            "<style>body{font-family:'Microsoft YaHei',Segoe UI,Arial,sans-serif;margin:24px;background:#fafafa}"
            "h1{font-size:20px}.card{background:#fff;border:1px solid #ddd;border-radius:8px;"
            "margin:14px 0;padding:12px 14px;box-shadow:0 1px 3px rgba(0,0,0,.06)}"
            ".hd{display:flex;align-items:center;gap:12px;flex-wrap:wrap}"
            ".q{color:#fff;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:600}"
            ".inc{font-weight:700}.meta{color:#444;font-size:13px;margin:6px 0}"
            "img{max-width:100%;border:1px solid #eee;border-radius:6px;margin-top:8px}"
            "table{border-collapse:collapse;margin:10px 0}td,th{border:1px solid #ddd;"
            "padding:4px 8px;font-size:13px;text-align:left}</style>",
            "<h1>POF 步态流水线 &mdash; 看图复核，由你决定是否纳入</h1>",
            "<p>看完每段的图后，在 <code>manifest.csv</code> 的 <b>include</b> 列填 "
            "<code>yes</code>(纳入) / <code>no</code>(不纳入)，再运行 "
            "<code>run_pipeline.py build</code> 生成数据集。<b>include</b> 已按自动体检给了默认值"
            "（可用=yes、不可用=no、待复核=空），但最终决定权在你。颜色：绿=可用、橙=待复核、红=不可用。</p>"]
    # summary table
    html.append("<table><tr><th>序号</th><th>段名 (session)</th><th>状态</th><th>质量</th>"
                "<th>纳入</th><th>周期</th><th>相位</th><th>残差 ms</th>"
                "<th>POF</th><th>原因</th></tr>")
    for r in rows:
        q = r.get("auto_quality") or ""
        html.append("<tr><td>%s</td><td>%s</td><td>%s</td>"
                    "<td><span class='q' style='background:%s'>%s</span></td>"
                    "<td class='inc'>%s</td><td>%s</td><td>%s</td><td>%s</td>"
                    "<td>%s</td><td>%s</td></tr>" % (
                        r.get("number", ""), r["session_id"],
                        STATUS_CN.get(r.get("status", ""), r.get("status", "")),
                        badge.get(q, "#666"), QUALITY_CN.get(q, q or "-"),
                        _inc_cn(r.get("include")),
                        r.get("n_cycles", ""), r.get("phases", ""), r.get("resid_ms", ""),
                        "有" if str(r.get("has_pof")) in ("True", "yes") else "无",
                        r.get("reason", "")))
    html.append("</table>")
    # cards with figures
    for r in rows:
        q = r.get("auto_quality") or ""
        fig = _fig_rel(stage_dir, r)
        html.append("<div class='card'><div class='hd'>"
                    "<b>%s%s</b>"
                    "<span class='q' style='background:%s'>%s</span>"
                    "<span class='inc'>纳入：%s</span></div>"
                    "<div class='meta'>状态=%s &nbsp; 周期=%s &nbsp; 相位=%s &nbsp; "
                    "残差=%s ms &nbsp; POF=%s<br>%s</div>%s</div>" % (
                        (r.get("number", "") + "  ") if r.get("number") else "",
                        r["session_id"], badge.get(q, "#666"), QUALITY_CN.get(q, q or "-"),
                        _inc_cn(r.get("include")),
                        STATUS_CN.get(r.get("status", ""), r.get("status", "")),
                        r.get("n_cycles", ""), r.get("phases", ""), r.get("resid_ms", ""),
                        "有" if str(r.get("has_pof")) in ("True", "yes") else "无",
                        r.get("reason", ""),
                        ("<img src='%s'>" % fig) if fig else "<i>暂无图</i>"))
    path = os.path.join(stage_dir, "REVIEW.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
    return path


# --------------------------------------------------------------- interactive review
def review(stage_dir, log=print):
    """Open each pending session's figure and ask the user to include it.

    Meant to be run by the user in their own terminal (needs a TTY + a display).
    """
    manifest = load_manifest(stage_dir)
    pending = [r for r in manifest.values()
               if r.get("status") == "staged" and r.get("include") not in ("yes", "no")]
    if not pending:
        log("没有待复核的段；可直接编辑 manifest.csv 或先跑 process。")
        return manifest
    pending.sort(key=lambda r: _ts_key(r["session_id"]))
    for r in pending:
        fig = _fig_rel(stage_dir, r)
        if fig:
            full = os.path.join(stage_dir, fig)
            try:
                os.startfile(full)  # type: ignore[attr-defined]  (Windows)
            except Exception:
                log("请打开这张图：%s" % full)
        print("\n%s  质量=%s  周期=%s  相位=%s\n  %s"
              % (r["session_id"], r.get("auto_quality"), r.get("n_cycles"),
                 r.get("phases"), r.get("reason")))
        ans = input("  纳入数据集？[y=是 / N=否 / 回车=跳过] ").strip().lower()
        if ans in ("y", "yes"):
            r["include"] = "yes"
        elif ans in ("s", "skip", ""):
            pass
        else:
            r["include"] = "no"
    save_manifest(stage_dir, manifest)
    write_review_html(stage_dir, manifest)
    log("决定已保存。运行  run_pipeline.py build  即可生成数据集。")
    return manifest
