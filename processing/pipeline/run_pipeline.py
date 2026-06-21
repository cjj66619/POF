# -*- coding: utf-8 -*-
"""One-click, human-friendly CLI for the FSR+IMU+POF gait pipeline.

Everyday workflow (drop recordings in ``data/raw/sessions/`` -> review -> build):

    python processing/pipeline/run_pipeline.py            # 1. process NEW + usable
    # open data/_stage_crop/REVIEW.html, eyeball the figures
    python processing/pipeline/run_pipeline.py review     # 2. decide y/n per session
    #   (or just edit the `include` column in data/_stage_crop/manifest.csv)
    python processing/pipeline/run_pipeline.py build       # 3. number approved -> dataset

The processor is robust: it auto-discovers sessions, skips ones already
processed (unless their files changed or you pass --force), auto-checks
usability (missing inputs / right-foot FSR fault / too few cycles / poor
alignment / no POF), and writes a QC ``timeseries.png`` per session plus a
single ``REVIEW.html`` gallery. The include/exclude decision stays with you.

Subcommands
-----------
    process [DIRS...]   process new + usable sessions (default if omitted)
    status              show every session's state without processing
    review              interactive y/n per pending figure (run this yourself)
    build               apply manifest -> numbered NN_<label>/ dataset folders
    open                open REVIEW.html in the browser

Common options: --raw DIR  --stage DIR  --force  --only TOK [TOK...]
                --no-fig  --pof-csv FILE  --video FILE
"""
import os
import sys
import json
import argparse
import webbrowser

# Windows consoles default to a legacy code page (GBK/cp936) and would mojibake
# the Chinese status text; force UTF-8 so the human-facing output is readable.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_ROOT = _HERE
while _ROOT != os.path.dirname(_ROOT) and not os.path.isfile(os.path.join(_ROOT, "config.py")):
    _ROOT = os.path.dirname(_ROOT)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import manage  # noqa: E402

try:
    import config as cfg
    DEF_RAW = cfg.SESSIONS_RAW
    DEF_STAGE = cfg.STAGE_DIR
    DEF_SESSIONS = cfg.SESSIONS_DIR
    DEF_ROI = os.path.join(cfg.POF_RAW, "pof_roi_store.json")
except Exception:
    cfg = None
    DEF_RAW = os.path.join(os.getcwd(), "data", "raw", "sessions")
    DEF_STAGE = os.path.join(os.getcwd(), "data", "_stage_crop")
    DEF_SESSIONS = None
    DEF_ROI = None

SUBCMDS = {"process", "status", "review", "build", "open"}


_STATE_CN = {"new": "新", "changed": "已变更", "staged": "待复核", "approved": "已纳入",
             "rejected": "已剔除", "unusable": "不可用", "legacy": "旧数据集"}


def _print_status(raw, stage, sessions):
    found = manage.discover(raw, stage, sessions)
    if not found:
        print("%s 下没有任何采集文件夹" % raw)
        return
    print("%-34s %-9s %s" % ("采集 (session)", "状态", "备注"))
    print("-" * 70)
    for s in found:
        note = ",".join(s["missing"]) if s["missing"] else ""
        print("%-34s %-9s %s" % (s["session_id"], _STATE_CN.get(s["status"], s["status"]), note))
    print("\n运行  process  处理新增/可用的段，然后  review  / 编辑 manifest.csv，最后  build。")


def main():
    ap = argparse.ArgumentParser(
        description="FSR+IMU+POF -> reviewed, ordered, training-ready dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("cmd", nargs="?", default="process",
                    help="process (default) | status | review | build | open")
    ap.add_argument("paths", nargs="*", help="explicit session folder(s) for process")
    ap.add_argument("--raw", default=DEF_RAW, help="raw sessions dir to scan")
    ap.add_argument("--stage", default=DEF_STAGE, help="curated/staging dir")
    ap.add_argument("--sessions-dir", default=DEF_SESSIONS,
                    help="existing dataset dir (legacy sessions are recognised, not redone)")
    ap.add_argument("--force", action="store_true", help="reprocess even if already done")
    ap.add_argument("--only", nargs="*", default=None,
                    help="only sessions whose name contains one of these tokens")
    ap.add_argument("--no-fig", action="store_true", help="skip the QC timeseries.png")
    ap.add_argument("--pof-csv", default=None, help="explicit POF intensity CSV (single session)")
    ap.add_argument("--video", default=None, help="explicit POF video (single session)")
    args = ap.parse_args()

    # allow `run_pipeline.py <session_dir>` as a shortcut for `process <dir>`
    cmd = args.cmd
    paths = list(args.paths)
    if cmd not in SUBCMDS:
        if os.path.isdir(cmd):
            paths.insert(0, cmd)
        cmd = "process"

    roi = DEF_ROI

    if cmd == "status":
        _print_status(args.raw, args.stage, args.sessions_dir)
        return

    if cmd == "open":
        html = os.path.join(args.stage, "REVIEW.html")
        if not os.path.isfile(html):
            print("还没有 REVIEW.html，请先运行 process。", file=sys.stderr); sys.exit(2)
        webbrowser.open("file:///" + html.replace("\\", "/"))
        print("已打开 %s" % html)
        return

    if cmd == "review":
        manage.review(args.stage)
        return

    if cmd == "build":
        manage.build(args.stage)
        return

    # process
    dirs = [p for p in paths if os.path.isdir(p)] or None
    manifest, results = manage.process(
        args.raw, args.stage, sessions_dir=args.sessions_dir, only=args.only,
        force=args.force, write_fig=not args.no_fig, pof_csv=args.pof_csv,
        video=args.video, roi_store=roi, dirs=dirs)

    n_new = len(results)
    pend = [r for r in manifest.values() if r.get("status") == "staged"
            and r.get("include") not in ("yes", "no")]
    print("\n本次处理了 %d 段；其中 %d 段待你决定是否纳入。" % (n_new, len(pend)))
    print("看图复核：  %s" % os.path.join(args.stage, "REVIEW.html"))
    print("然后：  run_pipeline.py review （或直接编辑 manifest.csv 的 include 列） -> run_pipeline.py build")
    print("@@@SUMMARY@@@", json.dumps([
        dict(session_id=r["session_id"], status=r.get("status"),
             quality=r.get("auto_quality"), include=r.get("include"),
             number=r.get("number"), cycles=r.get("n_cycles"),
             phases=r.get("phases"), reason=r.get("reason"))
        for r in manifest.values()]))


if __name__ == "__main__":
    main()
