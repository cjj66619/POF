# --- POF project: portable path resolution (auto-added) ---
import os, sys
_pof_root = os.path.dirname(os.path.abspath(__file__))
while _pof_root != os.path.dirname(_pof_root) and not os.path.isfile(os.path.join(_pof_root, 'config.py')):
    _pof_root = os.path.dirname(_pof_root)
if _pof_root not in sys.path:
    sys.path.insert(0, _pof_root)
import config as pof_config
# --- end auto-added header ---
"""
绘制 Left_Foot / Left_Shank 三组实验前 30 s 的 XYZ 角速度曲线
============================================================
自动从 data_log/ 里按 rec 索引配对 Foot 和 Shank。
"""
import os
import re
import glob
import pandas as pd
import matplotlib.pyplot as plt

# ---------- 配置 ----------
DATA_DIR  = pof_config.IMU_RAW
T_WINDOW  = 30.0      # 秒
COLS_GYR  = ["Gyr_X(rad/s)", "Gyr_Y(rad/s)", "Gyr_Z(rad/s)"]
COLOR_MAP = {"Gyr_X(rad/s)": "#d62728", "Gyr_Y(rad/s)": "#2ca02c", "Gyr_Z(rad/s)": "#1f77b4"}


def find_pairs():
    """扫 data_log/，按 (session_ts, rec_idx) 把 Foot/Shank 配对。"""
    pat = re.compile(r"^(Left_Foot|Left_Shank)_(\d{8}_\d{6})_rec(\d+)_.*\.csv$")
    bag = {}
    for fp in glob.glob(os.path.join(DATA_DIR, "Left_*.csv")):
        name = os.path.basename(fp)
        if name.startswith("_raw_"):
            continue
        m = pat.match(name)
        if not m: continue
        role, sess, idx = m.group(1), m.group(2), int(m.group(3))
        bag.setdefault((sess, idx), {})[role] = fp
    pairs = []
    for (sess, idx), d in sorted(bag.items()):
        pairs.append({"sess": sess, "idx": idx,
                      "foot":  d.get("Left_Foot"),
                      "shank": d.get("Left_Shank")})
    return pairs


def load_window(path, t_max):
    df = pd.read_csv(path)
    return df[df["Time(s)"] <= t_max].copy()


def main():
    pairs = find_pairs()
    if not pairs:
        print("❌ data_log/ 里没有匹配的 Left_Foot/Left_Shank csv")
        return

    print(f"找到 {len(pairs)} 次实验：")
    for i, p in enumerate(pairs, 1):
        print(f"  #{i}  rec{p['idx']:02d}  Foot={'✅' if p['foot'] else '❌'}  "
              f"Shank={'✅' if p['shank'] else '❌'}")

    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(14, 3.2 * n), sharex=True)
    if n == 1:
        axes = axes.reshape(1, 2)

    for row, p in enumerate(pairs):
        for col, (role_label, fp) in enumerate([("Left_Foot", p["foot"]),
                                                ("Left_Shank", p["shank"])]):
            ax = axes[row, col]
            if fp is None:
                ax.set_title(f"实验#{row+1} ({role_label}) - 缺失")
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="gray")
                continue
            df = load_window(fp, T_WINDOW)
            for c in COLS_GYR:
                ax.plot(df["Time(s)"], df[c],
                        label=c.replace("Gyr_", "").replace("(rad/s)", ""),
                        color=COLOR_MAP[c], linewidth=0.9)
            ax.set_title(f"实验#{row+1} ({role_label})  rec{p['idx']:02d}  "
                         f"n={len(df)}")
            ax.set_ylabel("Gyr (rad/s)")
            ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
            ax.grid(alpha=0.3)
            if row == 0 and col == 1:
                ax.legend(loc="upper right", fontsize=9)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    plt.suptitle(f"Left_Foot / Left_Shank  XYZ 角速度  前 {T_WINDOW:.0f} s",
                 fontsize=13, y=1.0)
    plt.tight_layout()

    out_png = os.path.join(pof_config.FIGURES_DIR, "gyr_xyz_first30s.png")
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    print(f"\n📊 已保存图片: {out_png}")
    plt.show()


if __name__ == "__main__":
    try:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass
    main()
