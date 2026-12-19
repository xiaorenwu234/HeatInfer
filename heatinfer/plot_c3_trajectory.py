#!/usr/bin/env python3
"""C3 代表轨迹绘图 (计划 v2 §5 第四步交付物)。

每场景选首个完整区组, 画实际 cap / 需求线 F / 余量 H / 卡顿 / 温度 / 挡位 / 累计 token。
本脚本为离线分析工具, 不在 freeze_c3 CODE_FILES 冻结清单内, 不影响正式运行冻结版本。

数据源 (全部本地落盘):
  results/c3run_<stamp>_<NN>_<arm>_round.json   轮元信息 + metrics + npu + phases 引用
  results/c3run_<stamp>_<NN>_<arm>_ticks.json   每拍 cap/quiet/per_gear(F,H,min_cap)/effective_ms
  data/c3run_<stamp>_<NN>_<arm>.csv             1Hz 设备采样 (quiet 毫度, cpu7_cap/cpu7_hw)
  data/c3run_<stamp>_<NN>_<arm>_fg.csv          gfx_total/gfx_janky 累计计数 (差分得逐段卡顿)
  data/c3run_<stamp>_<NN>_<arm>_actions.csv     计划/实际滑动时刻
  results/devlog_c3run_<stamp>_<NN>_<arm>.log   设备 decode 日志 (可选, 累计 token 面板)

用法:
  python3 -B heatinfer/plot_c3_trajectory.py --stamp formal1 --tag c3run_formal1_02_headroom
  python3 -B heatinfer/plot_c3_trajectory.py --stamp formal1 --block formal_read_00 --arm headroom
"""
import argparse
import csv
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402

QUIET_REDLINES = cp.QUIET_PAUSE_C      # 41.5
CAP_ENTRY = cp.CAP_ENTRY_C             # 41.11
INIT_CAP = cp.INIT_CAP_PCT             # 58.72


def load_round(tag):
    p = os.path.join(RESULTS, f"{tag}_round.json")
    return json.load(open(p))


def load_ticks(tag):
    p = os.path.join(RESULTS, f"{tag}_ticks.json")
    return json.load(open(p)) if os.path.exists(p) else []


def control_start(rnd):
    for ph in rnd.get("phases", []):
        if ph["name"] == "control":
            return ph["start"]
    return rnd.get("control_start_uptime")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def cumulative_tokens(devlog, t0):
    """按日志顺序累计 decode tokens, 时间归因到最近 HEATINFER_PACE 事件 (保守口径)。

    decode speed 行无独立时间戳, 与带 uptime(ms) 的 PACE 事件交错; 将每段 token
    计到其后继 PACE 事件之前最近一次 PACE 时刻。返回 (rel_t[], cum_tokens[])。
    """
    if not devlog or not os.path.exists(devlog):
        return [], []
    last_t = None
    xs, ys, cum = [], [], 0
    pat_pace = re.compile(r"HEATINFER_PACE (\d+) (-?\d+)")
    pat_dec = re.compile(r"decode speed \((\d+) tokens\)")
    with open(devlog, errors="ignore") as f:
        for line in f:
            mp = pat_pace.search(line)
            if mp:
                last_t = int(mp.group(1)) / 1000.0
                continue
            md = pat_dec.search(line)
            if md and last_t is not None:
                cum += int(md.group(1))
                xs.append(last_t - t0)
                ys.append(cum)
    return xs, ys


def jank_series(fg_rows, t0):
    """gfx 累计计数差分 → 逐采样段卡顿率 (%)。"""
    xs, ys = [], []
    prev = None
    for r in fg_rows:
        try:
            up = float(r["uptime"])
            tot = int(r["gfx_total"])
            jky = int(r["gfx_janky"])
        except (KeyError, ValueError):
            continue
        if prev is not None:
            dtot = tot - prev[1]
            djky = jky - prev[2]
            if dtot > 0:
                xs.append(up - t0)
                ys.append(100.0 * djky / dtot)
        prev = (up, tot, jky)
    return xs, ys


def selected_gear(tick):
    g = tick.get("effective_ms")
    if g in cp.ONLINE_GEARS:
        return g
    g = tick.get("request_ms")
    return g if g in cp.ONLINE_GEARS else None


def plot_round(tag, out=None, devlog=None):
    rnd = load_round(tag)
    ticks = load_ticks(tag)
    t0 = control_start(rnd)
    arm = rnd["arm"]
    scene = rnd.get("scene")
    block = rnd.get("block_id")
    dur = rnd.get("duration_s", 180)

    rel = [tk["rel_t"] for tk in ticks]
    cap = [tk.get("cap") for tk in ticks]
    quiet = [tk.get("quiet") for tk in ticks]
    eff = [tk.get("effective_ms") for tk in ticks]
    req = [tk.get("request_ms") for tk in ticks]
    F, H, mincap = [], [], []
    for tk in ticks:
        g = selected_gear(tk)
        pg = tk.get("per_gear", {}).get(str(g), {}) if g is not None else {}
        F.append(pg.get("F"))
        H.append(pg.get("H"))
        mincap.append(pg.get("min_cap"))

    fg_rows = read_csv(os.path.join(DATA, f"{tag}_fg.csv"))
    jx, jy = jank_series(fg_rows, t0)
    act_rows = read_csv(os.path.join(DATA, f"{tag}_actions.csv"))
    swipes = [float(r["actual_rel_t"]) for r in act_rows
              if r.get("type") == "swipe" and r.get("actual_rel_t")]
    if devlog is None:
        dl = os.path.join(RESULTS, f"devlog_{tag}.log")
        devlog = dl if os.path.exists(dl) else None
    tx, ty = cumulative_tokens(devlog, t0)

    fig, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
    fig.suptitle(f"C3 Representative Trajectory  {block}  arm={arm}  scene={scene}\n{tag}  "
                 f"(control {dur}s, t0 uptime={t0:.2f})", fontsize=12)

    def vswipes(ax):
        for s in swipes:
            ax.axvline(s, color="grey", ls=":", lw=0.6, alpha=0.5)

    # 1 实际 cap + 需求线 F + 预测最低 cap
    ax = axes[0]
    ax.step(rel, cap, where="post", color="tab:blue", label="actual CPU7 cap %")
    ax.step(rel, mincap, where="post", color="tab:cyan", ls="--",
            label="predicted 30s min cap %")
    ax.step(rel, F, where="post", color="tab:red", label="demand F=R+B")
    ax.axhline(INIT_CAP, color="grey", ls=":", lw=0.8, label=f"init cap {INIT_CAP}")
    ax.set_ylabel("cap (%)")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.set_title("Actual cap / demand F / predicted min cap", fontsize=9)
    vswipes(ax)

    # 2 余量 H
    ax = axes[1]
    ax.step(rel, H, where="post", color="tab:green", label="H = min C_g − F")
    ax.axhline(0, color="black", lw=0.8)
    ax.fill_between(rel, 0, [h if h is not None else 0 for h in H],
                    step="post", alpha=0.15, color="tab:green")
    ax.set_ylabel("H (pp)")
    ax.set_title("Headroom H (>=0 feasible, =0 reserve just met)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    vswipes(ax)

    # 3 温度
    ax = axes[2]
    ax.plot(rel, quiet, color="tab:orange", label="quiet temp")
    ax.axhline(QUIET_REDLINES, color="red", ls="--", lw=0.9,
               label=f"pause redline {QUIET_REDLINES}C")
    ax.axhline(CAP_ENTRY, color="purple", ls=":", lw=0.9,
               label=f"cap entry {CAP_ENTRY}C")
    ax.set_ylabel("quiet (C)")
    ax.set_title("Temperature & protection thresholds", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    vswipes(ax)

    # 4 挡位
    ax = axes[3]
    ax.step(rel, eff, where="post", color="tab:blue", label="effective_ms")
    ax.step(rel, req, where="post", color="tab:gray", ls="--", label="request_ms")
    ax.set_ylabel("ms (-1=pause)")
    ax.set_title("Gear (effective/request)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    vswipes(ax)

    # 5 卡顿
    ax = axes[4]
    ax.plot(jx, jy, color="tab:red", lw=0.9, label="interval jank %")
    m = rnd.get("metrics", {})
    ax.axhline(m.get("jank_pct"), color="black", ls=":", lw=0.8,
               label=f"overall mean {m.get('jank_pct')}%")
    ax.set_ylabel("jank (%)")
    ax.set_title("Foreground jank (gfx diff) + swipes (grey dotted)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    vswipes(ax)

    # 6 累计 token
    ax = axes[5]
    if tx:
        ax.step(tx, ty, where="post", color="tab:purple", label="cumulative decode tokens")
        ax.set_title(f"Cumulative tokens (conservative, total {ty[-1]})", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No local device log; cumulative tokens unavailable\n"
                f"(metrics.completed_tokens={m.get('completed_tokens')})",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_title("Cumulative tokens (no device log)", fontsize=9)
    ax.set_ylabel("tokens")
    ax.set_xlabel("control-phase relative time (s)")
    ax.legend(loc="upper left", fontsize=7)
    vswipes(ax)

    axes[-1].set_xlim(0, dur)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = out or os.path.join(RESULTS, f"c3_traj_{tag}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[plot_c3] {tag} → {out}  (ticks={len(ticks)}, "
          f"token_points={len(tx)}, jank_segs={len(jx)})", flush=True)
    return out


def find_block_tag(stamp, block, arm):
    import glob
    for p in sorted(glob.glob(os.path.join(RESULTS, f"c3run_{stamp}_*_round.json"))):
        d = json.load(open(p))
        if d.get("block_id") == block and d.get("arm") == arm:
            return d["tag"]
    raise SystemExit(f"未找到 block={block} arm={arm}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--tag", help="直接指定轮 tag")
    ap.add_argument("--block", help="区组 id (与 --arm 联用自动选轮)")
    ap.add_argument("--arm", default="headroom")
    ap.add_argument("--devlog", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tag = args.tag or find_block_tag(args.stamp, args.block, args.arm)
    plot_round(tag, out=args.out, devlog=args.devlog)


if __name__ == "__main__":
    main()