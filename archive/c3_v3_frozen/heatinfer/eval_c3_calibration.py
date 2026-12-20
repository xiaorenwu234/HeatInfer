"""C3 第二步前台需求标定离线汇总 (计划 v2 §2.2.3–§2.2.5)。

读取 c3_calibrate_fg.py 产出的逐轮报告 + CSV, 按阶段 (read/cpu_ui) 与实际 cap 分层
汇总有效帧/卡顿率/完成动作/首交互首秒卡顿; 以同脚本同初态 fg_only 为质量参照,
按 "额外卡顿 ≤1pp + 动作完成率 ≥99% + ≥3 独立运行" 筛选候选; 从较高 cap 向下找
连续达标的最低实测档 R, 结合乐观误差/转场预留向上取安全档 F, B=F-R。

注意: 本脚本只做离线汇总与候选筛选, 不触设备。需求表 R/B 的最终冻结须配合独立
转场重放 (§2.2.4) 与绝对流畅度上限约定 (§2.2.3); 覆盖不足/非单调的组合标记未验证。

用法 (带 argparse, 安全; --stamp 可多个, 合并不同批次共用 fg_only 基线):
  python3 -B heatinfer/eval_c3_calibration.py --stamp batch3
  python3 -B heatinfer/eval_c3_calibration.py --stamp batch3 cand1
  python3 -B heatinfer/eval_c3_calibration.py --stamp batch3 cand1 --out results/c3_demand_merged.json
"""
import argparse
import csv as _csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")

# 每 60s 周期各场景计划滑动数 (与 c3_fg_script.sh 一致)。
SCENE_SWIPES_PER_60 = {"read": 3, "burst": 30, "cpu_ui": 30}
EXTRA_JANK_MAX_PP = 1.0      # §2.2.3 候选筛选: 额外卡顿 ≤1 个百分点
COMPLETION_MIN = 0.99        # §2.2.3 动作完成率 ≥99%
MIN_INDEPENDENT_RUNS = 3     # §2.2.3 每候选组合 ≥3 独立运行
CAP_LEVELS = [100.0, 98.26, 69.77, 63.95, 58.72, 51.74, 44.77]


def _read_csv(path):
    with open(path) as f:
        return list(_csv.DictReader(f))


def _phase_window(phases, name):
    for p in phases:
        if p["name"] == name:
            return p["start"], p["end"]
    return None, None


def _cap_pct(r):
    if r.get("cpu7_cap") and r.get("cpu7_hw"):
        return float(r["cpu7_cap"]) / float(r["cpu7_hw"]) * 100
    return None


def _nearest_level(cp):
    return min(CAP_LEVELS, key=lambda L: abs(L - cp))


def split_phases(report):
    """把控制段切成 read 与 cpu_ui 两相 (read_cpu_ui 场景); 返回 [(name, t0, t1, planned_swipes)]。
    纯 read 场景整段为 read; 纯 cpu_ui/burst 整段为对应名。"""
    cs, ce = _phase_window(report["phases"], "control")
    scene = report["scene"]
    dur = report["duration_s"]
    sw = report["metrics"].get("switch_offset_s")
    if scene == "read_cpu_ui" and sw is not None:
        split = cs + sw
        return [("read", cs, split, 3), ("cpu_ui", split, ce, 30)]
    if scene == "read":
        n60 = int(np.ceil(dur / 60))
        return [("read", cs, ce, 3 * n60)]
    if scene in ("burst", "cpu_ui"):
        n60 = int(np.ceil(dur / 60))
        return [(scene, cs, ce, SCENE_SWIPES_PER_60[scene] * n60)]
    return [("unknown", cs, ce, 0)]


def phase_metrics(report, t0, t1, planned_swipes):
    """单相帧/卡顿/cap 分布/完成动作/首交互首秒。"""
    fg = _read_csv(report["fg_csv"])
    fgw = [r for r in fg if r["gfx_total"] and t0 <= float(r["uptime"]) <= t1]
    m = {"t0": round(t0, 2), "t1": round(t1, 2), "planned_swipes": planned_swipes}
    if len(fgw) >= 2:
        frames = int(fgw[-1]["gfx_total"]) - int(fgw[0]["gfx_total"])
        janky = int(fgw[-1]["gfx_janky"]) - int(fgw[0]["gfx_janky"])
        m["frames"] = frames
        m["janky"] = janky
        m["jank_pct"] = round(100 * janky / frames, 3) if frames > 0 else None
    else:
        m["frames"] = m["janky"] = m["jank_pct"] = None
    # 完成动作 (单相 swipe 计数) + 首交互首秒卡顿。
    acts = _read_csv(report["actions_csv"])
    swipes = [a for a in acts if a["type"] == "swipe"
              and t0 <= float(a["uptime"]) <= t1]
    m["swipes_completed"] = len(swipes)
    m["completion"] = round(len(swipes) / planned_swipes, 4) if planned_swipes else None
    if swipes:
        first = float(swipes[0]["uptime"])
        m["first_swipe_offset_s"] = round(first - t0, 3)
        fs = [r for r in fgw if first <= float(r["uptime"]) <= first + 1.0]
        if len(fs) >= 2:
            df = int(fs[-1]["gfx_total"]) - int(fs[0]["gfx_total"])
            dj = int(fs[-1]["gfx_janky"]) - int(fs[0]["gfx_janky"])
            m["first_second_jank_pct"] = round(100 * dj / df, 3) if df > 0 else None
    # cap 时间分布 (sampler 单相 rows 按最近档计数的占比)。
    raw = _read_csv(report["sampler_csv"])
    caps = [_cap_pct(r) for r in raw if t0 <= float(r["uptime"]) <= t1]
    caps = [c for c in caps if c is not None]
    if caps:
        cnt = defaultdict(int)
        for c in caps:
            cnt[_nearest_level(c)] += 1
        tot = len(caps)
        m["cap_frac"] = {str(L): round(cnt[L] / tot, 3) for L in CAP_LEVELS if cnt[L]}
        m["cap_min"] = round(min(caps), 2)
        m["cap_mean"] = round(float(np.mean(caps)), 2)
    return m


def load_rounds(stamps):
    if isinstance(stamps, str):
        stamps = [stamps]
    rounds = []
    seen = set()
    for stamp in stamps:
        for p in sorted(glob.glob(os.path.join(RESULTS, f"c3cal_{stamp}_*_round.json"))):
            if p in seen:
                continue
            seen.add(p)
            r = json.load(open(p))
            if "metrics" not in r:
                continue
            r["phase_split"] = []
            for name, t0, t1, planned in split_phases(r):
                pm = phase_metrics(r, t0, t1, planned)
                pm["phase"] = name
                r["phase_split"].append(pm)
            rounds.append(r)
    return rounds


def aggregate(rounds):
    """按 (arm, phase, temp) 汇总; 以 fg_only 为基线计算额外卡顿。"""
    groups = defaultdict(list)
    for r in rounds:
        temp = r["init_temp_target"]
        for pm in r["phase_split"]:
            groups[(r["arm"], pm["phase"], temp)].append((r, pm))
    # fg_only 基线 (phase, temp) -> 平均 jank。
    baseline = {}
    for (arm, phase, temp), items in groups.items():
        if arm != "fg_only":
            continue
        js = [pm["jank_pct"] for _, pm in items if pm["jank_pct"] is not None]
        if js:
            baseline[(phase, temp)] = float(np.mean(js))
    agg = {}
    for (arm, phase, temp), items in groups.items():
        js = [pm["jank_pct"] for _, pm in items if pm["jank_pct"] is not None]
        comps = [pm["completion"] for _, pm in items if pm.get("completion") is not None]
        fsj = [pm["first_second_jank_pct"] for _, pm in items
               if pm.get("first_second_jank_pct") is not None]
        base = baseline.get((phase, temp))
        mean_j = float(np.mean(js)) if js else None
        extra = round(mean_j - base, 3) if (mean_j is not None and base is not None) else None
        # cap 分布合并 (按帧加权近似: 用各轮 cap_frac 均值)。
        capf = defaultdict(list)
        for _, pm in items:
            for L, f in pm.get("cap_frac", {}).items():
                capf[L].append(f)
        agg[f"{arm}|{phase}|{temp}"] = {
            "arm": arm, "phase": phase, "temp": temp, "n_runs": len(items),
            "jank_pct_mean": round(mean_j, 3) if mean_j is not None else None,
            "jank_pct_runs": [round(x, 3) for x in js],
            "fg_only_baseline_jank": round(base, 3) if base is not None else None,
            "extra_jank_pp": extra,
            "completion_mean": round(float(np.mean(comps)), 4) if comps else None,
            "first_second_jank_mean": round(float(np.mean(fsj)), 3) if fsj else None,
            "cap_frac_mean": {L: round(float(np.mean(v)), 3) for L, v in capf.items()},
            "start_quiet_runs": [r["start_quiet"] for r, _ in items],
            "tags": [r["tag"] for r, _ in items],
        }
    return agg, baseline


def screen_candidates(agg):
    """§2.2.3 候选筛选: 额外卡顿 ≤1pp + 完成率 ≥99% + ≥3 独立运行。"""
    verdicts = {}
    for key, a in agg.items():
        if a["arm"] == "fg_only":
            continue
        reasons = []
        if a["n_runs"] < MIN_INDEPENDENT_RUNS:
            reasons.append(f"独立运行不足({a['n_runs']}<{MIN_INDEPENDENT_RUNS})")
        if a["extra_jank_pp"] is None:
            reasons.append("无 fg_only 基线")
        elif a["extra_jank_pp"] > EXTRA_JANK_MAX_PP:
            reasons.append(f"额外卡顿{a['extra_jank_pp']}pp>{EXTRA_JANK_MAX_PP}")
        if a["completion_mean"] is None or a["completion_mean"] < COMPLETION_MIN:
            reasons.append(f"完成率{a['completion_mean']}<{COMPLETION_MIN}")
        verdicts[key] = {"candidate": not reasons, "reasons": reasons}
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", required=True, nargs="+",
                    help="c3_calibrate_fg 的 stamp, 可多个合并 (如 batch3 cand1)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rounds = load_rounds(args.stamp)
    stamp_label = "+".join(args.stamp)
    if not rounds:
        print(f"[eval_c3_cal] 无 stamp={stamp_label} 的逐轮报告")
        return
    agg, baseline = aggregate(rounds)
    verdicts = screen_candidates(agg)
    out = {
        "stamp": stamp_label, "n_rounds": len(rounds),
        "thresholds": {"extra_jank_max_pp": EXTRA_JANK_MAX_PP,
                       "completion_min": COMPLETION_MIN,
                       "min_independent_runs": MIN_INDEPENDENT_RUNS},
        "fg_only_baseline": {f"{p}|{t}": round(v, 3) for (p, t), v in baseline.items()},
        "groups": agg, "candidate_verdicts": verdicts,
        "note": ("R/B 最终冻结须配合独立转场重放(§2.2.4)与绝对流畅度上限约定; "
                 "本表为候选筛选前驱, 覆盖不足/非单调组合标记未验证。"),
    }
    out_path = args.out or os.path.join(RESULTS, f"c3_demand_{stamp_label}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    # 控制台简表。
    print(f"[eval_c3_cal] {len(rounds)} 轮 -> {out_path}")
    print(f"{'arm|phase|temp':<28}{'n':>3}{'jank%':>8}{'base%':>8}{'extra_pp':>9}{'compl':>8}  candidate")
    for key in sorted(agg):
        a = agg[key]
        v = verdicts.get(key, {})
        cand = "-" if a["arm"] == "fg_only" else ("PASS" if v.get("candidate") else "FAIL")
        print(f"{key:<28}{a['n_runs']:>3}"
              f"{str(a['jank_pct_mean']):>8}{str(a['fg_only_baseline_jank']):>8}"
              f"{str(a['extra_jank_pp']):>9}{str(a['completion_mean']):>8}  {cand}")
        if v.get("reasons"):
            print(f"    reasons: {'; '.join(v['reasons'])}")


if __name__ == "__main__":
    main()