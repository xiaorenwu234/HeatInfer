"""C3 第二步独立转场验证离线汇总 (计划 v2 §2.2.4)。

读取 c3_transition.py 产出的逐轮报告 (scene=trans), 按 (arm, swipe_t, temp) 汇总
首滑后首秒卡顿、滑动时刻 cap、quiet; 以同相位 fg_only 转场为参照计算额外首秒卡顿。
供需求表 R/B 冻结: 若候选挡在早相位 (刚选完挡就滑动) 首秒卡顿超绝对上限或相对
fg_only 增量 >1pp, 则该挡转场未验证, 需向上取更安全档 F, B=F-R。

用法 (带 argparse, 安全; --stamp 可多个):
  python3 -B heatinfer/c3_eval_transition.py --stamp trans1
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

FIRST_SECOND_JANK_MAX_PP = 1.0   # 转场首秒额外卡顿上限 (与 steady-state 同口径)
ABS_JANK_MAX_PCT = 5.0           # 绝对流畅度上限约定 (§2.2.3, 首版工程建议)
MIN_INDEPENDENT_RUNS = 3


def _read_csv(path):
    with open(path) as f:
        return list(_csv.DictReader(f))


def _cap_at(rows, t):
    """滑动时刻最近 sampler 行的 cpu7 cap%。"""
    best = None
    for r in rows:
        if not r.get("cpu7_cap") or not r.get("cpu7_hw"):
            continue
        dt = abs(float(r["uptime"]) - t)
        if best is None or dt < best[0]:
            best = (dt, float(r["cpu7_cap"]) / float(r["cpu7_hw"]) * 100)
    return round(best[1], 2) if best else None


def trans_metrics(report):
    """单转场轮: 首滑时刻、首秒卡顿、滑动时刻 cap/quiet。"""
    cs = report["control_start_uptime"]
    acts = _read_csv(report["actions_csv"])
    swipes = [a for a in acts if a["type"] == "swipe"]
    m = {"swipe_t_planned": report.get("swipe_t")}
    if not swipes:
        m["swipe_completed"] = False
        return m
    m["swipe_completed"] = True
    first = float(swipes[0]["uptime"])
    m["swipe_offset_s"] = round(first - cs, 3)
    fg = [r for r in _read_csv(report["fg_csv"]) if r["gfx_total"]]
    # 首秒卡顿用括弧法 (抗快探针采样间隙): t0=滑动前最后样本, t1=滑动后≥1s 首样本。
    # jank 率按帧计 (dj/df), 不受采样间隙/窗跨度影响; 滑动渲染为突发帧。
    pre = [r for r in fg if float(r["uptime"]) <= first]
    post = [r for r in fg if float(r["uptime"]) >= first + 1.0]
    if pre and post:
        df = int(post[0]["gfx_total"]) - int(pre[-1]["gfx_total"])
        dj = int(post[0]["gfx_janky"]) - int(pre[-1]["gfx_janky"])
        m["first_second_jank_pct"] = round(100 * dj / df, 3) if df > 0 else None
        m["first_second_frames"] = df
        m["first_second_span_s"] = round(float(post[0]["uptime"]) - float(pre[-1]["uptime"]), 3)
    else:
        m["first_second_jank_pct"] = None
    raw = _read_csv(report["sampler_csv"])
    m["cap_at_swipe"] = _cap_at(raw, first)
    qw = [float(r["quiet"]) / 1000 for r in raw
          if r.get("quiet") and abs(float(r["uptime"]) - first) <= 1.0]
    m["quiet_at_swipe"] = round(float(np.mean(qw)), 3) if qw else None
    return m


def load_rounds(stamps):
    if isinstance(stamps, str):
        stamps = [stamps]
    rounds = []
    seen = set()
    for stamp in stamps:
        for p in sorted(glob.glob(os.path.join(RESULTS, f"c3trans_{stamp}_*_round.json"))):
            if p in seen:
                continue
            seen.add(p)
            r = json.load(open(p))
            if "metrics" not in r:
                continue
            r["trans"] = trans_metrics(r)
            rounds.append(r)
    return rounds


def aggregate(rounds):
    groups = defaultdict(list)
    for r in rounds:
        key = (r["arm"], r.get("swipe_t"), r["init_temp_target"])
        groups[key].append(r)
    baseline = {}
    for (arm, ph, temp), items in groups.items():
        if arm != "fg_only":
            continue
        js = [r["trans"].get("first_second_jank_pct") for r in items
              if r["trans"].get("first_second_jank_pct") is not None]
        if js:
            baseline[(ph, temp)] = float(np.mean(js))
    agg = {}
    for (arm, ph, temp), items in groups.items():
        js = [r["trans"].get("first_second_jank_pct") for r in items
              if r["trans"].get("first_second_jank_pct") is not None]
        caps = [r["trans"].get("cap_at_swipe") for r in items
                if r["trans"].get("cap_at_swipe") is not None]
        completed = sum(1 for r in items if r["trans"].get("swipe_completed"))
        base = baseline.get((ph, temp))
        mean_j = float(np.mean(js)) if js else None
        extra = round(mean_j - base, 3) if (mean_j is not None and base is not None) else None
        agg[f"{arm}|p{ph}|{temp}"] = {
            "arm": arm, "swipe_t": ph, "temp": temp, "n_runs": len(items),
            "swipe_completion": round(completed / len(items), 4),
            "first_second_jank_mean": round(mean_j, 3) if mean_j is not None else None,
            "first_second_jank_runs": [round(x, 3) for x in js],
            "fg_only_baseline": round(base, 3) if base is not None else None,
            "extra_first_second_pp": extra,
            "cap_at_swipe_mean": round(float(np.mean(caps)), 2) if caps else None,
            "tags": [r["tag"] for r in items],
        }
    return agg, baseline


def screen(agg):
    verdicts = {}
    for key, a in agg.items():
        if a["arm"] == "fg_only":
            continue
        reasons = []
        if a["n_runs"] < MIN_INDEPENDENT_RUNS:
            reasons.append(f"独立运行不足({a['n_runs']}<{MIN_INDEPENDENT_RUNS})")
        if a["swipe_completion"] < 0.99:
            reasons.append(f"转场完成率{a['swipe_completion']}<0.99")
        mj = a["first_second_jank_mean"]
        if mj is None:
            reasons.append("首秒卡顿缺失")
        elif mj > ABS_JANK_MAX_PCT:
            reasons.append(f"绝对首秒卡顿{mj}>{ABS_JANK_MAX_PCT}")
        ex = a["extra_first_second_pp"]
        if ex is None:
            reasons.append("无 fg_only 转场基线")
        elif ex > FIRST_SECOND_JANK_MAX_PP:
            reasons.append(f"额外首秒卡顿{ex}pp>{FIRST_SECOND_JANK_MAX_PP}")
        verdicts[key] = {"transition_ok": not reasons, "reasons": reasons}
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", required=True, nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rounds = load_rounds(args.stamp)
    label = "+".join(args.stamp)
    if not rounds:
        print(f"[eval_trans] 无 stamp={label} 的转场报告")
        return
    agg, baseline = aggregate(rounds)
    verdicts = screen(agg)
    out = {"stamp": label, "n_rounds": len(rounds),
           "thresholds": {"first_second_extra_max_pp": FIRST_SECOND_JANK_MAX_PP,
                          "abs_jank_max_pct": ABS_JANK_MAX_PCT,
                          "min_independent_runs": MIN_INDEPENDENT_RUNS},
           "fg_only_baseline": {f"p{p}|{t}": round(v, 3) for (p, t), v in baseline.items()},
           "groups": agg, "transition_verdicts": verdicts}
    out_path = args.out or os.path.join(RESULTS, f"c3_transition_{label}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[eval_trans] {len(rounds)} 轮 -> {out_path}")
    print(f"{'arm|phase|temp':<26}{'n':>3}{'fs_jank%':>9}{'base%':>8}{'extra_pp':>9}{'cap@sw':>8}  ok")
    for key in sorted(agg):
        a = agg[key]
        v = verdicts.get(key, {})
        ok = "-" if a["arm"] == "fg_only" else ("PASS" if v.get("transition_ok") else "FAIL")
        print(f"{key:<26}{a['n_runs']:>3}{str(a['first_second_jank_mean']):>9}"
              f"{str(a['fg_only_baseline']):>8}{str(a['extra_first_second_pp']):>9}"
              f"{str(a['cap_at_swipe_mean']):>8}  {ok}")
        if v.get("reasons"):
            print(f"    reasons: {'; '.join(v['reasons'])}")


if __name__ == "__main__":
    main()