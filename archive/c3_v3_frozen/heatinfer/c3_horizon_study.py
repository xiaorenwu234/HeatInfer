#!/usr/bin/env python3
"""C3 短窗反事实回放 (Phase 4.2)。

对 formal1 headroom 逐拍 ticks 重放 cp.predict + cp.decide,
horizon 分别取 4/8/12/30s, 统计各 horizon 下:
  - 运行拍数 / 暂停率
  - 可行挡分布
  - predicted_touch_redline 占比
  - 实际触线验证 (后续 8s quiet)

纯离线反事实: 不改变实际执行, 不触设备。
注意: 回放使用原始轨迹的 state/history (实际执行动作产生),
若短窗允许更多运行则实际温度轨迹会不同, 结果为乐观上界估计。

用法:
  python3 -B heatinfer/c3_horizon_study.py [--horizons 4 8 12 30]
输出:
  results/c3_horizon_study.json
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402
import freeze_c2  # noqa: E402

DEFAULT_HORIZONS = [4, 8, 12, 30]
QUIET_PAUSE_C = cp.QUIET_PAUSE_C


def load_headroom_ticks(pattern="c3run_formal1*_headroom_ticks.json"):
    """加载所有 headroom ticks 文件, 返回 [(filename, ticks_list)]。"""
    files = sorted(glob.glob(os.path.join(RESULTS, pattern)))
    rounds = []
    for f in files:
        ticks = json.load(open(f))
        # 仅保留有 state/history 的动态决策拍
        valid = [t for t in ticks if "state" in t and "history" in t]
        if valid:
            rounds.append((os.path.basename(f), valid))
    return rounds


def load_demand():
    """加载 demand table (与 run_c3.load_demand 同口径)。"""
    path = os.path.join(RESULTS, "c3_demand_table_v1.json")
    d = json.load(open(path))
    table = d.get("demand_per_gear", d)
    out = {}
    for g, v in table.items():
        if v.get("verified") is False:
            continue
        if v.get("R") is None or v.get("B") is None:
            continue
        e = {"R": v["R"], "B": v["B"]}
        if v.get("B_low") is not None:
            e["B_low"] = v["B_low"]
        out[int(g)] = e
    return out


def replay_round(ticks, env, demand, horizon):
    """对单轮 ticks 反事实回放指定 horizon。

    返回逐拍决策列表 + 汇总统计。
    """
    decisions = []
    current_gear = -1  # 初始暂停 (与 run_c3 恢复语义一致)
    n = len(ticks)

    for i, tick in enumerate(ticks):
        state = tuple(tick["state"])
        history = tick["history"]
        fg_pc = tick.get("fg_pc")
        fg_pg = tick.get("fg_pg")
        cap = tick.get("cap")
        quiet = tick.get("quiet", 0.0)
        guards = tick.get("guards", {})

        # 跳过特征不完整的拍
        if fg_pc is None or fg_pg is None or cap is None:
            decisions.append({"action": -1, "reason": "features_unavailable",
                              "feasible": [], "horizon": horizon})
            current_gear = -1
            continue

        foreground = (fg_pc, fg_pg)
        init_cap = cap

        # 预测 (用指定 horizon)
        preds = cp.predict(env, state, history, foreground, init_cap,
                           horizon=horizon, candidates=cp.ONLINE_GEARS)
        # 决策
        d = cp.decide("headroom", preds, current_gear, cap, demand,
                      guards, horizon=horizon)
        action = d["action"]
        current_gear = action

        # gear 10 的 reason (唯一可用挡)
        g10_reason = d["per_gear"].get(10, {}).get("reason", "missing")

        # 实际触线验证: 后续 2 拍 (~8s) 的 quiet
        future_quiet = [ticks[j]["quiet"] for j in range(i + 1, min(i + 3, n))]
        future_max = max(future_quiet) if future_quiet else None

        decisions.append({
            "action": action,
            "reason": d["reason"],
            "feasible": d["feasible"],
            "g10_reason": g10_reason,
            "quiet": quiet,
            "future_quiet_max": future_max,
            "horizon": horizon,
        })

    # 汇总
    n_total = len(decisions)
    n_pause = sum(1 for d in decisions if d["action"] == -1)
    n_run = n_total - n_pause
    reason_dist = defaultdict(int)
    for d in decisions:
        if d["action"] == -1:
            reason_dist[d["reason"]] += 1
    gear_dist = defaultdict(int)
    for d in decisions:
        if d["action"] != -1:
            gear_dist[d["action"]] += 1

    # predicted_touch_redline 导致的暂停中实际未触线的比例
    ptr_pauses = [d for d in decisions
                  if d["action"] == -1
                  and "predicted_touch_redline" in d.get("g10_reason", "")]
    ptr_wasted = sum(1 for d in ptr_pauses
                     if d.get("future_quiet_max") is not None
                     and d["future_quiet_max"] < QUIET_PAUSE_C)

    return {
        "n_ticks": n_total,
        "n_run": n_run,
        "n_pause": n_pause,
        "pause_rate": round(n_pause / n_total, 4) if n_total else None,
        "run_rate": round(n_run / n_total, 4) if n_total else None,
        "pause_reasons": dict(sorted(reason_dist.items(), key=lambda x: -x[1])),
        "gear_distribution": dict(sorted(gear_dist.items())),
        "ptr_pause_count": len(ptr_pauses),
        "ptr_wasted_count": ptr_wasted,
        "ptr_waste_rate": round(ptr_wasted / len(ptr_pauses), 4) if ptr_pauses else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizons", nargs="*", type=int, default=DEFAULT_HORIZONS)
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_horizon_study.json"))
    ap.add_argument("--pattern", default="c3run_formal1*_headroom_ticks.json")
    args = ap.parse_args()

    print("[horizon_study] loading C2 frozen env...")
    env = freeze_c2.load_all()
    demand = load_demand()
    print(f"[horizon_study] demand usable gears: {sorted(demand.keys())}")

    rounds = load_headroom_ticks(args.pattern)
    print(f"[horizon_study] {len(rounds)} headroom rounds loaded")

    results = {}
    for h in args.horizons:
        t0 = time.perf_counter()
        print(f"\n[horizon_study] replaying horizon={h}s ...")
        round_stats = []
        agg_reasons = defaultdict(int)
        agg_gears = defaultdict(int)
        total_ticks = total_run = total_pause = 0
        total_ptr = total_ptr_wasted = 0

        for fname, ticks in rounds:
            stats = replay_round(ticks, env, demand, h)
            round_stats.append({"file": fname, **stats})
            total_ticks += stats["n_ticks"]
            total_run += stats["n_run"]
            total_pause += stats["n_pause"]
            total_ptr += stats["ptr_pause_count"]
            total_ptr_wasted += stats["ptr_wasted_count"]
            for r, c in stats["pause_reasons"].items():
                agg_reasons[r] += c
            for g, c in stats["gear_distribution"].items():
                agg_gears[g] += c

        elapsed = time.perf_counter() - t0
        summary = {
            "horizon_s": h,
            "n_rounds": len(rounds),
            "n_ticks": total_ticks,
            "n_run": total_run,
            "n_pause": total_pause,
            "pause_rate": round(total_pause / total_ticks, 4) if total_ticks else None,
            "run_rate": round(total_run / total_ticks, 4) if total_ticks else None,
            "pause_reasons": dict(sorted(agg_reasons.items(), key=lambda x: -x[1])),
            "gear_distribution": dict(sorted(agg_gears.items())),
            "ptr_pause_count": total_ptr,
            "ptr_wasted_count": total_ptr_wasted,
            "ptr_waste_rate": round(total_ptr_wasted / total_ptr, 4) if total_ptr else None,
            "elapsed_s": round(elapsed, 1),
        }
        results[str(h)] = {"summary": summary, "per_round": round_stats}
        print(f"  run={total_run}/{total_ticks} ({summary['run_rate']*100:.1f}%), "
              f"pause={total_pause} ({summary['pause_rate']*100:.1f}%)")
        print(f"  ptr_pauses={total_ptr}, wasted={total_ptr_wasted}")
        print(f"  gears: {dict(sorted(agg_gears.items()))}")
        print(f"  elapsed: {elapsed:.1f}s")

    # 对比表
    comparison = []
    for h in args.horizons:
        s = results[str(h)]["summary"]
        comparison.append({
            "horizon_s": h,
            "run_rate": s["run_rate"],
            "pause_rate": s["pause_rate"],
            "n_run": s["n_run"],
            "ptr_pauses": s["ptr_pause_count"],
            "ptr_wasted": s["ptr_wasted_count"],
        })

    output = {
        "description": "C3 短窗反事实回放 (formal1 headroom ticks)",
        "note": "乐观上界: 回放用原始轨迹 state/history, 短窗多运行会改变实际温度",
        "demand_usable_gears": sorted(demand.keys()),
        "horizons": args.horizons,
        "comparison": comparison,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=1)
    print(f"\n[horizon_study] → {args.out}")

    # 打印对比表
    print("\n=== Horizon Comparison ===")
    print(f"{'H(s)':>5} {'Run%':>7} {'Pause%':>7} {'Runs':>6} {'PTR':>5} {'Wasted':>7}")
    for c in comparison:
        print(f"{c['horizon_s']:>5} {c['run_rate']*100:>6.1f}% "
              f"{c['pause_rate']*100:>6.1f}% {c['n_run']:>6} "
              f"{c['ptr_pauses']:>5} {c['ptr_wasted']:>7}")


if __name__ == "__main__":
    main()