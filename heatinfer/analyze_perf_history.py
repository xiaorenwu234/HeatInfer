#!/usr/bin/env python3
"""Exp 2.1 同板温不同热历史分析 (第五轮评审 §七)。

按条件分组统计探针温升/降档分叉, 并评估当前模型 (M1: 多域瞬时初态)
的逐条件预测误差; 记录热历史代理特征 (act 前斜率/前序高功率时长)
供 M2 (+历史特征) 消融使用。

用法: python3 analyze_perf_history.py [--stamp hist21]
输出: results/perf_hist_analysis.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "heatinfer"))
import perf_headroom as ph  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--lag", type=float, default=15.0)
    args = ap.parse_args()
    pattern = (f"perf_hist_*_{args.stamp}_phases.json" if args.stamp
               else "perf_hist_*_phases.json")
    paths = sorted(glob.glob(os.path.join(DATA, pattern)))
    paths = [p for p in paths if "manifest" not in p]
    if not paths:
        print("[hist-analysis] 无试验数据")
        return
    params = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
    with open(os.path.join(RESULTS, "dual_params.json")) as f:
        dp = json.load(f)
    sch = Scheduler(dp, 45.0, horizon=60.0)
    ef = ph.CpuPerformanceCeilingPredictor(params)
    with open(os.path.join(RESULTS, "pace_v3_gears_npu_gears.json")) as f:
        gw = {g["sleep_ms"]: float(g["equivalent_W"])
              for g in json.load(f)["gears"]}
    lv = [r["cap_pct"] for r in params["levels"]]
    rows = []
    for phs in paths:
        csv = phs.replace("_phases.json", ".csv")
        if not os.path.exists(csv):
            continue
        d, mask, meta = vpm.load_traj(csv, phs)
        act = next((p for p in meta["phases"]
                    if p["name"].startswith("act_")), None)
        if act is None:
            continue
        t = d["uptime"][mask]
        q = d["quiet_zoh"][mask]
        mc = d["cap_pct"][mask]
        mc_lvl = np.array(lv)[vpm.assign_level(mc, lv)]
        i0 = int(np.where(t >= act["start"])[0][0])
        iw = np.where((t >= act["start"]) & (t <= act["end"] + args.lag))[0]
        if len(iw) < 2 or i0 < 11:
            continue
        state = (float(d["cpuss_max_zoh"][mask][i0]),
                 float(d["skin_zoh"][mask][i0]), float(q[i0]))
        gear = int(meta["params"]["sleep_ms"])
        act_s = float(act["end"] - act["start"])
        m = ef.estimate_sequence(sch, state, 1.0, 0.5, sch.theta,
                                 [(gear, act_s), (-1, args.lag)],
                                 horizon=act_s + args.lag,
                                 init_cap=float(mc[i0]), gear_w=gw,
                                 power_elapsed_s=0.0)
        sp = np.array(m["sensor_path"])
        rise = float(q[iw].max() - q[i0])
        pred_rise = float(sp.max() - q[i0])
        drop = float(mc_lvl[iw[0]] - mc_lvl[iw].min())
        rows.append({
            "trial": meta["name"], "condition": meta.get("condition"),
            "rep": meta.get("rep"),
            "t0_C": round(float(q[i0]), 3),
            "cpuss0_C": round(state[0], 2), "skin0_C": round(state[1], 2),
            "cap0": float(mc_lvl[i0]),
            "start_mismatch": meta.get("start_mismatch", False),
            "pre_act_slope_C_per_s": round(float(q[i0] - q[i0 - 10]) / 10, 4),
            "rise_C": round(rise, 3), "pred_rise_C": round(pred_rise, 3),
            "rise_err_C": round(pred_rise - rise, 3),
            "drop_pp": round(drop, 2),
            "p_throttle": round(m["throttle_probability"], 4),
        })
    # 按条件分组统计。
    conds = {}
    for r in rows:
        conds.setdefault(r["condition"], []).append(r)
    summary = {}
    for c, rs in sorted(conds.items()):
        rises = np.array([r["rise_C"] for r in rs])
        errs = np.array([r["rise_err_C"] for r in rs])
        summary[c] = {
            "n": len(rs),
            "t0_mean_C": round(float(np.mean([r["t0_C"] for r in rs])), 3),
            "t0_spread_C": round(float(np.ptp([r["t0_C"] for r in rs])), 3),
            "rise_mean_C": round(float(rises.mean()), 3),
            "rise_std_C": round(float(rises.std()), 3),
            "rise_min_C": round(float(rises.min()), 3),
            "rise_max_C": round(float(rises.max()), 3),
            "throttle_rate": round(float(np.mean([r["drop_pp"] > 0.5 for r in rs])), 3),
            "model_rise_err_mean_C": round(float(errs.mean()), 3),
            "model_rise_err_std_C": round(float(errs.std()), 3),
        }
    # 热历史代理特征与模型残差的相关 (M2 特征筛选依据)。
    feats = {}
    if len(rows) >= 5:
        err = np.array([r["rise_err_C"] for r in rows])
        for k in ("pre_act_slope_C_per_s", "cpuss0_C", "skin0_C", "t0_C"):
            x = np.array([r[k] for r in rows])
            feats[k] = round(float(np.corrcoef(x, err)[0, 1]), 3) \
                if x.std() > 1e-9 else None
    # 初态匹配子集 + t0 线性调整 (剔除初态温度混杂后的历史效应)。
    matched = {}
    t0_adj = {}
    if len(rows) >= 10:
        t0s = np.array([r["t0_C"] for r in rows])
        lo, hi = float(np.percentile(t0s, 25)), float(np.percentile(t0s, 75))
        sub = [r for r in rows if lo <= r["t0_C"] <= hi]
        sc = {}
        for r in sub:
            sc.setdefault(r["condition"], []).append(r["rise_C"])
        matched = {"t0_window_C": [round(lo, 3), round(hi, 3)], "n": len(sub),
                   "by_condition": {c: {"n": len(v),
                                        "rise_mean_C": round(float(np.mean(v)), 3),
                                        "rise_std_C": round(float(np.std(v)), 3),
                                        "rise_max_C": round(float(np.max(v)), 3)}
                                    for c, v in sorted(sc.items())}}
        rises = np.array([r["rise_C"] for r in rows])
        b, a = np.polyfit(t0s, rises, 1)
        res = rises - (a + b * t0s)
        t0_adj = {"rise_t0_slope_C_per_C": round(float(b), 3),
                  "by_condition": {c: round(float(np.mean(
                      [res[i] for i, r in enumerate(rows)
                       if r["condition"] == c])), 3)
                      for c in sorted(set(r["condition"] for r in rows))}}
    out = {"experiment": "Exp2.1 thermal history", "n_trials": len(rows),
           "lag_s": args.lag, "by_condition": summary,
           "residual_feature_corr": feats,
           "matched_subset": matched, "t0_adjusted_history_effect": t0_adj,
           "trials": rows,
           "note": "M1=当前多域瞬时初态模型; rise_err>0=模型偏热分支; "
                   "条件间 rise 分叉 (t0 匹配) 即热历史效应直接证据"}
    op = os.path.join(RESULTS, "perf_hist_analysis.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[hist-analysis] {len(rows)} trials → {op}")
    for c, s in summary.items():
        print(f"  {c:16s} n={s['n']} t0={s['t0_mean_C']:.2f}±{s['t0_spread_C']:.2f} "
              f"rise={s['rise_mean_C']:.3f}±{s['rise_std_C']:.3f} "
              f"[{s['rise_min_C']:.2f},{s['rise_max_C']:.2f}] "
              f"throttle={s['throttle_rate']:.0%} "
              f"model_err={s['model_rise_err_mean_C']:+.3f}°C")
    print(f"  残差-特征相关: {feats}")
    if matched:
        print(f"  匹配子集 t0∈{matched['t0_window_C']} n={matched['n']}:")
        for c, s in matched["by_condition"].items():
            print(f"    {c:16s} n={s['n']} rise={s['rise_mean_C']:.3f}"
                  f"±{s['rise_std_C']:.3f} max={s['rise_max_C']:.3f}")
    if t0_adj:
        print(f"  t0调整历史效应 (slope={t0_adj['rise_t0_slope_C_per_C']}): "
              f"{t0_adj['by_condition']}")


if __name__ == "__main__":
    main()