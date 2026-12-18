#!/usr/bin/env python3
"""Exp 2.1 同板温不同热历史分析 (第五轮评审 §七, 第六轮 §四/§五增强)。

按条件分组统计探针温升/降档分叉, 评估当前模型的逐条件预测误差。
第六轮增强:
  - 统一热状态构造 (vpm.thermal_state_at, gpuss 优先, 与 validate 同口径);
  - delta_T_5/15/30/60/end + min_delta_T + time_to_peak (rise=max-q0
    永远非负, 持续降温与持平都记 0, 无法区分 — 须看完整温度轨迹);
  - 分支审计 (pre_act_slope 升温/冷却/稳态计数 — hist23 补稳把五条件
    都带到冷却末端, 实验实际检验的是冷却分支内的历史差异);
  - 偏置审计 (实测/预测温升均值、平均概率、实际降档率、Brier);
  - 跨条件最近邻配对 + t0/顺序/条件联合回归 (效应量与不确定性);
  - 残差线性校正 Leave-One-Condition-Out 消融 (M2 特征筛选);
  - 最大温升单样本敏感性 (相关系数对单 trial 的依赖);
  - 执行摘要 (若 phases 含 execution: tokens/租约/退出, §9.1 后采集)。

用法: python3 analyze_perf_history.py [--stamp hist23]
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


def loco_ablation(trials):
    """残差校正 LOCO: 每轮留出一整种热历史条件, 四种训练。
    报告 MAE / pooled RMSE / 逐条件 RMSE 均值 (小样本探索性)。"""
    keys_map = {
        "const": [],
        "slope": ["pre_act_slope_C_per_s"],
        "t0": ["t0_C"],
        "t0+slope": ["t0_C", "pre_act_slope_C_per_s"],
        "t0+cpu+gpu": ["t0_C", "cpuss0_C", "gpu0_C"],
        "all": ["t0_C", "cpuss0_C", "gpu0_C", "pre_act_slope_C_per_s"],
    }
    err = np.array([t["rise_err_C"] for t in trials])
    conds = sorted(set(t["condition"] for t in trials))
    out = {}
    for name, keys in keys_map.items():
        maes, rmses, all_res = [], [], []
        for c in conds:
            te = [i for i, t in enumerate(trials) if t["condition"] == c]
            trn = [i for i, t in enumerate(trials) if t["condition"] != c]
            if not keys:
                pred = np.full(len(te), err[trn].mean())
            else:
                X = np.column_stack([np.ones(len(trn)),
                                     [[trials[i][k] for k in keys] for i in trn]])
                beta, *_ = np.linalg.lstsq(X, err[trn], rcond=None)
                Xt = np.array([[1.0] + [trials[i][k] for k in keys] for i in te])
                pred = Xt @ beta
            resid = err[te] - pred
            maes.append(float(np.abs(resid).mean()))
            rmses.append(float(np.sqrt((resid**2).mean())))
            all_res.extend(resid.tolist())
        out[name] = {"loco_mae_C": round(float(np.mean(maes)), 4),
                     "loco_rmse_pooled_C": round(float(np.sqrt(
                         np.mean(np.array(all_res)**2))), 4),
                     "loco_rmse_cond_mean_C": round(float(np.mean(rmses)), 4)}
    return out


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
    # 实验顺序 (联合回归的顺序协变量): manifest plan 索引。
    order_map = {}
    if args.stamp:
        mp = os.path.join(DATA, f"perf_hist_{args.stamp}_manifest.json")
        if os.path.exists(mp):
            man = json.load(open(mp))
            for i, pl in enumerate(man.get("plan", [])):
                order_map[f"{pl['condition']}_r{pl['rep']}"] = i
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
        state = vpm.thermal_state_at(d, mask, i0)  # 统一 gpuss 优先 (§9.2)
        has_g = "gpuss" in d and np.all(np.isfinite(d["gpuss"][mask]))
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
        # 完整温度轨迹特征 (第六轮 §4.3): rise 非负口径掩盖持续冷却。
        dts = {f"delta_T_{k}s_C": round(float(np.interp(t[i0] + k, t, q) - q[i0]), 3)
               for k in (5, 15, 30, 60)}
        dts["delta_T_end_C"] = round(float(q[iw[-1]] - q[i0]), 3)
        dts["min_delta_T_C"] = round(float(q[iw].min() - q[i0]), 3)
        dts["time_to_peak_s"] = round(float(t[iw][int(np.argmax(q[iw]))] - t[i0]), 1)
        rows.append({
            "trial": meta["name"], "condition": meta.get("condition"),
            "rep": meta.get("rep"), "order": order_map.get(meta["name"]),
            "t0_C": round(float(q[i0]), 3),
            "cpuss0_C": round(state[0], 2), "gpu0_C": round(state[1], 2),
            "gpu_source": "gpuss" if has_g else "skin",
            "cap0": float(mc_lvl[i0]),
            "start_mismatch": meta.get("start_mismatch", False),
            "pre_act_slope_C_per_s": round(float(q[i0] - q[i0 - 10]) / 10, 4),
            "rise_C": round(rise, 3), "pred_rise_C": round(pred_rise, 3),
            "rise_err_C": round(pred_rise - rise, 3),
            "drop_pp": round(drop, 2),
            "p_throttle": round(m["throttle_probability"], 4),
            "execution": act.get("execution"),
            **dts,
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
            "delta_T_60s_mean_C": round(float(np.mean(
                [r["delta_T_60s_C"] for r in rs])), 3),
            "min_delta_T_mean_C": round(float(np.mean(
                [r["min_delta_T_C"] for r in rs])), 3),
            "throttle_rate": round(float(np.mean([r["drop_pp"] > 0.5 for r in rs])), 3),
            "model_rise_err_mean_C": round(float(errs.mean()), 3),
            "model_rise_err_std_C": round(float(errs.std()), 3),
        }
    # 分支审计 (§4.2): 补稳是否把各条件都带到冷却末端。
    slopes = np.array([r["pre_act_slope_C_per_s"] for r in rows])
    branch = {"n_heating": int((slopes > 0.005).sum()),
              "n_cooling": int((slopes < -0.005).sum()),
              "n_quasi_steady": int((np.abs(slopes) <= 0.005).sum()),
              "slope_max": round(float(slopes.max()), 4),
              "slope_min": round(float(slopes.min()), 4),
              "slope_mean": round(float(slopes.mean()), 5),
              "by_condition_mean": {c: round(float(np.mean(
                  [r["pre_act_slope_C_per_s"] for r in rs])), 4)
                  for c, rs in sorted(conds.items())}}
    # 偏置审计 (§4.3)。
    rises = np.array([r["rise_C"] for r in rows])
    preds = np.array([r["pred_rise_C"] for r in rows])
    probs = np.array([r["p_throttle"] for r in rows])
    y = np.array([1.0 if r["drop_pp"] > 0.5 else 0.0 for r in rows])
    bias = {"meas_rise_mean_C": round(float(rises.mean()), 3),
            "pred_rise_mean_C": round(float(preds.mean()), 3),
            "mean_bias_C": round(float((preds - rises).mean()), 3),
            "model_p_mean": round(float(probs.mean()), 4),
            "actual_throttle_rate": round(float(y.mean()), 3),
            "brier_score": round(float(np.mean((probs - y)**2)), 4)}
    # 残差-特征相关 (M2 特征筛选依据)。
    feats = {}
    if len(rows) >= 5:
        err = preds - rises
        for k in ("pre_act_slope_C_per_s", "cpuss0_C", "gpu0_C", "t0_C"):
            x = np.array([r[k] for r in rows])
            feats[k] = round(float(np.corrcoef(x, err)[0, 1]), 3) \
                if x.std() > 1e-9 else None
    # 初态匹配子集 (四分位窗, 保留旧口径供对照) + 跨条件最近邻配对。
    matched, nn_pairs = {}, {}
    t0_adj, joint = {}, {}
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
        # 最近邻配对 (§9.4): 条件间按 t0 贪心最近邻 (容差 0.1°C),
        # 报告配对差均值与 n — 比四分位窗更严格的逐一匹配。
        cl = sorted(conds)
        for ia in range(len(cl)):
            for ib in range(ia + 1, len(cl)):
                a, b = list(conds[cl[ia]]), list(conds[cl[ib]])
                diffs, used = [], set()
                for ra in sorted(a, key=lambda r: r["t0_C"]):
                    cands = [(abs(ra["t0_C"] - rb["t0_C"]), j)
                             for j, rb in enumerate(b)
                             if j not in used and abs(ra["t0_C"] - rb["t0_C"]) <= 0.1]
                    if cands:
                        _, j = min(cands)
                        used.add(j)
                        diffs.append(ra["rise_C"] - b[j]["rise_C"])
                if diffs:
                    nn_pairs[f"{cl[ia]} - {cl[ib]}"] = {
                        "n_pairs": len(diffs),
                        "mean_diff_C": round(float(np.mean(diffs)), 3),
                        "std_diff_C": round(float(np.std(diffs)), 3)}
        # t0 线性调整 (保留旧口径)。
        b1, a1 = np.polyfit(t0s, rises, 1)
        res = rises - (a1 + b1 * t0s)
        t0_adj = {"rise_t0_slope_C_per_C": round(float(b1), 3),
                  "by_condition": {c: round(float(np.mean(
                      [res[i] for i, r in enumerate(rows)
                       if r["condition"] == c])), 3)
                      for c in sorted(conds)}}
        # 联合回归 (§9.4): rise ~ t0 + order + 条件哑变量 (基准=A)。
        cs = sorted(conds)
        base = cs[0]
        X, names = [], ["intercept", "t0_C", "order"]
        for r in rows:
            row = [1.0, r["t0_C"], float(r["order"] if r["order"] is not None else 0)]
            names_row = [f"cond_{c}" for c in cs[1:]]
            row += [1.0 if r["condition"] == c else 0.0 for c in cs[1:]]
            X.append(row)
        names += [f"cond_{c}" for c in cs[1:]]
        X = np.array(X)
        beta, *_ = np.linalg.lstsq(X, rises, rcond=None)
        resid = rises - X @ beta
        dof = max(len(rows) - X.shape[1], 1)
        s2 = float(resid @ resid) / dof
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        joint = {"baseline_condition": base,
                 "coefficients": {n: {"beta": round(float(b), 4),
                                      "se": round(float(s), 4)}
                                  for n, b, s in zip(names, beta, se)},
                 "resid_std_C": round(float(np.sqrt(s2)), 4)}
    # LOCO 消融 + 最大温升单样本敏感性 (§五)。
    loco = loco_ablation(rows) if len(rows) >= 10 else {}
    sens = {}
    if len(rows) >= 10:
        imax = int(np.argmax(rises))
        for label, sub in (("all", rows),
                           (f"exclude_{rows[imax]['trial']}",
                            [r for i, r in enumerate(rows) if i != imax])):
            e2 = np.array([r["rise_err_C"] for r in sub])
            sens[label] = {
                "n": len(sub),
                "corr_t0_err": round(float(np.corrcoef(
                    [r["t0_C"] for r in sub], e2)[0, 1]), 3),
                "corr_slope_err": round(float(np.corrcoef(
                    [r["pre_act_slope_C_per_s"] for r in sub], e2)[0, 1]), 3)}
    out = {"experiment": "Exp2.1 thermal history", "n_trials": len(rows),
           "lag_s": args.lag, "by_condition": summary,
           "branch_audit": branch, "bias_audit": bias,
           "residual_feature_corr": feats,
           "matched_subset": matched, "nearest_neighbor_pairs": nn_pairs,
           "t0_adjusted_history_effect": t0_adj, "joint_regression": joint,
           "loco_residual_correction": loco, "max_rise_sensitivity": sens,
           "trials": rows,
           "note": "M1=当前多域瞬时初态模型; rise_err>0=模型偏热分支; "
                   "rise=max-q0 非负口径, 持续冷却看 delta_T/min_delta_T; "
                   "branch_audit 检验补稳是否抹平分支差异; "
                   "hist23 采集早于执行日志修复 (§9.1), execution=null, "
                   "实际 tokens/TPS 一致性须后续采集核实"}
    op = os.path.join(RESULTS, "perf_hist_analysis.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[hist-analysis] {len(rows)} trials → {op}")
    for c, s in summary.items():
        print(f"  {c:16s} n={s['n']} t0={s['t0_mean_C']:.2f}±{s['t0_spread_C']:.2f} "
              f"rise={s['rise_mean_C']:.3f}±{s['rise_std_C']:.3f} "
              f"dT60={s['delta_T_60s_mean_C']:+.3f} "
              f"throttle={s['throttle_rate']:.0%} "
              f"model_err={s['model_rise_err_mean_C']:+.3f}°C")
    print(f"  分支审计: {branch['n_heating']}升/{branch['n_cooling']}冷/"
          f"{branch['n_quasi_steady']}稳 slope_mean={branch['slope_mean']}")
    print(f"  偏置审计: {bias}")
    print(f"  残差-特征相关: {feats}")
    if nn_pairs:
        print(f"  最近邻配对 (tol 0.1°C):")
        for k, v in nn_pairs.items():
            print(f"    {k:36s} n={v['n_pairs']} diff={v['mean_diff_C']:+.3f}"
                  f"±{v['std_diff_C']:.3f}")
    if joint:
        print(f"  联合回归 (基准 {joint['baseline_condition']}):")
        for n, c in joint["coefficients"].items():
            print(f"    {n:22s} beta={c['beta']:+.4f} ± {c['se']:.4f}")
    if loco:
        print(f"  LOCO 残差校正:")
        for n, v in loco.items():
            print(f"    {n:14s} MAE={v['loco_mae_C']:.3f} "
                  f"RMSE_pooled={v['loco_rmse_pooled_C']:.3f}")
    if sens:
        print(f"  单样本敏感性: {sens}")


if __name__ == "__main__":
    main()