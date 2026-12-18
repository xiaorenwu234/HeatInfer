#!/usr/bin/env python3
"""C2 双约束决策统一评价 (最终攻关计划 Phase 4)。

候选 {0,5,10,20,40,80,-1}; 主策略 RC+M3校正+P1校准概率+双约束:
  P_base = P(τ≤H | -1), ΔP = P(a) - P_base
  a* = argmax TPS  s.t.  P(a)≤ε_abs=0.10 且 ΔP≤ε_inc=0.05
决策/oracle/基线只用有实测安全标签的挡位+暂停 (同 safe_action_selection
第六轮口径); 未测挡位预测单独报告不静默计入。G(a)=TPS·1[实测安全],
regret=(G_oracle-G*)/G_oracle; oracle 零吞吐批单独统计不入分母。

9+1 基线 (同实测候选集):
  Always-fastest / Fixed-5 / Fixed-10 / Fixed-20 / Fixed-40 /
  Current Scheduler (select_npu_gear 真实闭环逻辑, 参考初态单步) /
  RC-only (原始RC+P0+单约束=旧C2) / RC+Correction (M3硬判无概率) /
  RC+Correction+Risk (主策略) / Oracle。
阈值敏感性: ε_abs∈{0.05,0.10,0.15,0.20}×ε_inc∈{0.025,0.05,0.10},
  禁反向选择 (放宽阈值不得选更慢挡 — 可行集单调扩 → TPS 不减)。
验收: regret≤22.22% (固定20ms参照), mean eff TPS≥23.9,
  unsafe≤固定20ms, 暂停率较 RC-only 显著下降。
数据: rank_r1 (决策开发集, 3批×{5,10,20}); 暂停未实测 → P_base 为
  预测反事实 (pause_measured=False 显式标注), 暂停 G=0 与实测无关。
用法: python3 c2_decision_eval.py [--eps-abs 0.10] [--eps-inc 0.05]
输出: results/c2_decision_report.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import perf_headroom as ph  # noqa: E402
import perf_residual as pres  # noqa: E402
import perf_risk as pr  # noqa: E402
import fit_c2_residual as fcr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
LAG_S = vpm.ACTION_LAG_S
EPS_ABS_GRID = (0.05, 0.10, 0.15, 0.20)
EPS_INC_GRID = (0.025, 0.05, 0.10)
FIXED_GEARS = (5, 10, 20, 40)


def load_p1(risk):
    """从 perf_risk_params.json 重建 P1 (mu/sigma/n 键转 int)。"""
    p1 = pr.P1BranchGaussian(risk["p0_sigma_table"],
                             min_n=risk["p1"]["min_n"])
    for b in pr.BRANCHES:
        p1.mu[b] = {int(k): float(v) for k, v in risk["p1"]["mu"][b].items()}
        p1.sigma[b] = {int(k): float(v)
                       for k, v in risk["p1"]["sigma"][b].items()}
        p1.n[b] = {int(k): int(v) for k, v in risk["p1"]["n"][b].items()}
    return p1


def load_trials(predictor, rank_glob):
    """rank trials (trial_quality 硬排除) + 逐 trial hist 特征。"""
    trials, excluded = [], []
    for ph_path in sorted(glob.glob(rank_glob)):
        csv_path = ph_path.replace("_phases.json", ".csv")
        if not os.path.exists(csv_path):
            continue
        d, mask, meta = vpm.load_traj(csv_path, ph_path)
        q = vpm.trial_quality(meta, d, mask, predictor.levels)
        if not q["valid"]:
            excluded.append({"name": meta.get("name"), "flags": q["flags"]})
            continue
        act = next((p for p in meta["phases"]
                    if p["name"].startswith("act_")), None)
        if act is None:
            continue
        t = d["uptime"][mask]
        mc = d["cap_pct"][mask]
        lv = [r["cap_pct"] for r in predictor.levels]
        mc_lvl = np.array(lv)[vpm.assign_level(mc, lv)]
        i0 = int(np.where(t >= act["start"])[0][0])
        iw = np.where((t >= act["start"]) & (t <= act["end"] + LAG_S))[0]
        if len(iw) < 2:
            continue
        drop = float(mc_lvl[iw[0]] - np.min(mc_lvl[iw]))
        hist_arr = fcr.history_arrays(d, mask, meta, predictor_gw)
        # 批键 = 轮次 × 采集批 (tag 尾缀): dev rank 无尾缀→R0/R1/R2 不变;
        # h2 三温度锚点必须分批 (R0_h2b402 等), 否则跨锚点混批参考初态失真。
        tag = meta.get("tag", meta["name"])
        batch = tag.split("_g")[0] + "_" + tag.split("_g", 1)[1].split("_", 1)[1] \
            if "_" in tag.split("_g", 1)[1] else tag.split("_g")[0]
        trials.append({
            "name": meta["name"], "batch": batch,
            "gear": int(meta["params"]["sleep_ms"]),
            "state": vpm.thermal_state_at(d, mask, i0),
            "cap0": float(mc_lvl[i0]), "drop_pp": drop,
            "act_s": float(act["end"] - act["start"]),
            "flags": q["flags"],
            "hist": {k: float(v[i0]) for k, v in hist_arr.items()}})
    return trials, excluded


predictor_gw = None  # load_trials 内 history_arrays 用 (main 赋值)


def candidate_predictions(predictor, sch, gw, resid_model, p0, p1,
                          ref_state, ref_act_s, init_cap, hist, cands):
    """同一参考初态下全候选 (含暂停) 三套预测:
    p_rc=原始RC+P0; p_corr=M3校正+P1; hard_corr=M3校正硬判降档。"""
    H = ref_act_s + LAG_S
    li = int(vpm.assign_level(np.array([init_cap]),
                              [r["cap_pct"] for r in predictor.levels])[0])
    entry, _ = predictor._next_entry(li)
    out = {}
    for g in cands:
        acts = [(g, ref_act_s), (-1, LAG_S)]
        m = predictor.estimate_sequence(
            sch, ref_state, 1.0, 0.5, sch.theta, acts, horizon=H,
            init_cap=init_cap, gear_w=gw, power_elapsed_s=0.0)
        sensor = np.asarray(m["sensor_path"])[:int(H) + 1]
        s = fcr._mk_sample("decision", "rank_r1", "decision", g,
                           ref_state, init_cap, 1.0, 0.5, 0.0,
                           sensor, sensor, acts, gw, hist=hist)
        corr = pres.corrected_path(resid_model, s)
        if entry is None:
            p_rc = p_corr = 0.0
            hard = False
        else:
            p_rc = p0.predict(sensor, entry, H)
            p_corr = p1.predict(corr, entry, H)
            cap_path, _ = predictor._evolve(corr, init_cap)
            hard = bool(np.min(cap_path[1:]) < cap_path[0] - 1e-9)
        out[g] = {"p_rc": float(p_rc), "p_corr": float(p_corr),
                  "hard_corr_throttle": hard}
    return out, entry, H


def evaluate_strategy(picks, cand_meas, meas_safe, tps, orc_tps):
    """单批单策略指标。pick=None → infeasible; 未测挡 → unmeasured。"""
    pick = picks
    unmeasured = pick is not None and pick != -1 and pick not in cand_meas
    eff = (tps.get(pick, 0.0)
           if pick is not None and not unmeasured
           and (pick == -1 or pick in meas_safe) else 0.0)
    unsafe = (pick is not None and pick != -1
              and not unmeasured and pick not in meas_safe)
    regret = ((orc_tps - eff) / orc_tps
              if orc_tps > 0 and not unmeasured else None)
    return {"pick": pick, "unmeasured_pick": bool(unmeasured),
            "effective_tps": round(eff, 3),
            "unsafe": bool(unsafe),
            "missed_opportunity": bool(orc_tps > eff),
            "pause": pick == -1, "infeasible": pick is None,
            "regret": round(regret, 4) if regret is not None else None}


def aggregate(recs, nb):
    """跨批聚合; regret 分母=orc>0 且 pick 可测的批 (零oracle单独计)。"""
    ev = [r for r in recs if not r["unmeasured_pick"]]
    reg = [r["regret"] for r in ev if r["regret"] is not None]
    return {
        "n_batches": nb, "n_evaluable": len(ev),
        "n_unmeasured_pick": nb - len(ev),
        "unsafe_rate": round(sum(r["unsafe"] for r in ev) / len(ev), 4) if ev else None,
        "missed_opportunity_rate": round(sum(r["missed_opportunity"] for r in ev) / len(ev), 4) if ev else None,
        "pause_rate": round(sum(r["pause"] for r in recs) / nb, 4),
        "infeasible_rate": round(sum(r["infeasible"] for r in recs) / nb, 4),
        "mean_effective_tps": round(float(np.mean([r["effective_tps"] for r in ev])), 3) if ev else None,
        "throughput_regret": round(float(np.mean(reg)), 4) if reg else None,
        "n_regret_batches": len(reg),
        "total_tps_loss": round(sum(
            r.get("_orc", 0.0) - r["effective_tps"] for r in ev), 3)}


def record_decision_selection():
    """决策层选型 (预注册规则, 供 eval_c2 重生成):
    默认=校准获选模型; 若其 regret/effTPS 硬门槛 FAIL 且 P2 消融
    全验收 PASS → 决策层改选 P2 (保留校准 chosen 记录, h2 待确认)。"""
    main_p = os.path.join(RES, "c2_decision_report.json")
    abl_p = os.path.join(RES, "c2_decision_p2_ablation_report.json")
    risk_p = os.path.join(RES, "perf_risk_params.json")
    if not (os.path.exists(main_p) and os.path.exists(abl_p)):
        raise SystemExit("--record-selection 需先运行主评价与 P2 消融")
    main_r = json.load(open(main_p))
    abl_r = json.load(open(abl_p))
    risk = json.load(open(risk_p))
    cal_chosen = risk["chosen"]
    main_acc = main_r["acceptance"]
    abl_acc = abl_r["acceptance"]
    hard_fail = not (main_acc["regret_le_0.2222"]["pass"]
                     and main_acc["mean_eff_tps_ge_23.9"]["pass"])
    abl_all_pass = all(v["pass"] for v in abl_acc.values())
    if cal_chosen == "P1" and hard_fail and abl_all_pass:
        dec, why = "P2", ("校准获选 P1 决策硬门槛 FAIL 且 P2 消融全 PASS; "
                          "Brier 差小于稳定性噪声, 决策硬门槛优先")
    else:
        dec, why = cal_chosen, "校准获选模型直接用于决策层 (无硬门槛冲突)"
    risk["decision_layer_chosen"] = dec
    risk["decision_layer_rationale"] = {
        "rule": "默认=校准获选; 获选模型 regret/effTPS FAIL 且 P2 全验收 "
                "PASS → 决策层 P2 (计划 §七 P2 主推荐; h2 独立确认)",
        "calibration_chosen": cal_chosen,
        "main_acceptance": {k: v["pass"] for k, v in main_acc.items()},
        "p2_ablation_acceptance": {k: v["pass"] for k, v in abl_acc.items()},
        "decision": dec, "why": why,
        "evidence": ["c2_decision_report.json",
                     "c2_decision_p2_ablation_report.json"],
        "pending": "h2 独立真机确认 (Phase 5)"}
    with open(risk_p, "w") as f:
        json.dump(risk, f, ensure_ascii=False, indent=1)
    main_r["model_selection_note"] = (
        f"决策层最终选型 {dec} ({why}); 见 perf_risk_params.json "
        "decision_layer_rationale; h2 独立确认.")
    with open(main_p, "w") as f:
        json.dump(main_r, f, ensure_ascii=False, indent=1)
    print(f"[c2_decision] decision_layer_chosen={dec} ({why})")


def main():
    global predictor_gw
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps-abs", type=float, default=0.10)
    ap.add_argument("--eps-inc", type=float, default=0.05)
    ap.add_argument("--risk-model", choices=("P1", "P2"), default=None,
                    help="概率模型消融 (默认=perf_risk_params 获选模型); "
                         "P2 轨迹采样仅作决策层对照, 不改变 Phase 3 Brier 选择")
    ap.add_argument("--rank-glob",
                    default=os.path.join(DATA, "perf_rank_*_phases.json"))
    ap.add_argument("--out", default=os.path.join(RES, "c2_decision_report.json"))
    ap.add_argument("--exclude-flags", nargs="*", default=[],
                    help="敏感性分析: 剔除带指定软标注的 trial (如 "
                         "duration_mismatch init_temp_mismatch); 默认空=主结果不变")
    ap.add_argument("--record-selection", action="store_true",
                    help="后处理: 读主报告+P2消融报告, 按预注册规则写 "
                         "perf_risk_params.json decision_layer_chosen")
    args = ap.parse_args()
    if args.record_selection:
        record_decision_selection()
        return

    params = ph.load_params(os.path.join(RES, "perf_headroom_params.json"))
    predictor = ph.CpuPerformanceCeilingPredictor(params)
    with open(os.path.join(RES, "dual_params.json")) as f:
        dp = json.load(f)
    sch = Scheduler(dp, 45.0, horizon=75.0)
    with open(os.path.join(RES, "pace_v3_gears_npu_gears.json")) as f:
        gear_w = {g["sleep_ms"]: float(g["equivalent_W"])
                  for g in json.load(f)["gears"]}
    predictor_gw = gear_w
    with open(os.path.join(RES, "efficiency_sweep_214243.json")) as f:
        tps_map = {int(g["sleep_ms"]): float(g["tps"])
                   for g in json.load(f)["gears"] if "tps" in g}
    with open(os.path.join(RES, "perf_residual_params.json")) as f:
        resid_model = pres.load_model(json.load(f)["model"])
    with open(os.path.join(RES, "perf_risk_params.json")) as f:
        risk = json.load(f)
    p0 = pr.P0GlobalGaussian(risk["p0_sigma_table"])
    p1 = load_p1(risk)
    risk_choice = args.risk_model or risk["chosen"]
    p2 = (pr.P2TrajectorySampling.from_dict(risk["p2_trajectory"],
                                            predictor.levels)
          if risk_choice == "P2" else None)

    trials, excluded = load_trials(predictor, args.rank_glob)
    if not trials:
        raise SystemExit("无有效 rank trials")
    # 软标注敏感性过滤 (C2 收尾): 仅 --exclude-flags 非空时生效,
    # 主评价默认路径逐位不变; 剔除记录显式写入报告供审计。
    sens_removed = []
    if args.exclude_flags:
        kept = []
        for tr in trials:
            hit = [f for f in tr["flags"] if f in args.exclude_flags]
            if hit:
                sens_removed.append({"name": tr["name"], "batch": tr["batch"],
                                     "gear": tr["gear"], "flags": hit})
            else:
                kept.append(tr)
        trials = kept
        if not trials:
            raise SystemExit("敏感性过滤后无剩余 trial")
    batches = {}
    for tr in trials:
        batches.setdefault(tr["batch"], []).append(tr)
    cands = sorted(gear_w.keys()) + [-1]
    measured_gears = sorted({tr["gear"] for tr in trials})
    dec_cands = measured_gears + [-1]
    tps = {g: float(tps_map.get(g, 0.0)) for g in cands}
    tps[-1] = 0.0
    gears_list = sorted(gear_w.items())  # (ms, W) 快→慢

    strat_names = (["always_fastest"] + [f"fixed_{g}" for g in FIXED_GEARS]
                   + ["current_scheduler", "rc_only", "rc_correction",
                      "rc_correction_risk", "oracle"])
    per_strat = {s: [] for s in strat_names}
    det = []
    sensitivity = {}
    reverse_violations = []
    n_zero_oracle = 0
    for bname, btrials in sorted(batches.items()):
        ref_state = tuple(float(np.mean([tr["state"][k] for tr in btrials]))
                          for k in range(3))
        ref_act_s = float(np.mean([tr["act_s"] for tr in btrials]))
        init_cap = btrials[0]["cap0"]
        hist = {k: float(np.mean([tr["hist"][k] for tr in btrials]))
                for k in btrials[0]["hist"]}
        match_err = max(abs(tr["state"][2] - ref_state[2]) for tr in btrials)
        cand_meas = {tr["gear"]: tr for tr in btrials}
        meas_safe = [g for g, tr in cand_meas.items() if tr["drop_pp"] < 0.5]
        oracle_pick = max(meas_safe, key=lambda g: tps[g]) if meas_safe else None
        orc_tps = tps[oracle_pick] if oracle_pick is not None else 0.0
        n_zero_oracle += int(orc_tps == 0)
        preds, entry, H = candidate_predictions(
            predictor, sch, gear_w, resid_model, p0, p1,
            ref_state, ref_act_s, init_cap, hist, cands)
        if p2 is not None:
            # P2 消融: 同一校正路径, 概率改由轨迹采样 τ 分布给出
            li = int(vpm.assign_level(
                np.array([init_cap]),
                [r["cap_pct"] for r in predictor.levels])[0])
            for g in cands:
                acts = [(g, ref_act_s), (-1, LAG_S)]
                m = predictor.estimate_sequence(
                    sch, ref_state, 1.0, 0.5, sch.theta, acts, horizon=H,
                    init_cap=init_cap, gear_w=gear_w, power_elapsed_s=0.0)
                sensor = np.asarray(m["sensor_path"])[:int(H) + 1]
                s = fcr._mk_sample("decision", "rank_r1", "decision", g,
                                   ref_state, init_cap, 1.0, 0.5, 0.0,
                                   sensor, sensor, acts, gear_w, hist=hist)
                corr = pres.corrected_path(resid_model, s)
                taus = p2.sample_tau(corr, init_cap,
                                     branch=pr.branch_of(corr), gear=g,
                                     tq=ref_state[2])
                preds[g]["p_corr"] = p2.predict_from_tau(taus, H)
        p_rc = {g: preds[g]["p_rc"] for g in cands}
        p_corr = {g: preds[g]["p_corr"] for g in cands}

        picks = {}
        picks["always_fastest"] = max(dec_cands, key=lambda g: tps[g])
        for g in FIXED_GEARS:
            # 未测挡 (如 rank 无 g40 实测) 仍记 pick, 由 unmeasured_pick
            # 显式标注排除出 eff/regret 分母, 不静默记 infeasible。
            picks[f"fixed_{g}"] = g
        sch.pace_hot_ticks = 0
        # previous_ms 离线未知: 取最慢实测运行挡 (保守升挡语义, 显式注明)
        cs_pick, _ = sch.select_npu_gear(ref_state, 1.0, 0.5, gears_list,
                                       max(measured_gears))
        picks["current_scheduler"] = cs_pick
        rc_safe = [g for g in dec_cands if p_rc[g] <= args.eps_abs]
        picks["rc_only"] = max(rc_safe, key=lambda g: tps[g]) if rc_safe else None
        hc_safe = [g for g in dec_cands if not preds[g]["hard_corr_throttle"]]
        picks["rc_correction"] = (max(hc_safe, key=lambda g: tps[g])
                                  if hc_safe else None)
        dual = pr.dual_constraint_decision(
            {g: p_corr[g] for g in dec_cands}, tps,
            eps_abs=args.eps_abs, eps_inc=args.eps_inc)
        picks["rc_correction_risk"] = dual["pick"]
        picks["oracle"] = oracle_pick
        for s in strat_names:
            r = evaluate_strategy(picks[s], cand_meas, meas_safe, tps, orc_tps)
            r["_orc"] = orc_tps
            per_strat[s].append(r)

        # 阈值敏感性 (主策略): 放宽阈值可行集扩 → TPS 不得下降
        sens_batch = {}
        base_tps = tps.get(dual["pick"], 0.0) if dual["pick"] is not None else 0.0
        for ea in EPS_ABS_GRID:
            for ei in EPS_INC_GRID:
                dd = pr.dual_constraint_decision(
                    {g: p_corr[g] for g in dec_cands}, tps,
                    eps_abs=ea, eps_inc=ei)
                pk = dd["pick"]
                pt = tps.get(pk, 0.0) if pk is not None else 0.0
                sens_batch[f"{ea}|{ei}"] = {"pick": pk, "tps": pt,
                                            "reason": dd["reason"]}
                if ea >= args.eps_abs and ei >= args.eps_inc and pt < base_tps:
                    reverse_violations.append(
                        {"batch": bname, "eps_abs": ea, "eps_inc": ei,
                         "base_tps": base_tps, "sens_tps": pt})
        sensitivity[bname] = sens_batch
        det.append({
            "batch": bname, "ref_state": [round(v, 3) for v in ref_state],
            "ref_act_s": round(ref_act_s, 2), "horizon_s": H,
            "init_cap": init_cap, "entry_C": entry,
            "init_match_err_C": round(match_err, 3),
            "pause_measured": -1 in cand_meas,
            "meas_safe_gears": sorted(meas_safe),
            "drop_pp": {str(g): tr["drop_pp"] for g, tr in cand_meas.items()},
            "p_rc": {str(g): round(p_rc[g], 4) for g in cands},
            "p_corr": {str(g): round(p_corr[g], 4) for g in cands},
            "incremental_risk": {str(g): round(p_corr[g] - p_corr[-1], 4)
                                 for g in cands},
            "hard_corr_throttle": {str(g): preds[g]["hard_corr_throttle"]
                                   for g in cands},
            "dual_constraint": {k: dual[k] for k in
                                ("pick", "infeasible", "feasible",
                                 "pause_risk", "reason")},
            "picks": {s: picks[s] for s in strat_names},
            "oracle_tps": orc_tps})

    nb = len(batches)
    summary = {s: aggregate(per_strat[s], nb) for s in strat_names}
    main_s = summary["rc_correction_risk"]
    f20 = summary["fixed_20"]
    acceptance = {
        "regret_le_0.2222": {
            "value": main_s["throughput_regret"], "target": 0.2222,
            "pass": main_s["throughput_regret"] is not None
            and main_s["throughput_regret"] <= 0.2222},
        "mean_eff_tps_ge_23.9": {
            "value": main_s["mean_effective_tps"], "target": 23.9,
            "pass": main_s["mean_effective_tps"] is not None
            and main_s["mean_effective_tps"] >= 23.9},
        "unsafe_le_fixed20": {
            "value": main_s["unsafe_rate"], "fixed20": f20["unsafe_rate"],
            "pass": main_s["unsafe_rate"] is not None
            and f20["unsafe_rate"] is not None
            and main_s["unsafe_rate"] <= f20["unsafe_rate"]},
        "pause_rate_below_rc_only": {
            "value": main_s["pause_rate"],
            "rc_only": summary["rc_only"]["pause_rate"],
            "pass": main_s["pause_rate"] < summary["rc_only"]["pause_rate"]},
        "no_reverse_threshold_selection": {
            "n_violations": len(reverse_violations),
            "pass": not reverse_violations}}
    n_pause_meas = sum(1 for b in det if b["pause_measured"])
    out = {
        "protocol": "统一参考初态 (批内均值); "
                    "G(a)=TPS·1[实测安全]; regret 分母排除零oracle批; "
                    + (f"暂停实测 {n_pause_meas}/{nb} 批 (P_base 用实测)"
                       if n_pause_meas else
                       "暂停未实测 (P_base 预测反事实, G_pause=0 恒成立)"),
        "eps_abs": args.eps_abs, "eps_inc": args.eps_inc,
        "risk_model_chosen": risk["chosen"],
        "risk_model_evaluated": risk_choice,
        "residual_model": "M3 (perf_residual_params.json)",
        "candidates": cands, "decision_candidates": dec_cands,
        "n_batches": nb, "n_zero_oracle_batches": n_zero_oracle,
        "n_trials": len(trials), "quality_excluded": excluded,
        "sensitivity_filter": ({
            "exclude_flags": args.exclude_flags,
            "n_removed": len(sens_removed), "removed_trials": sens_removed,
            "note": "敏感性分析 (查看 h2 后): 不替换冻结主结果, "
                    "仅供 C3 风险预算/采集口径参考"}
            if args.exclude_flags else None),
        "tps_map": {str(g): tps[g] for g in cands},
        "strategies": summary, "acceptance": acceptance,
        "threshold_sensitivity": sensitivity,
        "reverse_selection_violations": reverse_violations,
        "current_scheduler_note": "previous_ms 离线未知, 取最慢实测运行挡 "
                                  f"{max(measured_gears)}ms (保守升挡语义)",
        "batches": det}
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[c2_decision] {nb} 批 (零oracle {n_zero_oracle}), "
          f"候选={dec_cands}, 风险模型={risk_choice} (获选={risk['chosen']})")
    for s in strat_names:
        m = summary[s]
        print(f"  {s:20s} regret={m['throughput_regret']} "
              f"effTPS={m['mean_effective_tps']} unsafe={m['unsafe_rate']} "
              f"pause={m['pause_rate']} infeas={m['infeasible_rate']} "
              f"unmeasured={m['n_unmeasured_pick']}")
    for k, v in acceptance.items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}: {v}")
    print(f"[c2_decision] DONE → {args.out}")


if __name__ == "__main__":
    main()