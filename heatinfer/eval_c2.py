#!/usr/bin/env python3
"""C2 统一评价入口 (最终攻关计划 Phase 0.4)。

用法:
  python3 eval_c2.py --split development            # 开发集 h1+v2+rank+hist23
  python3 eval_c2.py --split development --ablation # 追加 M1 动力学消融
  python3 eval_c2.py --split heldout --freeze       # h2 冻结独立验证

development 编排:
  1. 数据有效性报告 (trial_quality 全批次: 硬排除/探索性/软标注);
  2. 回归门控 (test_perf_headroom / test_perf_risk / test_c2_invariants /
     test_c2_risk, 任一失败则验收不通过);
  3. validate_perf_models (h1+v2, 恒 --freeze: 开发评价不写回正式参数);
  4. r6_event_classification → c2_event_report.json;
  5. r6_risk_baselines → c2_risk_report.json;
  6. fit_c2_residual (Phase 1 M0-M3 嵌套CV) → perf_residual_params.json;
  7. c2_event_diagnosis (Phase 2 E1/E2/E3+条件阈值) → c2_event_diagnosis.json;
  8. fit_c2_risk (Phase 3 P0/P1/P2 样本外校准) → perf_risk_params.json;
  9. c2_decision_eval (Phase 4 双约束+9基线, P1 主评+P2 消融+
     --record-selection 决策层选型) → c2_decision_report.json;
  10. freeze_c2 (Phase 6 接口管线一致性+延迟P95+manifest) →
      c2_model_manifest.json / c2_freeze_report.json;
  11. --ablation 时 r6_ablation → c2_ablation_report.json;
  12. 聚合 c2_development_report.json。
heldout 要求 --freeze; h2 数据缺失时输出 awaiting_collection 状态 (不报错),
供 Phase 5 采集后重跑。所有子报告同时保留原始 perf_* 文件以便溯源。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
import perf_headroom as ph  # noqa: E402
import validate_perf_models as vpm  # noqa: E402

BATCHES = {
    "h1": "perf_traj_*_h1_phases.json",
    "v2": "perf_traj_*_v2_phases.json",
    "rank_r1": "perf_rank_*_phases.json",
    "hist23": "perf_hist_*_hist23_phases.json",
    "h2": "perf_traj_*_h2_phases.json",
    "h2rank": "perf_h2rank_*_phases.json",
    "h2cpu": "perf_h2cpu_*_phases.json",
}
TESTS = ["test_perf_headroom.py", "test_perf_risk.py",
         "test_c2_invariants.py", "test_c2_risk.py"]


def run_script(name, extra=()):
    """子进程运行同目录脚本 (各脚本 ROOT 由 __file__ 推导, cwd 无关)。"""
    cmd = [sys.executable, os.path.join(HERE, name), *extra]
    print(f"\n[eval_c2] >>> {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE)
    dt = time.time() - t0
    print(f"[eval_c2] <<< {name} exit={r.returncode} ({dt:.1f}s)", flush=True)
    return r.returncode, dt


def data_quality_report(levels):
    """全批次 trial_quality 汇总 (Phase 0.3 统一数据有效性)。"""
    out = {}
    for batch, pattern in BATCHES.items():
        trajs = vpm.discover_test_trajs(os.path.join(DATA, pattern))
        entries, flag_hist = [], {}
        for csv_path, ph_path in trajs:
            d, mask, meta = vpm.load_traj(csv_path, ph_path)
            q = vpm.trial_quality(meta, d, mask, levels)
            entries.append({"name": meta.get("name", os.path.basename(csv_path)),
                            "valid": q["valid"],
                            "exploratory_only": q["exploratory_only"],
                            "flags": q["flags"],
                            "act_s_actual": q["act_s_actual"]})
            for fl in q["flags"]:
                key = fl.split("=")[0]
                flag_hist[key] = flag_hist.get(key, 0) + 1
        out[batch] = {"n_trials": len(trajs),
                      "n_valid": sum(e["valid"] for e in entries),
                      "n_exploratory": sum(e["exploratory_only"] for e in entries),
                      "flag_histogram": flag_hist, "trials": entries}
        print(f"[eval_c2] quality {batch:8s}: {out[batch]['n_valid']}/"
              f"{len(trajs)} valid, {out[batch]['n_exploratory']} exploratory, "
              f"flags={flag_hist}", flush=True)
    return out


def copy_report(src_name, dst_name, split):
    src = os.path.join(RESULTS, src_name)
    if not os.path.exists(src):
        return None
    with open(src) as f:
        data = json.load(f)
    data["generated_by"] = "eval_c2.py"
    data["split"] = split
    dst = os.path.join(RESULTS, dst_name)
    with open(dst, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return dst


def regression_gates(skip=False):
    if skip:
        return {"skipped": True}
    res = {}
    for t in TESTS:
        rc, dt = run_script(t)
        res[t] = {"pass": rc == 0, "seconds": round(dt, 1)}
    return res


def development(args):
    params = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
    quality = data_quality_report(params["levels"])
    gates = regression_gates(args.skip_tests)

    # h1+v2 统一开发评价; 恒 --freeze (开发评价不写回正式参数)。
    # 轨迹用开发白名单 (禁 perf_traj_* 泛 glob 拾取 h2 held-out)。
    rc_val, _ = run_script(
        "validate_perf_models.py",
        ["--test-glob", *[os.path.join(DATA, p) for p in vpm.DEV_TRAJ_PATTERNS],
         "--freeze", "--out", os.path.join(RESULTS, "perf_model_comparison.json")])
    rc_ev, _ = run_script("r6_event_classification.py")
    rc_risk, _ = run_script("r6_risk_baselines.py")
    # Phase 1-4 管线 (顺序依赖: 残差→事件诊断→概率校准→决策评价)。
    rc_resid, _ = run_script("fit_c2_residual.py")
    rc_diag, _ = run_script("c2_event_diagnosis.py")
    rc_cal, _ = run_script("fit_c2_risk.py")
    rc_dec, _ = run_script("c2_decision_eval.py")
    rc_dec2, _ = run_script(
        "c2_decision_eval.py",
        ["--risk-model", "P2", "--out",
         os.path.join(RESULTS, "c2_decision_p2_ablation_report.json")])
    rc_sel, _ = run_script("c2_decision_eval.py", ["--record-selection"])
    # Phase 6 冻结验证 (回归门控已在本入口跑过, 不重复跑测试)。
    rc_freeze, _ = run_script("freeze_c2.py", ["--skip-tests"])
    rc_ab = None
    if args.ablation:
        rc_ab, _ = run_script("r6_ablation.py")

    ev_path = copy_report("perf_r6_event_classification.json",
                          "c2_event_report.json", "development")
    risk_path = copy_report("perf_r6_risk.json",
                            "c2_risk_report.json", "development")
    ab_path = (copy_report("perf_r6_ablation.json",
                           "c2_ablation_report.json", "development")
               if args.ablation else None)
    resid_path = copy_report("perf_residual_fit.json",
                             "c2_residual_report.json", "development")
    diag_path = copy_report("c2_event_diagnosis.json",
                            "c2_event_diagnosis_report.json", "development")
    cal_path = copy_report("c2_risk_calibration_report.json",
                           "c2_risk_calibration_report.json", "development")
    dec_path = os.path.join(RESULTS, "c2_decision_report.json")
    dec2_path = os.path.join(RESULTS, "c2_decision_p2_ablation_report.json")

    cmp_path = os.path.join(RESULTS, "perf_model_comparison.json")
    comparison = json.load(open(cmp_path)) if os.path.exists(cmp_path) else {}
    summary_b = comparison.get("summary_b_rc_pipeline", {})
    ranking = comparison.get("summary_ranking_multi", {})
    # 低挡位零匹配告警透传 (Phase 2 核心验收信号)。
    alerts = []
    if ev_path:
        ev = json.load(open(ev_path))
        for batch, cats in ev.get("by_batch", {}).items():
            for cat, entry in cats.items():
                if entry.get("low_gear_zero_match_alert"):
                    alerts.append(f"{batch}/{cat}")
    tests_pass = gates.get("skipped") or all(v["pass"] for v in gates.values())
    # Phase 1-4 验收透传 (各报告 acceptance 块)。
    def _acc(p):
        if p and os.path.exists(p):
            return json.load(open(p)).get("acceptance")
        return None
    resid_rep = json.load(open(resid_path)) if resid_path else {}
    cal_rep = json.load(open(cal_path)) if cal_path else {}
    dec_rep = json.load(open(dec_path)) if os.path.exists(dec_path) else {}
    dec2_rep = json.load(open(dec2_path)) if os.path.exists(dec2_path) else {}
    risk_params_p = os.path.join(RESULTS, "perf_risk_params.json")
    risk_params = (json.load(open(risk_params_p))
                   if os.path.exists(risk_params_p) else {})
    phase14 = {
        "residual_chosen": resid_rep.get("chosen_model"),
        "residual_acceptance": _acc(resid_path),
        "risk_calibration_chosen": cal_rep.get("selection", {}).get("chosen"),
        "risk_invariants": cal_rep.get("invariants"),
        "decision_layer_chosen": risk_params.get("decision_layer_chosen"),
        "decision_acceptance_p1": dec_rep.get("acceptance"),
        "decision_acceptance_p2": dec2_rep.get("acceptance"),
        "freeze_verification": (json.load(open(os.path.join(
            RESULTS, "c2_freeze_report.json")))
            if os.path.exists(os.path.join(RESULTS, "c2_freeze_report.json"))
            else None),
    }
    out = {
        "experiment": "C2 development evaluation (unified entry)",
        "split": "development", "freeze": True,
        "data_quality": quality,
        "regression_gates": gates,
        "subprocess_exit": {"validate_perf_models": rc_val,
                            "r6_event_classification": rc_ev,
                            "r6_risk_baselines": rc_risk,
                            "fit_c2_residual": rc_resid,
                            "c2_event_diagnosis": rc_diag,
                            "fit_c2_risk": rc_cal,
                            "c2_decision_eval": rc_dec,
                            "c2_decision_eval_p2": rc_dec2,
                            "c2_decision_record_selection": rc_sel,
                            "freeze_c2": rc_freeze,
                            "r6_ablation": rc_ab},
        "model_comparison_summary": {
            "selected_model": comparison.get("selected_model"),
            "n_test_trajectories": comparison.get("n_test_trajectories"),
            "temp_rmse_by_horizon_C": summary_b.get("temp_rmse_by_horizon_C"),
            "throttle_event_by_horizon_micro":
                summary_b.get("throttle_event_by_horizon_micro"),
            "ranking_accuracy": ranking.get("action_ranking_accuracy"),
            "n_ranking_pairs": ranking.get("n_pairs"),
            "safe_action_selection": ranking.get("safe_action_selection"),
            "data_quality_block": ranking.get("data_quality"),
        },
        "reports": {"model_comparison": cmp_path, "event": ev_path,
                    "risk": risk_path, "ablation": ab_path,
                    "residual": resid_path, "event_diagnosis": diag_path,
                    "risk_calibration": cal_path, "decision": dec_path,
                    "decision_p2_ablation": dec2_path},
        "phase1_4_summary": phase14,
        "low_gear_zero_match_alerts": alerts,
        "acceptance": {
            "regression_all_pass": bool(tests_pass),
            "all_subprocess_ok": all(rc in (0, None) for rc in
                                   (rc_val, rc_ev, rc_risk, rc_resid, rc_diag,
                                    rc_cal, rc_dec, rc_dec2, rc_sel, rc_freeze,
                                    rc_ab)),
            "note": ("Phase 0 验收: 回归全过+接口一致+前缀因果+概率单调+"
                     "暂停增量为零+无泄漏 (test_c2_invariants/risk 门控); "
                     "温度/事件/概率指标达标判定见 Phase 1-3 报告"),
        },
    }
    op = os.path.join(RESULTS, "c2_development_report.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[eval_c2] development DONE → {op}", flush=True)
    print(f"[eval_c2] acceptance={out['acceptance']} alerts={alerts}", flush=True)
    return 0 if out["acceptance"]["all_subprocess_ok"] and tests_pass else 1


def heldout(args):
    if not args.freeze:
        print("[eval_c2] heldout 必须 --freeze (冻结模型独立验证)", flush=True)
        return 2
    params = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
    quality = data_quality_report(params["levels"])
    h2 = vpm.discover_test_trajs(os.path.join(DATA, BATCHES["h2"]))
    op = os.path.join(RESULTS, "c2_h2_heldout_report.json")
    if not h2:
        out = {"experiment": "C2 h2 held-out evaluation", "split": "heldout",
               "freeze": True, "status": "awaiting_collection",
               "data_quality": quality,
               "note": ("h2 数据未采集 (Phase 5: 7 轨迹 + 45 动作试验 + "
                        "前台组合); 采集后重跑 eval_c2.py --split heldout "
                        "--freeze。禁选择性删数据。")}
        with open(op, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[eval_c2] heldout awaiting_collection → {op}", flush=True)
        return 0
    rc_val, _ = run_script(
        "validate_perf_models.py",
        ["--test-glob", os.path.join(DATA, BATCHES["h2"]), "--freeze",
         "--out", os.path.join(RESULTS, "perf_model_comparison_h2.json")])
    # B 段: 冻结决策层 (获选模型) 在 h2 临界初态 45 trials 上独立验证。
    risk = json.load(open(os.path.join(RESULTS, "perf_risk_params.json")))
    dec_model = risk.get("decision_layer_chosen", risk["chosen"])
    h2rank = glob.glob(os.path.join(DATA, BATCHES["h2rank"]))
    rc_dec, dec_rep = None, None
    if h2rank:
        rc_dec, _ = run_script(
            "c2_decision_eval.py",
            ["--rank-glob", os.path.join(DATA, BATCHES["h2rank"]),
             "--risk-model", dec_model, "--out",
             os.path.join(RESULTS, "c2_decision_h2_report.json")])
        dec_rep = json.load(open(os.path.join(
            RESULTS, "c2_decision_h2_report.json")))
    # C 段: 前台自身温升/降档 vs 后台增量 (描述性分离, 不混入决策验收)。
    cpu_sum = []
    for ph_path in sorted(glob.glob(os.path.join(DATA, BATCHES["h2cpu"]))):
        csv_path = ph_path.replace("_phases.json", ".csv")
        if not os.path.exists(csv_path):
            continue
        meta = json.load(open(ph_path))
        d = np.genfromtxt(csv_path, delimiter=",", names=True)
        act = next((p for p in meta["phases"]
                    if p["name"].startswith("act_")), None)
        if act is None:
            continue
        m = (d["uptime"] >= act["start"]) & (d["uptime"] <= act["end"])
        q = d["quiet"][m] / 1000.0
        # cap 列是 kHz 原始值, 须除各自硬件上限归一化 (与 load_sweep 同口径)。
        pcts = []
        for capk, hwk in (("cpu0_cap", "cpu0_hw"), ("cpu4_cap", "cpu4_hw"),
                          ("cpu7_cap", "cpu7_hw")):
            hw = d[hwk][m]
            ok = np.isfinite(hw) & (hw > 0)
            pcts.append(d[capk][m][ok] / hw[ok] * 100.0)
        caps = np.concatenate(pcts) if pcts else np.array([])
        cpu_sum.append({
            "name": meta["name"], "gear": meta["params"]["sleep_ms"],
            "act_start_C": meta.get("act_start_temp_C"),
            "act_end_C": round(float(q[-1]), 3) if len(q) else None,
            "rise_C": round(float(q[-1] - q[0]), 3) if len(q) else None,
            "min_cap_pct": round(float(caps.min()), 2) if len(caps) else None})
    out = {"experiment": "C2 h2 held-out evaluation", "split": "heldout",
           "freeze": True, "status": "evaluated",
           "n_h2_trajectories": len(h2), "data_quality": quality,
           "validate_exit": rc_val,
           "model_comparison": os.path.join(
               RESULTS, "perf_model_comparison_h2.json"),
           "decision_h2": {"risk_model": dec_model, "exit": rc_dec,
                           "acceptance": (dec_rep or {}).get("acceptance"),
                           "strategies": (dec_rep or {}).get("strategies"),
                           "report": os.path.join(
                               RESULTS, "c2_decision_h2_report.json")},
           "cpu_foreground_h2": cpu_sum}
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[eval_c2] heldout DONE → {op}", flush=True)
    ok = rc_val == 0 and (rc_dec is None or rc_dec == 0)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["development", "heldout"])
    ap.add_argument("--ablation", action="store_true",
                    help="development 追加 M1 动力学消融 (r6_ablation)")
    ap.add_argument("--freeze", action="store_true",
                    help="冻结模型评价 (heldout 必需; development 恒冻结)")
    ap.add_argument("--skip-tests", action="store_true",
                    help="跳过回归门控 (仅调试用, 验收报告须含门控)")
    args = ap.parse_args()
    if args.split == "development":
        sys.exit(development(args))
    sys.exit(heldout(args))


if __name__ == "__main__":
    main()