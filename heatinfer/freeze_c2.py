#!/usr/bin/env python3
"""C2 冻结交付 (最终攻关计划 Phase 6 / §十)。

三件事:
1. 管线一致性: 冻结接口 predictor.evaluate_actions 在 rank_r1 各批
   参考初态上逐候选概率/硬判/选挡与已验证评价管线
   (c2_decision_eval.candidate_predictions + 决策层获选模型) 逐位一致。
2. 延迟预算: 7 候选 {0,5,10,20,40,80,-1} × horizon=60s 重复调用,
   P95 ≤ 100ms (计划 §6.3; P2 轨迹采样已向量化 sample_tau_fast,
   test_c2_risk R5 逐位等价回归保障)。
3. c2_model_manifest.json: commit/代码与参数哈希/训练数据清单/版本/
   特征/单位/网格/种子/选择依据 (含决策层 P2 选型 rationale)。

前置: eval_c2.py --split development 全管线已跑 (Phase 0-4 报告就绪)。
本脚本不拟合任何参数、不触设备。
用法: python3 freeze_c2.py [--bench-n 50] [--skip-tests]
输出: results/c2_model_manifest.json, results/c2_freeze_report.json
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import perf_headroom as ph  # noqa: E402
import perf_residual as pres  # noqa: E402
import perf_risk as pr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
import c2_decision_eval as cde  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
CORE = os.path.join(ROOT, "HeatInferCore")
CODE_FILES = [
    "perf_headroom.py", "perf_residual.py", "perf_risk.py",
    "fit_perf_model.py", "fit_c2_residual.py", "fit_c2_risk.py",
    "c2_event_diagnosis.py", "c2_decision_eval.py",
    "validate_perf_models.py", "eval_c2.py", "freeze_c2.py",
    "eval_h2_pipeline.py",
    "run_perf_trajectories.py", "run_perf_ranking.py", "run_perf_h2.py",
    "test_perf_headroom.py", "test_perf_risk.py",
    "test_c2_invariants.py", "test_c2_risk.py",
]
PARAM_FILES = [
    "perf_headroom_params.json", "perf_residual_params.json",
    "perf_risk_params.json", "dual_params.json",
    "pace_v3_gears_npu_gears.json", "efficiency_sweep_214243.json",
]
REPORT_FILES = [
    "c2_development_report.json", "c2_residual_report.json",
    "c2_event_diagnosis_report.json", "c2_risk_calibration_report.json",
    "c2_decision_report.json", "c2_decision_p2_ablation_report.json",
]
TEST_SCRIPTS = ["test_perf_headroom.py", "test_perf_risk.py",
                "test_c2_invariants.py", "test_c2_risk.py"]
BENCH_CANDS = [0, 5, 10, 20, 40, 80, -1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all():
    params = ph.load_params(os.path.join(RES, "perf_headroom_params.json"))
    predictor = ph.CpuPerformanceCeilingPredictor(params)
    sch = Scheduler(json.load(open(os.path.join(RES, "dual_params.json"))),
                    45.0, horizon=75.0)
    gear_w = {g["sleep_ms"]: float(g["equivalent_W"])
              for g in json.load(open(os.path.join(
                  RES, "pace_v3_gears_npu_gears.json")))["gears"]}
    tps_map = {int(g["sleep_ms"]): float(g["tps"])
               for g in json.load(open(os.path.join(
                   RES, "efficiency_sweep_214243.json")))["gears"]
               if "tps" in g}
    resid_model = pres.load_model(json.load(open(os.path.join(
        RES, "perf_residual_params.json")))["model"])
    risk = json.load(open(os.path.join(RES, "perf_risk_params.json")))
    p0 = pr.P0GlobalGaussian(risk["p0_sigma_table"])
    p1 = cde.load_p1(risk)
    p2 = pr.P2TrajectorySampling.from_dict(risk["p2_trajectory"],
                                           predictor.levels)
    dec_name = risk.get("decision_layer_chosen", risk["chosen"])
    dec_model = {"P0": p0, "P1": p1, "P2": p2}[dec_name]
    return dict(predictor=predictor, sch=sch, gear_w=gear_w, tps_map=tps_map,
                resid_model=resid_model, risk=risk, p0=p0, p1=p1, p2=p2,
                dec_name=dec_name, dec_model=dec_model)


def batch_refs(predictor, gear_w):
    """rank_r1 各批参考初态 (与 c2_decision_eval.main 完全同口径)。"""
    cde.predictor_gw = gear_w
    trials, excluded = cde.load_trials(
        predictor, os.path.join(DATA, "perf_rank_*_phases.json"))
    batches = {}
    for tr in trials:
        batches.setdefault(tr["batch"], []).append(tr)
    refs = []
    for bname, bt in sorted(batches.items()):
        refs.append({
            "batch": bname,
            "state": tuple(float(np.mean([tr["state"][k] for tr in bt]))
                           for k in range(3)),
            "act_s": float(np.mean([tr["act_s"] for tr in bt])),
            "init_cap": bt[0]["cap0"],
            "hist": {k: float(np.mean([tr["hist"][k] for tr in bt]))
                     for k in bt[0]["hist"]}})
    return refs, excluded


def parity_check(env, refs):
    """evaluate_actions vs 已验证评价管线: 逐候选概率/硬判/选挡一致。"""
    predictor, sch, gw = env["predictor"], env["sch"], env["gear_w"]
    cands = sorted(gw.keys()) + [-1]
    tps = {g: float(env["tps_map"].get(g, 0.0)) for g in cands}
    tps[-1] = 0.0
    recs, max_dp, pick_mismatch = [], 0.0, []
    for ref in refs:
        H = ref["act_s"] + cde.LAG_S
        preds, entry, _ = cde.candidate_predictions(
            predictor, sch, gw, env["resid_model"], env["p0"], env["p1"],
            ref["state"], ref["act_s"], ref["init_cap"], ref["hist"], cands)
        if env["dec_name"] == "P2":
            for g in cands:
                acts = [(g, ref["act_s"]), (-1, cde.LAG_S)]
                m = predictor.estimate_sequence(
                    sch, ref["state"], 1.0, 0.5, sch.theta, acts, horizon=H,
                    init_cap=ref["init_cap"], gear_w=gw, power_elapsed_s=0.0)
                sensor = np.asarray(m["sensor_path"])[:int(H) + 1]
                import fit_c2_residual as fcr
                s = fcr._mk_sample("decision", "rank_r1", "decision", g,
                                   ref["state"], ref["init_cap"], 1.0, 0.5,
                                   0.0, sensor, sensor, acts, gw,
                                   hist=ref["hist"])
                corr = pres.corrected_path(env["resid_model"], s)
                taus = env["p2"].sample_tau(corr, ref["init_cap"],
                                            branch=pr.branch_of(corr),
                                            gear=g, tq=ref["state"][2])
                preds[g]["p_corr"] = env["p2"].predict_from_tau(taus, H)
        res = predictor.evaluate_actions(
            sch, ref["state"], ref["hist"], (1.0, 0.5),
            [(g, ref["act_s"]) for g in cands], horizon=H,
            init_cap=ref["init_cap"], gear_w=gw,
            resid_model=env["resid_model"], risk_model=env["dec_model"],
            tps_map=tps, power_elapsed_s=0.0)
        dp = max(abs(res["per_candidate"][g]["throttle_probability"]
                     - preds[g]["p_corr"]) for g in cands)
        hard_ok = all(res["per_candidate"][g]["hard_throttle"]
                      == preds[g]["hard_corr_throttle"] for g in cands)
        dual = pr.dual_constraint_decision(
            {g: preds[g]["p_corr"] for g in cands}, tps)
        pick_ok = res["action"] == dual["pick"]
        max_dp = max(max_dp, dp)
        if not pick_ok:
            pick_mismatch.append({"batch": ref["batch"],
                                  "interface": res["action"],
                                  "pipeline": dual["pick"]})
        recs.append({"batch": ref["batch"], "max_abs_dp": round(dp, 10),
                     "hard_match": hard_ok, "pick_match": pick_ok,
                     "pick": res["action"]})
    ok = max_dp <= 1e-9 and not pick_mismatch and all(
        r["hard_match"] for r in recs)
    return {"pass": bool(ok), "max_abs_dp": max_dp,
            "pick_mismatches": pick_mismatch, "batches": recs}


def latency_bench(env, refs, n_calls):
    """7 候选 × 60s 全接口调用延迟 (含 RC+M3+迟滞+P2+双约束)。"""
    ref = refs[0]
    predictor, sch, gw = env["predictor"], env["sch"], env["gear_w"]
    tps = {g: float(env["tps_map"].get(g, 0.0)) for g in BENCH_CANDS}
    tps[-1] = 0.0
    kwargs = dict(horizon=60, init_cap=ref["init_cap"], gear_w=gw,
                  resid_model=env["resid_model"], risk_model=env["dec_model"],
                  tps_map=tps, power_elapsed_s=0.0)
    predictor.evaluate_actions(sch, ref["state"], ref["hist"], (1.0, 0.5),
                               BENCH_CANDS, **kwargs)  # 预热 (import/缓存)
    ms = []
    for _ in range(n_calls):
        t0 = time.perf_counter()
        predictor.evaluate_actions(sch, ref["state"], ref["hist"], (1.0, 0.5),
                                   BENCH_CANDS, **kwargs)
        ms.append((time.perf_counter() - t0) * 1000.0)
    ms = np.asarray(ms)
    p95 = float(np.percentile(ms, 95))
    return {"pass": p95 <= 100.0, "n_calls": n_calls,
            "candidates": BENCH_CANDS, "horizon_s": 60,
            "risk_model": env["dec_name"],
            "mean_ms": round(float(ms.mean()), 2),
            "p50_ms": round(float(np.percentile(ms, 50)), 2),
            "p95_ms": round(p95, 2), "max_ms": round(float(ms.max()), 2),
            "target_p95_ms": 100.0}


def run_tests():
    out = {}
    for t in TEST_SCRIPTS:
        r = subprocess.run([sys.executable, os.path.join(HERE, t)],
                           cwd=HERE, capture_output=True, text=True)
        out[t] = {"exit": r.returncode, "pass": r.returncode == 0,
                  "tail": (r.stdout or r.stderr).strip().splitlines()[-1:]}
    return out


def training_data_manifest(predictor):
    """训练/开发数据清单 (与 fit_c2_residual/fit_c2_risk 同 glob)。"""
    out = {}
    # traj 用开发白名单 (h1+v2), 禁 perf_traj_* 泛 glob 混入 h2 held-out。
    out["traj_h1_v2"] = [
        {"phases": os.path.basename(p), "csv": os.path.basename(c),
         "csv_sha256": sha256(c)}
        for c, p in vpm.discover_dev_trajs(DATA)]
    groups = {
        "hist23": os.path.join(DATA, "perf_hist_*_hist23_phases.json"),
        "rank_r1": os.path.join(DATA, "perf_rank_*_phases.json"),
    }
    for gname, pat in groups.items():
        files = []
        for p in sorted(glob.glob(pat)):
            c = p.replace("_phases.json", ".csv")
            if not os.path.exists(c):
                continue
            files.append({"phases": os.path.basename(p),
                          "csv": os.path.basename(c),
                          "csv_sha256": sha256(c)})
        out[gname] = files
    return out


def build_manifest(env, refs, parity, latency, tests):
    risk = env["risk"]
    rp = json.load(open(os.path.join(RES, "perf_residual_params.json")))
    core_commit = None
    if os.path.isdir(os.path.join(CORE, ".git")):
        r = subprocess.run(["git", "-C", CORE, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        core_commit = r.stdout.strip() if r.returncode == 0 else None
    dev_rep = json.load(open(os.path.join(RES, "c2_development_report.json")))
    manifest = {
        "artifact": "C2 frozen model bundle (最终攻关计划 Phase 6)",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "core_commit": core_commit,
        "core_note": "HeatInferCore 独立仓库 HEAD; 主仓工作区非 git, "
                     "代码指纹以下方 sha256 为准",
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__},
        "interface": {
            "entry": "CpuPerformanceCeilingPredictor.evaluate_actions",
            "signature": "(scheduler, state, history, foreground, "
                         "candidate_actions, horizon=60, init_cap=None, "
                         "gear_w=None, resid_model=None, risk_model=None, "
                         "tps_map=None, eps_abs=0.10, eps_inc=0.05, "
                         "power_elapsed_s=0.0, recovery_horizon=120.0)",
            "returns": ["action", "temperature_path", "cap_path", "min_cap",
                        "time_to_throttle", "throttle_probability",
                        "pause_probability", "incremental_risk",
                        "incremental_debt", "recovery_time", "thermal_margin",
                        "uncertain", "ood", "per_candidate"],
            "candidate_semantics": "int=恒动作[(g,H)]; (g,dur)=执行dur后暂停补齐H",
        },
        "units": {"temperature": "degC", "cap": "pct", "power": "W",
                  "time": "s", "throughput": "tok/s",
                  "probability": "[0,1]", "incremental_debt": "s (相对暂停参考)"},
        "features": {"residual": rp["feature_names"],
                     "history": pres.FEATURES_HIST,
                     "history_source": "fit_c2_residual.history_arrays"},
        "grids": {"ridge_lambda": [0.01, 0.1, 1, 10, 100],
                  "eps_abs": list(cde.EPS_ABS_GRID),
                  "eps_inc": list(cde.EPS_INC_GRID),
                  "risk_epsilons": [0.05, 0.10, 0.20],
                  "horizons_s": [15, 30, 60]},
        "seeds": {"p2_trajectory": risk["p2_trajectory"]["seed"],
                  "p2_n_samples": risk["p2_trajectory"]["n_samples"],
                  "p2_stability_n": 256,
                  "h2_collection": 20261218},
        "selection": {
            "residual_chosen": rp["chosen"],
            "residual_lam": rp["lam"],
            "risk_calibration_chosen": risk["chosen"],
            "decision_layer_chosen": risk.get("decision_layer_chosen",
                                              risk["chosen"]),
            "decision_layer_rationale": risk.get("decision_layer_rationale"),
            "phase2_conditional_threshold": {"delta_low": -0.06,
                                             "scope": "低功率持续动作 L5 entry"},
        },
        "code_sha256": {f: sha256(os.path.join(HERE, f))
                        for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))},
        "params_sha256": {f: sha256(os.path.join(RES, f))
                          for f in PARAM_FILES if os.path.exists(os.path.join(RES, f))},
        "training_data": training_data_manifest(env["predictor"]),
        "development_acceptance": dev_rep.get("phase1_4_summary"),
        "freeze_verification": {"pipeline_parity": parity,
                                "latency": latency, "tests": tests},
        "pending": "h2 独立真机确认已完成 (58/58 试验, B 级收尾); "
                   "完整管线补评见 c2_h2_pipeline_report.json, "
                   "B 段敏感性见 c2_h2_b_sensitivity_summary.json; "
                   "P2 跨窗口单调违反=0/60s 覆盖校准良好, 冻结参数不变",
    }
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-n", type=int, default=50)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    env = load_all()
    refs, excluded = batch_refs(env["predictor"], env["gear_w"])
    if not refs:
        raise SystemExit("无有效 rank_r1 参考批 (先跑 eval_c2 development)")
    print(f"[freeze] 决策层模型={env['dec_name']} "
          f"(校准获选={env['risk']['chosen']}), rank 批={len(refs)}", flush=True)

    parity = parity_check(env, refs)
    print(f"[freeze] 管线一致性: {'PASS' if parity['pass'] else 'FAIL'} "
          f"max|Δp|={parity['max_abs_dp']:.2e}", flush=True)
    latency = latency_bench(env, refs, args.bench_n)
    print(f"[freeze] 延迟 P95={latency['p95_ms']}ms "
          f"(目标≤100ms) {'PASS' if latency['pass'] else 'FAIL'}", flush=True)
    tests = {} if args.skip_tests else run_tests()
    for t, r in tests.items():
        print(f"[freeze] {t}: {'PASS' if r['pass'] else 'FAIL'}", flush=True)

    manifest = build_manifest(env, refs, parity, latency, tests)
    with open(os.path.join(RES, "c2_model_manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    report = {"pipeline_parity": parity, "latency": latency, "tests": tests,
              "quality_excluded_rank": excluded,
              "all_pass": bool(parity["pass"] and latency["pass"]
                               and all(r["pass"] for r in tests.values()))}
    with open(os.path.join(RES, "c2_freeze_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"[freeze] {'全部 PASS' if report['all_pass'] else '存在 FAIL'} "
          f"→ c2_model_manifest.json / c2_freeze_report.json", flush=True)
    sys.exit(0 if report["all_pass"] else 1)


if __name__ == "__main__":
    main()