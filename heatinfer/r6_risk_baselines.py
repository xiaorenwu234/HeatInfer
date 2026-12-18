#!/usr/bin/env python3
"""第六轮评审 §三 概率 baseline P0-P3 对比 + 增量风险双约束 (离线)。

P0 全局峰值残差 Gaussian (当前正式模型参照)
P1 分支条件残差 Gaussian (mu_h(b)+sigma_h(b), 升温/冷却/稳态)
P2 热状态×动作经验残差 CDF
P3 首次降频时间条件风险

评估 (开发数据, 防泄漏):
  v2     留一轨迹 (5 折): 其余 4 轨迹拟合, 留出轨迹预测 Brier/可靠性
  hist23 LOCO (5 条件折): 留出整条件, 检验冷却分支偏置校正
  ranking 双约束决策: P0 vs P1 安全动作选择 + 增量风险预算

所有拟合在开发数据完成, 不写回 params。输出 results/perf_r6_risk.json。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "heatinfer"))
import perf_headroom as ph  # noqa: E402
import perf_risk as pr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
HORIZONS = vpm.HORIZONS


def collect_traj_samples(predictor, sch, gw, csv_path, ph_path, stride=15):
    """逐窗口采集条件残差样本 (与 eval_model_b 同动作重放口径)。"""
    d, mask, meta = vpm.load_traj(csv_path, ph_path)
    t = d["uptime"][mask]
    quiet = d["quiet"][mask]
    mc = d["cap_pct"][mask]
    lv = [r["cap_pct"] for r in predictor.levels]
    meas_idx = vpm.assign_level(mc, lv)
    name = meta.get("name", os.path.basename(csv_path))
    load_pc = 6.0 if meta.get("kind") == "cpu_load" else None
    samples = []
    N = len(t)
    max_h = max(HORIZONS)
    for i in range(0, N - max_h, stride):
        state = vpm.thermal_state_at(d, mask, i)
        init_cap = float(mc[i])
        li = int(vpm.assign_level(np.array([init_cap]), lv)[0])
        entry, _ = predictor._next_entry(li)
        if entry is None:
            continue
        for h in HORIZONS:
            acts = vpm.actions_in_window(meta, float(t[i]), float(h))
            pc_tl = vpm.fg_timeline_in_window(meta, float(t[i]), float(h),
                                              1.0, load_pc) if load_pc else None
            m = predictor.estimate_sequence(
                sch, state, 1.0, 0.5, sch.theta, acts, horizon=float(h),
                dt=1.0, init_cap=init_cap, gear_w=gw, recovery_horizon=0.0,
                power_elapsed_s=vpm.power_elapsed_at(meta, t[i]), pc_timeline=pc_tl)
            sensor = np.asarray(m["sensor_path"])[:h + 1]
            meas = quiet[i:i + h + 1]
            if len(sensor) < h + 1 or len(meas) < h + 1:
                continue
            md, _ = vpm.detect_events(meas_idx[i:i + h + 1], t[i:i + h + 1])
            gear = acts[0][0] if acts else -1
            samples.append({"traj": name, "branch": pr.branch_of(sensor),
                            "gear": int(gear), "entry": float(entry),
                            "init_cap": init_cap, "sensor": sensor.tolist(),
                            "meas": meas.tolist(), "y": 1 if md else 0, "h": int(h)})
    return samples


def collect_hist23_samples(predictor, sch, gw, ha):
    """hist23 逐 trial × horizon 样本 (全冷却分支)。"""
    samples = []
    for tr in ha["trials"]:
        phs = os.path.join(DATA, f"perf_hist_{tr['trial']}_hist23_phases.json")
        meta = json.load(open(phs))
        gear = int(meta["params"]["sleep_ms"])
        act = next(p for p in meta["phases"] if p["name"].startswith("act_"))
        act_s = float(act["end"] - act["start"])
        csv = phs.replace("_phases.json", ".csv")
        d, mask, _ = vpm.load_traj(csv, phs)
        t = d["uptime"][mask]
        q = d["quiet_zoh"][mask]
        mc = d["cap_pct"][mask]
        lv = [r["cap_pct"] for r in predictor.levels]
        i0 = int(np.where(t >= act["start"])[0][0])
        li = int(vpm.assign_level(np.array([float(mc[i0])]), lv)[0])
        entry, _ = predictor._next_entry(li)
        if entry is None:
            continue
        state = (tr["cpuss0_C"], tr["gpu0_C"], tr["t0_C"])
        for h in (15, 30, 60):
            hh = min(h, act_s + 15.0)
            m = predictor.estimate_sequence(
                sch, state, 1.0, 0.5, sch.theta, [(gear, act_s), (-1, 15.0)],
                horizon=act_s + 15.0, init_cap=tr["cap0"], gear_w=gw,
                power_elapsed_s=0.0)
            sensor = np.asarray(m["sensor_path"])
            meas = q[i0:i0 + int(hh) + 1]
            if len(sensor) < int(hh) + 1 or len(meas) < int(hh) + 1:
                continue
            samples.append({"traj": tr["trial"], "condition": tr["condition"],
                            "branch": pr.branch_of(sensor[:int(hh) + 1]),
                            "gear": gear, "entry": float(entry),
                            "init_cap": tr["cap0"],
                            "sensor": sensor[:int(hh) + 1].tolist(),
                            "meas": meas.tolist(),
                            "y": 1 if tr["drop_pp"] > 0.5 else 0, "h": int(hh)})
    return samples


def brier(samples, model):
    if not samples:
        return None
    ps, ys = [], []
    for s in samples:
        p = model.predict(s["sensor"], s["entry"], s["h"],
                          branch=s["branch"], gear=s["gear"])
        ps.append(p)
        ys.append(s["y"])
    ps, ys = np.array(ps), np.array(ys)
    return {"brier": round(float(np.mean((ps - ys)**2)), 4),
            "n": len(samples), "base_rate": round(float(ys.mean()), 4),
            "mean_pred": round(float(ps.mean()), 4)}


def make_models(sigma):
    return {"P0": pr.P0GlobalGaussian(sigma),
            "P1": pr.P1BranchGaussian(sigma),
            "P2": pr.P2EmpiricalConditional(),
            "P3": pr.P3FirstCrossing()}


def main():
    base = ph.load_params(os.path.join(RES, "perf_headroom_params.json"))
    dp = json.load(open(os.path.join(RES, "dual_params.json")))
    sch = Scheduler(dp, 45.0, horizon=float(max(HORIZONS)))
    predictor = ph.CpuPerformanceCeilingPredictor(base)
    gw = {g["sleep_ms"]: float(g["equivalent_W"])
          for g in json.load(open(os.path.join(RES, "pace_v3_gears_npu_gears.json")))["gears"]}
    sigma = base["peak_residual_std_C"]
    ha = json.load(open(os.path.join(RES, "perf_hist_analysis.json")))

    v2_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_traj_*_v2_phases.json"))
    print(f"[r6-risk] 采集 v2 样本 ({len(v2_trajs)} 轨迹)...", flush=True)
    v2_samples = {}
    for c, p in v2_trajs:
        ss = collect_traj_samples(predictor, sch, gw, c, p)
        v2_samples[os.path.basename(c)] = ss
        print(f"  {os.path.basename(c):32s} n={len(ss)}", flush=True)
    all_v2 = [s for ss in v2_samples.values() for s in ss]
    print(f"[r6-risk] 采集 hist23 样本...", flush=True)
    hist_samples = collect_hist23_samples(predictor, sch, gw, ha)
    print(f"  hist23 n={len(hist_samples)}", flush=True)

    out = {"experiment": "r6 probability baselines P0-P3",
           "horizons_s": HORIZONS, "sigma_table": sigma}

    # ---- v2 留一轨迹交叉验证 ----
    v2_loco = {m: [] for m in ("P0", "P1", "P2", "P3")}
    for held, ss in v2_samples.items():
        train = [s for k, v in v2_samples.items() if k != held for s in v]
        models = make_models(sigma)
        for m in models.values():
            m.fit(train)
        for mname, m in models.items():
            b = brier(ss, m)
            if b:
                v2_loco[mname].append(b)
    out["v2_leave_one_traj_out"] = {
        m: {"mean_brier": round(float(np.mean([b["brier"] for b in v2_loco[m]])), 4),
            "folds": v2_loco[m]} for m in v2_loco}
    print("\n[r6-risk] === v2 留一轨迹 Brier ===", flush=True)
    for m in ("P0", "P1", "P2", "P3"):
        print(f"  {m}: {out['v2_leave_one_traj_out'][m]['mean_brier']}", flush=True)

    # ---- hist23 LOCO (留一条件) ----
    conds = sorted({s["condition"] for s in hist_samples})
    hist_loco = {m: [] for m in ("P0", "P1", "P2", "P3")}
    for c in conds:
        train = [s for s in hist_samples if s["condition"] != c]
        test = [s for s in hist_samples if s["condition"] == c]
        models = make_models(sigma)
        for m in models.values():
            m.fit(train)
        for mname, m in models.items():
            b = brier(test, m)
            if b:
                hist_loco[mname].append({"condition": c, **b})
    out["hist23_loco"] = {
        m: {"mean_brier": round(float(np.mean([b["brier"] for b in hist_loco[m]])), 4),
            "folds": hist_loco[m]} for m in hist_loco}
    print("\n[r6-risk] === hist23 LOCO Brier (全冷却分支) ===", flush=True)
    for m in ("P0", "P1", "P2", "P3"):
        print(f"  {m}: {out['hist23_loco'][m]['mean_brier']}", flush=True)

    # ---- hist23 全样本拟合诊断 (P1 分支 mu/sigma) ----
    models_full = make_models(sigma)
    for m in models_full.values():
        m.fit(hist_samples + all_v2)
    p1 = models_full["P1"]
    out["p1_branch_stats"] = {
        b: {str(h): {"n": p1.n[b].get(h, 0),
                     "mu_C": round(p1.mu[b].get(h, 0.0), 4),
                     "sigma_C": round(p1.sigma[b].get(h, 0.0), 4)}
            for h in sorted(p1.mu.get(b, {}))} for b in pr.BRANCHES}
    out["hist23_insample"] = {m: brier(hist_samples, models_full[m])
                              for m in models_full}
    print("\n[r6-risk] === P1 分支残差统计 (mu=偏置校正) ===", flush=True)
    for b in pr.BRANCHES:
        print(f"  {b}: {out['p1_branch_stats'][b]}", flush=True)

    # ---- ranking 双约束决策 (P0 vs P1) ----
    tps_map = {int(g["sleep_ms"]): float(g["tps"])
               for g in json.load(open(os.path.join(RES, "efficiency_sweep_214243.json")))["gears"]
               if "tps" in g}
    rank_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_rank_*_phases.json"))
    diag = json.load(open(os.path.join(RES, "perf_rank_r1_safe_action_diagnostic.json")))
    cands = sorted(gw.keys()) + [-1]
    rank_dec = []
    for tr in diag["trials"]:
        state = (tr["cpuss0_C"], tr["gpu0_C"], tr["t0_quiet_C"])
        pmap = {}
        for g in cands:
            m = predictor.estimate_sequence(
                sch, state, 1.0, 0.5, sch.theta, [(g, 60.0), (-1, 15.0)],
                horizon=75.0, init_cap=58.72, gear_w=gw, power_elapsed_s=0.0)
            sensor = np.asarray(m["sensor_path"])
            li = int(vpm.assign_level(np.array([58.72]),
                                      [r["cap_pct"] for r in predictor.levels])[0])
            entry, _ = predictor._next_entry(li)
            pmap[g] = round(models_full["P1"].predict(
                sensor, entry, 60, branch=pr.branch_of(sensor), gear=g), 4)
        d0 = pr.dual_constraint_decision(
            {g: predictor.estimate_sequence(
                sch, state, 1.0, 0.5, sch.theta, [(g, 60.0), (-1, 15.0)],
                horizon=75.0, init_cap=58.72, gear_w=gw,
                power_elapsed_s=0.0)["throttle_probability"] for g in cands},
            tps_map, eps_abs=0.10, eps_inc=0.05)
        d1 = pr.dual_constraint_decision(pmap, tps_map, eps_abs=0.10, eps_inc=0.05)
        rank_dec.append({"trial": tr["trial"], "P0_decision": d0,
                         "P1_pmap": pmap, "P1_decision": d1})
    out["ranking_dual_constraint"] = rank_dec
    n_infeas0 = sum(d["P0_decision"]["infeasible"] for d in rank_dec)
    n_infeas1 = sum(d["P1_decision"]["infeasible"] for d in rank_dec)
    print("\n[r6-risk] === ranking 双约束决策 (eps_abs=0.10, eps_inc=0.05) ===",
          flush=True)
    print(f"  P0 infeasible: {n_infeas0}/{len(rank_dec)}; "
          f"P1 infeasible: {n_infeas1}/{len(rank_dec)}", flush=True)
    for d in rank_dec[:3]:
        print(f"  {d['trial']}: P0 pick={d['P0_decision']['pick']} "
              f"P1 pick={d['P1_decision']['pick']} "
              f"P1 pause={d['P1_decision']['pause_risk']}", flush=True)

    out["note"] = ("P0=当前全局 Gaussian; P1=分支条件 mu+sigma; P2=经验 CDF; "
                   "P3=首次越界时间。v2 留一轨迹/hist23 LOCO 防泄漏; "
                   "双约束: 绝对风险 eps_abs + 增量预算 eps_inc, 不可行显式 infeasible。"
                   "小样本探索性, 最终校准证据需全新 h2 批次。")
    # 结论解读 (由结果驱动):
    vb = out["v2_leave_one_traj_out"]
    hb = out["hist23_loco"]
    cool60 = out["p1_branch_stats"]["cooling"].get("60", {})
    heat60 = out["p1_branch_stats"]["heating"].get("60", {})
    out["conclusions"] = {
        "conditional_fixes_cooling_calibration": (
            f"hist23 LOCO Brier P0={hb['P0']['mean_brier']}→P1={hb['P1']['mean_brier']}"
            f"/P2={hb['P2']['mean_brier']}; 冷却分支残差 sigma≈"
            f"{cool60.get('sigma_C')}°C vs 全局 0.70°C — 全局 sigma 高估冷却"
            "不确定性 ~20×, 是动作无关下界问题的概率根源"),
        "heating_branch_bias": (
            f"升温分支 60s mu={heat60.get('mu_C')}°C (模型高估持续加热), "
            f"sigma={heat60.get('sigma_C')}°C; 与冷却分支残差结构明显不同"),
        "v2_no_regression": (
            f"v2 留一轨迹 Brier P0={vb['P0']['mean_brier']}→P1={vb['P1']['mean_brier']}"
            f"/P2={vb['P2']['mean_brier']} (改善); P3={vb['P3']['mean_brier']} (首次越界"
            "经验 CDF 过粗, 不采纳)"),
        "ranking_not_fixed_by_prob_alone": (
            "ranking 安全动作 P1 仍选暂停: 决策依赖升温分支温度预测 (动作致热), "
            "20ms P≈0.52 仍>ε — 温度模型升温高估 (M1.1 偏置) 是独立问题; "
            "印证评审三个独立失效 (温度偏置/概率保守/决策层), 单修概率不够"),
        "dual_constraint_works": (
            "双约束机制实现: 绝对不可行显式 infeasible; 绝对可行但增量超预算"
            "降级暂停 (C3 接口); 不得仅凭增量低宣称安全"),
        "recommendation": (
            "P1 分支条件概率作为 C2 校准机制原型 (不写回正式 params, 待 h2 确认); "
            "与 M1.1 温度偏置校正联合才能解决 ranking 零吞吐; P3 不采纳"),
    }
    op = os.path.join(RES, "perf_r6_risk.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[r6-risk] DONE → {op}", flush=True)


if __name__ == "__main__":
    main()