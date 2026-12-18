#!/usr/bin/env python3
"""C2 条件残差拟合统一入口 (最终攻关计划 Phase 1)。

数据分工 (计划 §Phase 1):
  h1+v2   统一开发池 (滑窗 stride=15, 完整残差轨迹 k=0..60);
  hist23  临界偏置验证 (LOCO 留一条件, 5 条件 A-E);
  rank_r1 决策开发 (仅 9 trials, 不参与主拟合, 单独评价 — 禁全数据拟合再证改善);
  h2      冻结独立 (本脚本不触碰)。

验证协议 (禁随机拆重叠窗口):
  LOTO  留一完整轨迹 (h1+v2 10 折), 嵌套内层 LOTO 选 λ∈{0.01,0.1,1,10,100};
  LOCO  留一 hist23 条件 (训练=h1+v2+其余条件);
  rank  主拟合不含 rank, 逐轮 (R0/R1/R2) 分解报告;
  低功率 (gear∈{10,20,40,80}) 单独统计。
模型选择: M3 相对 M2 池化 LOTO RMSE 改善<5% 采 M2 (计划判据)。

输出:
  results/perf_residual_params.json  最终模型 (全开发池拟合, 供 Phase 2/3 使用)
  results/perf_residual_fit.json     CV/验收诊断报告
用法: python3 fit_c2_residual.py [--stride 15]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import perf_headroom as ph  # noqa: E402
import perf_residual as pres  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
MAX_H = 60
TARGETS = {"hist23_rise_mae_C": 0.25, "rank_rise_mae_C": 0.35,
           "v2_rmse_15_C": 0.15, "v2_rmse_30_C": 0.25, "v2_rmse_60_C": 0.45,
           "low_gear_bias_C": 0.20}


# ---------------- 历史特征 (M3, 因果) ----------------
def history_arrays(d, mask, meta, gw):
    """逐 1s 网格因果历史特征数组 (只用 i 及之前观测)。"""
    t = d["uptime"][mask]
    qz = d["quiet_zoh"][mask]
    N = len(t)
    phases = sorted(meta.get("phases", []), key=lambda p: p["start"])
    pw = np.zeros(N)
    for i in range(N):
        g = -1
        for p in phases:
            if p["start"] <= t[i] < p["end"]:
                g = vpm.phase_gear(p, meta)
                break
        pw[i] = gw.get(g, 0.0) if g >= 0 else 0.0
    cs = np.concatenate([[0.0], np.cumsum(pw)])
    out = {}
    for L in (10, 30, 60):
        sl = np.zeros(N)
        pm = np.zeros(N)
        for i in range(N):
            j = max(0, i - L)
            span = t[i] - t[j]
            sl[i] = (qz[i] - qz[j]) / span if span >= 3 else 0.0
            pm[i] = (cs[i + 1] - cs[max(0, i - L + 1)]) / max(1, i - max(0, i - L + 1) + 1)
        out[f"slope{L}"] = sl
        out[f"pmean{L}"] = pm
    out["heat60"] = np.array([cs[i + 1] - cs[max(0, i - 59)] for i in range(N)])
    tss = np.zeros(N)
    stop_t = None
    for i in range(N):
        if i > 0 and pw[i] == 0.0 and pw[i - 1] > 0.0:
            stop_t = t[i]
        tss[i] = t[i] - (stop_t if stop_t is not None else t[0])
    out["t_since_stop"] = tss
    w_max = gw.get(0, 12.578)
    for tau in (30, 60, 120):
        a = 1.0 - np.exp(-1.0 / tau)
        z = np.zeros(N)
        acc = 0.0
        for i in range(N):
            acc += a * (pw[i] / w_max - acc)
            z[i] = acc
        out[f"z{tau}"] = z
    return out


def _e_npu(acts, gw, H):
    """未来累计 NPU 入热 E_NPU_k (W·s), 由已知动作序列构造。"""
    pw = []
    for g, dur in acts:
        w = gw.get(g, 0.0) if g >= 0 else 0.0
        pw.extend([w] * int(round(dur)))
    pw = np.asarray(pw[:H], dtype=float)
    if len(pw) < H:
        pw = np.concatenate([pw, np.zeros(H - len(pw))])
    return np.concatenate([[0.0], np.cumsum(pw)])


def _mk_sample(name, batch, group, gear, state, cap0, pc, pg, elapsed,
               sensor, meas, acts, gw, hist=None, rise_meas=None):
    sensor = np.asarray(sensor, dtype=float)
    meas = np.asarray(meas, dtype=float)
    H = len(sensor) - 1
    e = (meas - meas[0]) - (sensor - sensor[0])
    g0 = acts[0][0] if acts else -1
    return {"traj": name, "batch": batch, "group": group,
            "gear": int(gear), "low_power": int(gear) in pres.LOW_POWER_GEARS,
            "h": H, "sensor": sensor.tolist(), "meas": meas.tolist(),
            "e": e.tolist(), "dT_rc": (sensor - sensor[0]).tolist(),
            "e_npu": _e_npu(acts, gw, H + 1).tolist(),
            "ctx": {"tq": float(state[2]), "dc": float(state[0] - state[2]),
                    "dg": float(state[1] - state[2]), "cap0": float(cap0),
                    "p_npu": float(gw.get(g0, 0.0) if g0 >= 0 else 0.0),
                    "p_cpu": float(pc), "p_gpu": float(pg),
                    "elapsed": float(min(elapsed, 600.0))},
            "hist": hist,
            "rise_meas": float(rise_meas if rise_meas is not None
                               else meas.max() - meas[0])}


# ---------------- 样本采集 ----------------
def collect_traj(predictor, sch, gw, csv_path, ph_path, stride=15):
    """h1/v2 滑窗: 每窗一次 horizon=60 预测 (前缀因果保证子视界一致)。"""
    d, mask, meta = vpm.load_traj(csv_path, ph_path)
    t = d["uptime"][mask]
    quiet = d["quiet"][mask]
    mc = d["cap_pct"][mask]
    name = meta.get("name", os.path.basename(csv_path))
    stem = os.path.basename(csv_path)
    batch = "h1" if "_h1" in stem else ("v2" if "_v2" in stem else "other")
    traj_id = f"{name}@{batch}"  # h1/v2 同名轨迹须区分 (LOTO 逐文件留一)
    load_pc = 6.0 if meta.get("kind") == "cpu_load" else None
    hist_arr = history_arrays(d, mask, meta, gw)
    heat_ph = next((p for p in meta.get("phases", []) if p["name"] == "heat"), None)
    samples = []
    N = len(t)
    for i in range(0, N - MAX_H, stride):
        state = vpm.thermal_state_at(d, mask, i)
        acts = vpm.actions_in_window(meta, float(t[i]), float(MAX_H))
        pc_tl = (vpm.fg_timeline_in_window(meta, float(t[i]), float(MAX_H), 1.0,
                                           load_pc) if load_pc else None)
        m = predictor.estimate_sequence(
            sch, state, 1.0, 0.5, sch.theta, acts, horizon=float(MAX_H),
            dt=1.0, init_cap=float(mc[i]), gear_w=gw, recovery_horizon=0.0,
            power_elapsed_s=vpm.power_elapsed_at(meta, t[i]), pc_timeline=pc_tl)
        sensor = np.asarray(m["sensor_path"])[:MAX_H + 1]
        meas = quiet[i:i + MAX_H + 1]
        if len(sensor) < MAX_H + 1 or len(meas) < MAX_H + 1:
            continue
        pc = 1.0
        if load_pc and heat_ph and heat_ph["start"] <= t[i] < heat_ph["end"]:
            pc = load_pc
        hist = {k: float(v[i]) for k, v in hist_arr.items()}
        samples.append(_mk_sample(
            traj_id, batch, traj_id, acts[0][0], state, mc[i], pc, 0.5,
            vpm.power_elapsed_at(meta, t[i]), sensor, meas, acts, gw, hist))
    return samples


def collect_trials(predictor, sch, gw, trajs, batch, ha=None):
    """hist23/rank 逐 trial: act 持续 + 停载观察, elapsed=0 (正式硬门控口径)。"""
    samples = []
    for csv_path, ph_path in trajs:
        d, mask, meta = vpm.load_traj(csv_path, ph_path)
        q = vpm.trial_quality(meta, d, mask, predictor.levels)
        if not q["valid"]:
            continue
        t = d["uptime"][mask]
        quiet = d["quiet"][mask]
        mc = d["cap_pct"][mask]
        act = next((p for p in meta["phases"] if p["name"].startswith("act_")), None)
        if act is None:
            continue
        act_s = float(act["end"] - act["start"])
        H = int(round(act_s + 15.0))
        i0 = int(np.where(t >= act["start"])[0][0])
        if i0 + H + 1 > len(t):
            continue
        state = vpm.thermal_state_at(d, mask, i0)
        gear = int(meta["params"]["sleep_ms"])
        acts = [(gear, act_s), (-1, 15.0)]
        m = predictor.estimate_sequence(
            sch, state, 1.0, 0.5, sch.theta, acts, horizon=float(H),
            init_cap=float(mc[i0]), gear_w=gw, power_elapsed_s=0.0)
        sensor = np.asarray(m["sensor_path"])[:H + 1]
        meas = quiet[i0:i0 + H + 1]
        if len(sensor) < H + 1 or len(meas) < H + 1:
            continue
        name = meta.get("name", os.path.basename(csv_path))
        if batch == "hist23":
            tr = next((x for x in (ha or {}).get("trials", [])
                       if x["trial"] == name), None)
            rise = tr["rise_C"] if tr else None
            group = (tr or {}).get("condition", name)
        else:
            group = str(meta.get("params", {}).get("round") or name)
            rise = None
        hist_arr = history_arrays(d, mask, meta, gw)
        hist = {k: float(v[i0]) for k, v in hist_arr.items()}
        samples.append(_mk_sample(name, batch, str(group), gear, state, mc[i0],
                                  1.0, 0.5, 0.0, sensor, meas, acts, gw, hist,
                                  rise_meas=rise))
    return samples


# ---------------- 分组 CV ----------------
def folds_by_group(samples, key="traj"):
    groups = sorted(set(s[key] for s in samples))
    for g in groups:
        te = [s for s in samples if s[key] == g]
        tr = [s for s in samples if s[key] != g]
        yield g, tr, te


def make_model(kind, lam=1.0):
    if kind == "M0":
        return pres.M0Raw()
    if kind == "M1":
        return pres.M1GearTime()
    return pres.RidgeResidual(lam=lam, history=(kind == "M3"))


def select_lambda(train, kind, key="traj"):
    """内层分组 CV 选 λ (池化 15/30/60 端点 RMSE 均值)。"""
    best, best_score = 1.0, float("inf")
    for lam in pres.LAMBDAS:
        errs = []
        for _, tr, te in folds_by_group(train, key):
            m = make_model(kind, lam).fit(tr)
            for s in te:
                for h in (15, 30, 60):
                    if len(s["sensor"]) > h:
                        errs.append(s["sensor"][h] + m.predict_e(s, h, s["dT_rc"][h])
                                    - s["meas"][h])
        score = float(np.sqrt(np.mean(np.asarray(errs)**2))) if errs else float("inf")
        if score < best_score:
            best, best_score = lam, score
    return best, best_score


def fold_records(model, test):
    """逐样本误差记录 (供按 batch/gear/horizon 聚合)。"""
    recs = []
    for s in test:
        cp = pres.corrected_path(model, s)
        errs = {str(h): float(cp[h] - s["meas"][h])
                for h in (15, 30, 60) if len(cp) > h}
        recs.append({"traj": s["traj"], "batch": s["batch"], "gear": s["gear"],
                     "low_power": s["low_power"], "errs": errs,
                     "rise_err": float(cp.max() - s["sensor"][0] - s["rise_meas"])})
    return recs


def agg_rmse(recs, batch=None, horizons=(15, 30, 60), low_power=None):
    out = {}
    sel = [r for r in recs if (batch is None or r["batch"] == batch)
           and (low_power is None or r["low_power"] == low_power)]
    for h in horizons:
        a = np.asarray([r["errs"][str(h)] for r in sel if str(h) in r["errs"]])
        out[str(h)] = ({"rmse": round(float(np.sqrt((a**2).mean())), 4),
                        "mae": round(float(np.abs(a).mean()), 4),
                        "bias": round(float(a.mean()), 4), "n": len(a)}
                       if len(a) else None)
    return out


def agg_rise(recs, batch=None):
    a = np.asarray([r["rise_err"] for r in recs
                    if batch is None or r["batch"] == batch])
    if not len(a):
        return None
    return {"rise_mae_C": round(float(np.abs(a).mean()), 4),
            "rise_rmse_C": round(float(np.sqrt((a**2).mean())), 4),
            "rise_bias_C": round(float(a.mean()), 4), "n": len(a)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stride", type=int, default=15)
    args = ap.parse_args()

    base = ph.load_params(os.path.join(RES, "perf_headroom_params.json"))
    dp = json.load(open(os.path.join(RES, "dual_params.json")))
    sch = Scheduler(dp, 45.0, horizon=float(MAX_H))
    predictor = ph.CpuPerformanceCeilingPredictor(base)
    gw = {g["sleep_ms"]: float(g["equivalent_W"])
          for g in json.load(open(os.path.join(RES, "pace_v3_gears_npu_gears.json")))["gears"]}

    traj_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_traj_*_phases.json"))
    hist_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_hist_*_hist23_phases.json"))
    rank_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_rank_*_phases.json"))
    ha_path = os.path.join(RES, "perf_hist_analysis.json")
    ha = json.load(open(ha_path)) if os.path.exists(ha_path) else None

    traj_samples = []
    for c, p in traj_trajs:
        ss = collect_traj(predictor, sch, gw, c, p, stride=args.stride)
        traj_samples += ss
        print(f"[fit_resid] {os.path.basename(c):32s} windows={len(ss)}", flush=True)
    hist_samples = collect_trials(predictor, sch, gw, hist_trajs, "hist23", ha)
    rank_samples = collect_trials(predictor, sch, gw, rank_trajs, "rank")
    print(f"[fit_resid] traj={len(traj_samples)} hist23={len(hist_samples)} "
          f"rank={len(rank_samples)}", flush=True)
    dev_pool = traj_samples + hist_samples  # rank 不入主拟合 (计划约束)

    out = {"experiment": "C2 Phase1 conditional residual fit (M0-M3)",
           "n_samples": {"traj": len(traj_samples), "hist23": len(hist_samples),
                         "rank": len(rank_samples)},
           "targets": TARGETS, "protocol": {
               "loto": "留一完整轨迹 (嵌套内层 LOTO 选 λ)",
               "loco": "留一 hist23 条件 (训练=h1+v2+其余条件)",
               "rank": "主拟合不含 rank; 逐轮分解",
               "no_random_window_split": True}}

    # ---- LOTO (嵌套 λ 选择) ----
    lam_sel = {}
    loto_recs = {k: [] for k in ("M0", "M1", "M2", "M3")}
    for g, tr, te in folds_by_group(traj_samples, "traj"):
        tr_full = tr + hist_samples
        for kind in ("M2", "M3"):
            lam, sc = select_lambda(tr_full, kind)
            lam_sel.setdefault(kind, []).append({"holdout": g, "lam": lam,
                                                 "inner_rmse": round(sc, 4)})
            m = make_model(kind, lam).fit(tr_full)
            loto_recs[kind] += fold_records(m, te)
        for kind in ("M0", "M1"):
            m = make_model(kind).fit(tr_full)
            loto_recs[kind] += fold_records(m, te)
        print(f"[fit_resid] LOTO holdout={g} done", flush=True)

    out["lambda_selection"] = lam_sel
    out["loto"] = {}
    for kind, recs in loto_recs.items():
        out["loto"][kind] = {
            "pooled": agg_rmse(recs), "h1": agg_rmse(recs, "h1"),
            "v2": agg_rmse(recs, "v2"),
            "low_power": agg_rmse(recs, low_power=True),
            "rise": agg_rise(recs)}
        print(f"[fit_resid] LOTO {kind}: v2={out['loto'][kind]['v2']} "
              f"low={out['loto'][kind]['low_power']}", flush=True)

    # ---- M3 vs M2 选择 (改善<5% 采 M2) ----
    def pooled_rmse(kind):
        a = [r["errs"][str(h)] for r in loto_recs[kind] for h in (15, 30, 60)
             if str(h) in r["errs"]]
        return float(np.sqrt(np.mean(np.asarray(a)**2)))
    r2, r3 = pooled_rmse("M2"), pooled_rmse("M3")
    improve = (r2 - r3) / r2 if r2 > 0 else 0.0
    chosen = "M3" if improve >= 0.05 else "M2"
    out["model_selection"] = {"m2_pooled_rmse": round(r2, 4),
                              "m3_pooled_rmse": round(r3, 4),
                              "m3_improvement": round(improve, 4),
                              "chosen": chosen,
                              "rule": "M3 改善<5% 采 M2"}
    print(f"[fit_resid] selection: M2={r2:.4f} M3={r3:.4f} "
          f"improve={improve:.3%} → {chosen}", flush=True)

    # ---- LOCO (hist23 临界偏置) ----
    lam_final, _ = select_lambda(dev_pool, chosen)
    out["loco"] = {}
    loco_recs = {k: [] for k in ("M0", "M1", "M2", "M3")}
    for g, tr, te in folds_by_group(hist_samples, "group"):
        tr_full = traj_samples + tr
        for kind in ("M0", "M1", "M2", "M3"):
            lam = lam_final if kind in ("M2", "M3") else 1.0
            m = make_model(kind, lam).fit(tr_full)
            loco_recs[kind] += fold_records(m, te)
    for kind, recs in loco_recs.items():
        out["loco"][kind] = {"rise": agg_rise(recs),
                             "endpoint": agg_rmse(recs),
                             "low_power_rise": agg_rise(
                                 [r for r in recs if r["low_power"]])}
        print(f"[fit_resid] LOCO {kind}: {out['loco'][kind]['rise']}", flush=True)

    # ---- rank 评价 (主拟合不含 rank) ----
    final_models = {}
    for kind in ("M0", "M1", "M2", "M3"):
        lam = lam_final if kind in ("M2", "M3") else 1.0
        final_models[kind] = make_model(kind, lam).fit(dev_pool)
    out["rank_eval"] = {}
    for kind, m in final_models.items():
        recs = fold_records(m, rank_samples)
        by_round = {}
        for rnd in sorted(set(s["group"] for s in rank_samples)):
            by_round[rnd] = agg_rise([r for r, s in zip(recs, rank_samples)
                                      if s["group"] == rnd])
        out["rank_eval"][kind] = {"rise": agg_rise(recs),
                                  "endpoint": agg_rmse(recs),
                                  "by_round": by_round}
    print(f"[fit_resid] rank {chosen}: {out['rank_eval'][chosen]['rise']}", flush=True)

    # ---- 验收 ----
    v2 = out["loto"][chosen]["v2"]
    low = out["loto"][chosen]["low_power"]
    acc = {
        "hist23_rise_mae_C": {"value": (out["loco"][chosen]["rise"] or {}).get("rise_mae_C"),
                              "target": TARGETS["hist23_rise_mae_C"]},
        "rank_rise_mae_C": {"value": (out["rank_eval"][chosen]["rise"] or {}).get("rise_mae_C"),
                            "target": TARGETS["rank_rise_mae_C"]},
        "v2_rmse_15_C": {"value": (v2.get("15") or {}).get("rmse"),
                         "target": TARGETS["v2_rmse_15_C"]},
        "v2_rmse_30_C": {"value": (v2.get("30") or {}).get("rmse"),
                         "target": TARGETS["v2_rmse_30_C"]},
        "v2_rmse_60_C": {"value": (v2.get("60") or {}).get("rmse"),
                         "target": TARGETS["v2_rmse_60_C"]},
        "low_gear_bias_C": {"value": abs((low.get("60") or {}).get("bias") or 0.0),
                            "target": TARGETS["low_gear_bias_C"]},
    }
    for k, v in acc.items():
        v["pass"] = (v["value"] is not None and v["value"] <= v["target"])
    out["acceptance"] = acc
    out["chosen_model"] = chosen
    out["final_lambda"] = lam_final

    # ---- 最终参数 (全开发池, 不写回 perf_headroom_params) ----
    params = {"chosen": chosen, "lam": lam_final,
              "model": final_models[chosen].to_dict(),
              "m1_reference": final_models["M1"].to_dict(),
              "k_nodes": pres.K_NODES, "gears": pres.GEARS,
              "feature_names": pres.FEATURES_M2 + (
                  pres.FEATURES_HIST if chosen == "M3" else []),
              "residual_definition": "e_k=(T_real_k-T_real_0)-(T_RC_k-T_RC_0), e_0=0",
              "training_data": {"traj_windows": len(traj_samples),
                                "hist23_trials": len(hist_samples),
                                "rank_excluded": True},
              "selection": out["model_selection"]}
    with open(os.path.join(RES, "perf_residual_params.json"), "w") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RES, "perf_residual_fit.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[fit_resid] acceptance:", flush=True)
    for k, v in acc.items():
        print(f"  {k}: {v['value']} (target {v['target']}) "
              f"{'PASS' if v['pass'] else 'FAIL'}", flush=True)
    print(f"[fit_resid] DONE → perf_residual_params.json / perf_residual_fit.json",
          flush=True)


if __name__ == "__main__":
    main()