#!/usr/bin/env python3
"""C2 概率校准统一入口 (最终攻关计划 Phase 3, 最后一轮)。

只保留 P0/P1/P2 (P3 已退出 — 删失问题):
  P0  全局峰值残差 Gaussian (正式参照, 作用于原始 RC sensor);
  P1  分支条件 Gaussian, 拟合于校正后样本外残差 (轻量对照);
  P2  条件残差轨迹采样 + 同一迟滞状态机 (主推荐, perf_risk.
      P2TrajectorySampling): 存完整样本外残差轨迹 r^(j)=[0,r1..rH],
      T^j_k=T̂*_k+r^j_k, τ_j=min{k:C_k<C_0}, P(τ≤H)=mean(τ_j≤H)。

样本外残差产生 (避免双重偏置修正):
  traj 窗口 r 由 LOTO (留一轨迹, M3 λ 固定 Phase 1 选定值) 产生;
  hist23 r 由 LOCO (留一条件) 产生。评价折的池/训练只用其余折的
  样本外产物 — 无在样残差混入。
协议: v2/h1 LOTO; hist23 LOCO (全负样本 → 只评误报保守度);
  128 vs 256 稳定性; 阈值 0.05/0.10/0.20 分别报告;
  指标 Brier/BSS/ECE/Reliability/AUROC/AUPRC/False-safe/False-alarm;
  单调违反零 + 概率∈[0,1] + 前缀一致 (τ 复用天然保证)。
选择: P2 Brier 优于 P1 ≥0.002 (v2 池化) 采 P2, 否则采 P1 (计划:
  P2 无明显优于 P1 则采 P1)。
输出: results/perf_risk_params.json + c2_risk_calibration_report.json
用法: python3 fit_c2_risk.py [--stride 15]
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
import perf_risk as pr  # noqa: E402
import fit_c2_residual as fcr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
HORIZONS = (15, 30, 60)
MAX_H = 60
EPSILONS = (0.05, 0.10, 0.20)


# ---------------- 指标 ----------------
def brier(ps, ys):
    return float(np.mean((np.asarray(ps) - np.asarray(ys))**2)) if len(ps) else None


def ece_reliability(ps, ys, bins=10):
    ps, ys = np.asarray(ps), np.asarray(ys)
    edges = np.linspace(0, 1, bins + 1)
    rel, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ps >= lo) & (ps < hi) if hi < 1 else (ps >= lo) & (ps <= hi)
        if sel.any():
            mp, fr = float(ps[sel].mean()), float(ys[sel].mean())
            rel.append({"bin": [round(float(lo), 1), round(float(hi), 1)],
                        "mean_pred": round(mp, 4), "obs_freq": round(fr, 4),
                        "n": int(sel.sum())})
            ece += sel.mean() * abs(mp - fr)
    return round(float(ece), 4), rel


def auroc(ps, ys):
    ps, ys = np.asarray(ps), np.asarray(ys)
    pos, neg = ps[ys == 1], ps[ys == 0]
    if not len(pos) or not len(neg):
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(float(wins / (len(pos) * len(neg))), 4)


def auprc(ps, ys):
    ps, ys = np.asarray(ps), np.asarray(ys)
    if not ys.any():
        return None
    order = np.argsort(-ps)
    tp = fp = 0
    prec, rec = [], []
    for i in order:
        tp += ys[i] == 1
        fp += ys[i] == 0
        prec.append(tp / (tp + fp))
        rec.append(tp / ys.sum())
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return round(float(trapz(prec, rec)), 4)


def error_rates(ps, ys, eps):
    ps, ys = np.asarray(ps), np.asarray(ys)
    fs = float(np.mean(ps[ys == 1] < eps)) if (ys == 1).any() else None
    fa = float(np.mean(ps[ys == 0] >= eps)) if (ys == 0).any() else None
    return {"false_safe": round(fs, 4) if fs is not None else None,
            "false_alarm": round(fa, 4) if fa is not None else None}


def metric_block(ps, ys, ps0=None):
    if not len(ps):
        return None
    bs = brier(ps, ys)
    ece, rel = ece_reliability(ps, ys)
    out = {"brier": round(bs, 4), "ece": ece, "reliability": rel,
           "auroc": auroc(ps, ys), "auprc": auprc(ps, ys),
           "n": len(ps), "base_rate": round(float(np.mean(ys)), 4),
           "mean_pred": round(float(np.mean(ps)), 4),
           "by_eps": {str(e): error_rates(ps, ys, e) for e in EPSILONS}}
    if ps0 is not None and len(ps0) == len(ps):
        b0 = brier(ps0, ys)
        out["bss_vs_p0"] = round(1 - bs / b0, 4) if b0 and b0 > 0 else None
    return out


# ---------------- 窗口采集 ----------------
def collect_windows(predictor, sch, gw, resid_model, csv_path, ph_path,
                    stride, batch):
    d, mask, meta = vpm.load_traj(csv_path, ph_path)
    t = d["uptime"][mask]
    quiet = d["quiet"][mask]
    mc = d["cap_pct"][mask]
    lv = [r["cap_pct"] for r in predictor.levels]
    meas_idx = vpm.assign_level(mc, lv)
    name = meta.get("name", os.path.basename(csv_path))
    stem = os.path.basename(csv_path)
    traj_id = f"{name}@{batch}"
    load_pc = 6.0 if meta.get("kind") == "cpu_load" else None
    heat_ph = next((p for p in meta.get("phases", []) if p["name"] == "heat"), None)
    hist_arr = fcr.history_arrays(d, mask, meta, gw)
    wins = []
    N = len(t)
    for i in range(0, N - MAX_H, stride):
        state = vpm.thermal_state_at(d, mask, i)
        li = int(vpm.assign_level(np.array([mc[i]]), lv)[0])
        entry, _ = predictor._next_entry(li)
        if entry is None:
            continue
        acts = vpm.actions_in_window(meta, float(t[i]), float(MAX_H))
        pc_tl = (vpm.fg_timeline_in_window(meta, float(t[i]), float(MAX_H),
                                           1.0, load_pc) if load_pc else None)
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
        s = fcr._mk_sample(traj_id, batch, traj_id, acts[0][0], state, mc[i],
                           pc, 0.5, vpm.power_elapsed_at(meta, t[i]),
                           sensor, meas, acts, gw,
                           {k: float(v[i]) for k, v in hist_arr.items()})
        corr = pres.corrected_path(resid_model, s)
        r = np.asarray(s["e"]) - (corr - sensor)
        r[0] = 0.0
        y = {}
        for h in HORIZONS:
            md, _ = vpm.detect_events(meas_idx[i:i + h + 1], t[i:i + h + 1])
            y[h] = 1 if md else 0
        wins.append({"traj": traj_id, "batch": batch, "name": name, "i": i,
                     "gear": int(acts[0][0]), "branch": pr.branch_of(sensor),
                     "tq": float(state[2]), "init_cap": float(mc[i]),
                     "entry": float(entry), "sample": s,
                     "sensor": sensor, "corr": corr, "r": r, "y": y,
                     "low_power": name in ("T2_10", "T2_40")})
    return wins


def collect_hist_windows(predictor, sch, gw, resid_model, hist_trajs, ha):
    """hist23 逐 trial 窗口 (act+观察, elapsed=0 正式口径)。"""
    wins = []
    for csv_path, ph_path in hist_trajs:
        d, mask, meta = vpm.load_traj(csv_path, ph_path)
        q = vpm.trial_quality(meta, d, mask, predictor.levels)
        if not q["valid"]:
            continue
        t = d["uptime"][mask]
        quiet = d["quiet"][mask]
        mc = d["cap_pct"][mask]
        lv = [r["cap_pct"] for r in predictor.levels]
        meas_idx = vpm.assign_level(mc, lv)
        act = next((p for p in meta["phases"] if p["name"].startswith("act_")), None)
        if act is None:
            continue
        act_s = float(act["end"] - act["start"])
        H = int(round(act_s + 15.0))
        i0 = int(np.where(t >= act["start"])[0][0])
        if i0 + H + 1 > len(t):
            continue
        state = vpm.thermal_state_at(d, mask, i0)
        li = int(vpm.assign_level(np.array([mc[i0]]), lv)[0])
        entry, _ = predictor._next_entry(li)
        if entry is None:
            continue
        gear = int(meta["params"]["sleep_ms"])
        acts = [(gear, act_s), (-1, 15.0)]
        m = predictor.estimate_sequence(
            sch, state, 1.0, 0.5, sch.theta, acts, horizon=float(H),
            init_cap=float(mc[i0]), gear_w=gw, power_elapsed_s=0.0)
        sensor = np.asarray(m["sensor_path"])[:H + 1]
        meas = quiet[i0:i0 + H + 1]
        if len(sensor) < H + 1 or len(meas) < H + 1:
            continue
        name = meta.get("name")
        tr = next((x for x in ha["trials"] if x["trial"] == name), {})
        hist_arr = fcr.history_arrays(d, mask, meta, gw)
        s = fcr._mk_sample(name, "hist23", tr.get("condition", name), gear,
                           state, mc[i0], 1.0, 0.5, 0.0, sensor, meas, acts,
                           gw, {k: float(v[i0]) for k, v in hist_arr.items()},
                           rise_meas=tr.get("rise_C"))
        corr = pres.corrected_path(resid_model, s)
        r = np.asarray(s["e"]) - (corr - sensor)
        r[0] = 0.0
        y = {}
        for h in HORIZONS:
            hh = min(h, H)
            md, _ = vpm.detect_events(meas_idx[i0:i0 + hh + 1], t[i0:i0 + hh + 1])
            y[h] = 1 if md else 0
        wins.append({"traj": name, "batch": "hist23", "name": name, "i": i0,
                     "gear": gear, "branch": pr.branch_of(sensor),
                     "tq": float(state[2]), "init_cap": float(mc[i0]),
                     "entry": float(entry), "sample": s, "condition": tr.get("condition"),
                     "sensor": sensor, "corr": corr, "r": r, "y": y,
                     "low_power": gear in pres.LOW_POWER_GEARS})
    return wins


def p1_samples(wins):
    """P1 拟合样本: 校正后 sensor/meas 峰值残差, 逐 horizon。"""
    out = []
    for w in wins:
        for h in HORIZONS:
            if len(w["corr"]) <= h:
                continue
            out.append({"branch": pr.branch_of(w["corr"][:h + 1]),
                        "gear": w["gear"], "h": h,
                        "sensor": w["corr"][:h + 1].tolist(),
                        "meas": w["sample"]["meas"][:h + 1]})
    return out


def r_samples(wins):
    return [{"traj": w["traj"], "branch": w["branch"], "gear": w["gear"],
             "tq": w["tq"], "r": w["r"].tolist()} for w in wins]


def eval_windows(wins, p0, p1, p2, n256=False):
    """逐窗口逐 horizon 概率 + 标签; P2 τ 一次计算跨 h 复用。"""
    recs = []
    for w in wins:
        taus = p2.sample_tau(w["corr"], w["init_cap"], branch=w["branch"],
                             gear=w["gear"], tq=w["tq"])
        taus256 = (p2.sample_tau(w["corr"], w["init_cap"], branch=w["branch"],
                                 gear=w["gear"], tq=w["tq"], n=256)
                   if n256 else None)
        for h in HORIZONS:
            if len(w["sensor"]) <= h:
                continue
            recs.append({
                "traj": w["traj"], "batch": w["batch"], "h": h,
                "gear": w["gear"], "low_power": w["low_power"],
                "y": w["y"][h],
                "p0": p0.predict(w["sensor"], w["entry"], h),
                "p1": p1.predict(w["corr"], w["entry"], h),
                "p2": p2.predict_from_tau(taus, h),
                "p2_256": p2.predict_from_tau(taus256, h) if n256 else None})
    return recs


def summarize(recs, batch=None, subset=None):
    sel = [r for r in recs if (batch is None or r["batch"] == batch)
           and (subset is None or subset(r))]
    out = {}
    for h in HORIZONS:
        hr = [r for r in sel if r["h"] == h]
        ys = [r["y"] for r in hr]
        blk = {}
        for m in ("p0", "p1", "p2"):
            blk[m] = metric_block([r[m] for r in hr], ys,
                                  [r["p0"] for r in hr] if m != "p0" else None)
        out[str(h)] = blk
    return out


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
    rp = json.load(open(os.path.join(RES, "perf_residual_params.json")))
    lam = rp["lam"]
    p0 = pr.P0GlobalGaussian(base["peak_residual_std_C"])

    traj_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_traj_*_phases.json"))
    hist_trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_hist_*_hist23_phases.json"))
    ha = json.load(open(os.path.join(RES, "perf_hist_analysis.json")))

    # ---- 样本外残差产生 (LOTO / LOCO, M3 λ 固定) ----
    def fit_m3(train_samples):
        return pres.RidgeResidual(lam=lam, history=(rp["chosen"] == "M3")).fit(train_samples)

    traj_wins = {}
    for c, p in traj_trajs:
        batch = "h1" if "_h1" in os.path.basename(c) else "v2"
        m0 = pres.load_model(rp["model"])  # 占位, 逐折重拟合
        ws = collect_windows(predictor, sch, gw, m0, c, p, args.stride, batch)
        traj_wins[ws[0]["traj"] if ws else os.path.basename(c)] = ws
    # 逐折重算 corr/r (样本外)。
    all_traj = [w for ws in traj_wins.values() for w in ws]
    hist_wins_tmp = collect_hist_windows(predictor, sch, gw, pres.load_model(rp["model"]),
                                         hist_trajs, ha)
    for tid, ws in traj_wins.items():
        tr_samples = [w["sample"] for w in all_traj if w["traj"] != tid] + \
                     [w["sample"] for w in hist_wins_tmp]
        m = fit_m3(tr_samples)
        for w in ws:
            w["corr"] = pres.corrected_path(m, w["sample"])
            w["r"] = np.asarray(w["sample"]["e"]) - (w["corr"] - w["sensor"])
            w["r"][0] = 0.0
    hist_wins = []
    for cond in sorted(set(w["condition"] for w in hist_wins_tmp)):
        tr_samples = [w["sample"] for w in all_traj] + \
                     [w["sample"] for w in hist_wins_tmp if w["condition"] != cond]
        m = fit_m3(tr_samples)
        for w in hist_wins_tmp:
            if w["condition"] != cond:
                continue
            w["corr"] = pres.corrected_path(m, w["sample"])
            w["r"] = np.asarray(w["sample"]["e"]) - (w["corr"] - w["sensor"])
            w["r"][0] = 0.0
            hist_wins.append(w)
    print(f"[fit_risk] 样本外: traj={len(all_traj)} hist23={len(hist_wins)}", flush=True)

    # ---- LOTO 评价 ----
    all_recs = []
    for tid, ws in traj_wins.items():
        train_w = [w for w in all_traj if w["traj"] != tid] + hist_wins
        p1 = pr.P1BranchGaussian(base["peak_residual_std_C"]).fit(p1_samples(train_w))
        p2 = pr.P2TrajectorySampling(predictor.levels).fit(r_samples(train_w))
        recs = eval_windows(ws, p0, p1, p2, n256=(ws[0]["batch"] == "v2"))
        all_recs += recs
        print(f"[fit_risk] LOTO {tid} done", flush=True)
    # ---- hist23 LOCO 评价 (全负 → 误报保守度) ----
    hist_recs = []
    for cond in sorted(set(w["condition"] for w in hist_wins)):
        train_w = all_traj + [w for w in hist_wins if w["condition"] != cond]
        p1 = pr.P1BranchGaussian(base["peak_residual_std_C"]).fit(p1_samples(train_w))
        p2 = pr.P2TrajectorySampling(predictor.levels).fit(r_samples(train_w))
        te = [w for w in hist_wins if w["condition"] == cond]
        hist_recs += eval_windows(te, p0, p1, p2)
    print(f"[fit_risk] LOCO hist23 done ({len(hist_recs)} 记录)", flush=True)

    out = {"experiment": "C2 Phase3 probability calibration (P0/P1/P2)",
           "residual_model": rp["chosen"], "lam": lam,
           "horizons": list(HORIZONS), "epsilons": list(EPSILONS),
           "protocol": {"traj": "LOTO (样本外残差池)", "hist23": "LOCO (全负, 误报保守度)",
                        "p2_n": 128, "p2_n_stability": 256, "seed": 20261218},
           "loto": {"v2": summarize(all_recs, "v2"),
                    "h1": summarize(all_recs, "h1"),
                    "pooled": summarize(all_recs),
                    "low_power": summarize(all_recs, subset=lambda r: r["low_power"]),
                    "pause": summarize(all_recs, subset=lambda r: r["gear"] == -1)},
           "hist23_loco": summarize(hist_recs)}
    # 单调/范围/前缀 (P2 τ 复用 → 构造性保证; 显式验证)。
    viol = rng_viol = 0
    by_traj = {}
    for r in all_recs:
        by_traj.setdefault((r["traj"], r["h"]), r)
    for tid in traj_wins:
        ps = {m: [by_traj[(tid, h)][m] for h in HORIZONS if (tid, h) in by_traj]
              for m in ("p0", "p1", "p2")}
        for m, seq in ps.items():
            viol += int(any(seq[i] > seq[i + 1] + 1e-9 for i in range(len(seq) - 1)))
            rng_viol += int(any(p < -1e-12 or p > 1 + 1e-12 for p in seq))
    out["invariants"] = {"monotonic_violations": viol, "range_violations": rng_viol,
                         "prefix_consistent_by_construction": True}
    # 128 vs 256 稳定性 (v2)。
    d256 = [abs(r["p2_256"] - r["p2"]) for r in all_recs
            if r["p2_256"] is not None]
    v2r = [r for r in all_recs if r["batch"] == "v2"]
    out["stability_128_256"] = {
        "mean_abs_dp": round(float(np.mean(d256)), 4) if d256 else None,
        "max_abs_dp": round(float(np.max(d256)), 4) if d256 else None,
        "brier_128": round(brier([r["p2"] for r in v2r], [r["y"] for r in v2r]), 4),
        "brier_256": round(brier([r["p2_256"] for r in v2r], [r["y"] for r in v2r]), 4)}

    # ---- 选择 (P2 无明显优于 P1 则采 P1) ----
    v2p1 = brier([r["p1"] for r in v2r], [r["y"] for r in v2r])
    v2p2 = brier([r["p2"] for r in v2r], [r["y"] for r in v2r])
    chosen = "P2" if (v2p1 - v2p2) >= 0.002 else "P1"
    out["selection"] = {"v2_brier_p1": round(v2p1, 4), "v2_brier_p2": round(v2p2, 4),
                        "rule": "P2 Brier 优于 P1 ≥0.002 采 P2, 否则 P1",
                        "chosen": chosen}
    print(f"[fit_risk] selection: P1={v2p1:.4f} P2={v2p2:.4f} → {chosen}", flush=True)

    # ---- 最终参数 (全部样本外产物拟合, 不写回正式 params) ----
    p1_final = pr.P1BranchGaussian(base["peak_residual_std_C"]).fit(
        p1_samples(all_traj + hist_wins))
    p2_final = pr.P2TrajectorySampling(predictor.levels).fit(
        r_samples(all_traj + hist_wins))
    params = {"chosen": chosen,
              "p0_sigma_table": base["peak_residual_std_C"],
              "p1": {"mu": {b: {str(h): v for h, v in p1_final.mu[b].items()}
                            for b in pr.BRANCHES},
                     "sigma": {b: {str(h): v for h, v in p1_final.sigma[b].items()}
                               for b in pr.BRANCHES},
                     "n": {b: {str(h): v for h, v in p1_final.n[b].items()}
                           for b in pr.BRANCHES},
                     "min_n": p1_final.min_n},
              "p2_trajectory": p2_final.to_dict(),
              "residual_model": rp["chosen"], "residual_lam": lam,
              "training": {"traj_windows_oos": len(all_traj),
                           "hist23_trials_oos": len(hist_wins),
                           "note": "r/校正路径均为 LOTO/LOCO 样本外产物"}}
    with open(os.path.join(RES, "perf_risk_params.json"), "w") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RES, "c2_risk_calibration_report.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for h in HORIZONS:
        b = out["loto"]["v2"][str(h)]
        print(f"[fit_risk] v2 h={h}: P0={b['p0']['brier']} P1={b['p1']['brier']} "
              f"P2={b['p2']['brier']} (base_rate={b['p0']['base_rate']})", flush=True)
    print(f"[fit_risk] invariants={out['invariants']} "
          f"stability={out['stability_128_256']}", flush=True)
    print("[fit_risk] DONE → perf_risk_params.json / c2_risk_calibration_report.json",
          flush=True)


if __name__ == "__main__":
    main()