#!/usr/bin/env python3
"""C2 低功率事件三级误差定位 (最终攻关计划 Phase 2)。

三级误差分解 (同一窗口/同一实测事件标签):
  E1  实测 quiet → 迟滞状态机   = 阈值映射误差 (温度完美给定的上界)
  E2  原始 RC sensor → 迟滞     = 热预测误差 (E2−E1)
  E3  校正 sensor → 迟滞        = 剩余误差 (E3, Phase 1 残差校正后)
逐事件输出: 轨迹/挡位/时刻/cap 前后/quiet 实测预测/温度误差/时间误差/
failure_reason (温度未越界/过早/过晚/阈值映射/初态错误/cap抖动)。
主指标 ±5s; 补充 ±10s / TTT MAE / 窗口分类 / 预警时间 (禁放宽容差宣称改进)。
低功率 (T2_10/T2_40) 单独统计; h1/v2 分批; 每指标报真实事件数/匹配数/轨迹数。

条件阈值 T_entry* (情况 A) 仅当跨重复稳定偏移才引入 — 本脚本只诊断,
输出 entry_offset_diagnosis 供决策, 不自动改正式阈值。
输出: results/c2_event_diagnosis.json
用法: python3 c2_event_diagnosis.py [--stride 10]
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import perf_headroom as ph  # noqa: E402
import perf_residual as pres  # noqa: E402
import fit_c2_residual as fcr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
HORIZONS = (15, 30, 60)
TOL = vpm.EVENT_TOL_S          # 5s 主指标
TOL_WIDE = 10.0                # 补充口径
LOW_POWER_NAMES = ("T2_10", "T2_40")


def tier_events(predictor, temp_path, init_cap, t):
    """温度路径 → 迟滞 cap → 降档事件 [(时刻, 目标档idx)]。"""
    cap, _ = predictor._evolve(np.asarray(temp_path), init_cap)
    lv = [r["cap_pct"] for r in predictor.levels]
    idx = vpm.assign_level(cap, lv)
    down, _ = vpm.detect_events(idx, t)
    return down, cap


def classify_miss(ev, pred_ev, e1_ev, sensor_corr, init_idx_meas,
                  init_idx_model, entry_of, meas_idx_win, tw):
    """未匹配实测事件的 failure_reason (计划 §Phase 2 分类)。"""
    tm, lm = ev
    # 阈值映射: 实测温度给定 (E1) 同档仍无事件 → 映射本身问题。
    if not any(l == lm for tp, l in e1_ev):
        return "阈值映射"
    ent = entry_of(lm)
    if ent is not None and float(np.max(sensor_corr)) < ent:
        return "温度未越界"
    same = [(tp, l) for tp, l in pred_ev if l == lm]
    if same:
        dt = min(same, key=lambda x: abs(x[0] - tm))[0] - tm
        return "过早" if dt < 0 else "过晚"
    if init_idx_meas != init_idx_model:
        return "初态错误"
    # cap 抖动: 实测降档后 ≤2s 内恢复到原档 (瞬态, 非真实降频)。
    j = int(np.argmin(np.abs(tw - tm)))
    after = meas_idx_win[j:j + 3]
    if len(after) >= 2 and after[0] > meas_idx_win[max(0, j - 1)] \
            and np.any(after[1:] <= meas_idx_win[max(0, j - 1)]):
        return "cap抖动"
    return "其他"


def window_records(predictor, model, sch, gw, d, mask, meta, name, batch,
                   stride, hist_arr):
    t = d["uptime"][mask]
    quiet = d["quiet"][mask]
    mc = d["cap_pct"][mask]
    lv = [r["cap_pct"] for r in predictor.levels]
    meas_idx = vpm.assign_level(mc, lv)
    load_pc = 6.0 if meta.get("kind") == "cpu_load" else None
    heat_ph = next((p for p in meta.get("phases", []) if p["name"] == "heat"), None)
    low = name in LOW_POWER_NAMES
    recs = []
    N = len(t)
    for h in HORIZONS:
        for i in range(0, N - h, stride):
            state = vpm.thermal_state_at(d, mask, i)
            acts = vpm.actions_in_window(meta, float(t[i]), float(h))
            pc_tl = (vpm.fg_timeline_in_window(meta, float(t[i]), float(h),
                                               1.0, load_pc) if load_pc else None)
            m = predictor.estimate_sequence(
                sch, state, 1.0, 0.5, sch.theta, acts, horizon=float(h),
                dt=1.0, init_cap=float(mc[i]), gear_w=gw, recovery_horizon=0.0,
                power_elapsed_s=vpm.power_elapsed_at(meta, t[i]),
                pc_timeline=pc_tl)
            sensor = np.asarray(m["sensor_path"])[:h + 1]
            meas_q = quiet[i:i + h + 1]
            if len(sensor) < h + 1 or len(meas_q) < h + 1:
                continue
            pc = 1.0
            if load_pc and heat_ph and heat_ph["start"] <= t[i] < heat_ph["end"]:
                pc = load_pc
            s = fcr._mk_sample(name, batch, name, acts[0][0], state, mc[i],
                               pc, 0.5, vpm.power_elapsed_at(meta, t[i]),
                               sensor, meas_q, acts, gw,
                               {k: float(v[i]) for k, v in hist_arr.items()})
            corr = pres.corrected_path(model, s)
            tw = t[i:i + h + 1]
            md, _ = vpm.detect_events(meas_idx[i:i + h + 1], tw)
            e1, _ = tier_events(predictor, meas_q, mc[i], tw)
            e2, cap2 = tier_events(predictor, sensor, mc[i], tw)
            e3, cap3 = tier_events(predictor, corr, mc[i], tw)
            init_meas = int(meas_idx[i])
            _, meta3 = predictor._evolve(corr, mc[i])
            init_model = meta3["init_level"]
            entry_of = lambda l: predictor.levels[l].get("entry_C")
            # 逐实测事件定位 (E3 为主, E1/E2 对照)。
            events = []
            m3, errs3, used3 = vpm.match_events(e3, md, TOL)
            for j, (tm, lm) in enumerate(md):
                jj = int(np.argmin(np.abs(tw - tm)))
                matched = j in used3
                tp = next((tp for tp, l in e3 if l == lm
                           and abs(tp - tm) <= TOL), None)
                reason = None
                if not matched:
                    reason = classify_miss((tm, lm), e3, e1, corr,
                                           init_meas, init_model, entry_of,
                                           meas_idx[i:i + h + 1], tw)
                events.append({
                    "t_meas": round(float(tm), 2), "level": int(lm),
                    "cap_before": float(lv[meas_idx[i + jj - 1]]) if jj > 0 else float(mc[i]),
                    "cap_after": float(lv[lm]),
                    "quiet_meas_at_event": round(float(meas_q[jj]), 3),
                    "quiet_rc_at_event": round(float(sensor[jj]), 3),
                    "quiet_corr_at_event": round(float(corr[jj]), 3),
                    "temp_err_rc": round(float(sensor[jj] - meas_q[jj]), 3),
                    "temp_err_corr": round(float(corr[jj] - meas_q[jj]), 3),
                    "matched": matched,
                    "t_pred": round(float(tp), 2) if tp is not None else None,
                    "timing_err_s": round(float(tp - tm), 2) if tp is not None else None,
                    "failure_reason": reason})
            # 虚报事件 (E3 预测但实测无匹配)。
            fa = [{"t_pred": round(float(tp), 2), "level": int(l),
                   "quiet_meas_max": round(float(meas_q.max()), 3),
                   "quiet_corr_max": round(float(corr.max()), 3)}
                  for tp, l in e3
                  if not any(abs(tp - tm) <= TOL and l == lm for tm, lm in md)]
            recs.append({"traj": name, "batch": batch, "h": h, "i": i,
                         "low_power": low, "gear": int(acts[0][0]),
                         "n_meas": len(md), "n_e1": len(e1), "n_e2": len(e2),
                         "n_e3": len(e3), "m_e1": vpm.match_events(e1, md, TOL)[0],
                         "m_e2": vpm.match_events(e2, md, TOL)[0],
                         "m_e3": m3,
                         "m_e3_wide": vpm.match_events(e3, md, TOL_WIDE)[0],
                         "errs_e3": errs3, "events": events, "false_alarms": fa,
                         "ttt_meas": float(md[0][0] - tw[0]) if md else None,
                         "ttt_e3": float(e3[0][0] - tw[0]) if e3 else None})
    return recs


def prf(recs, tier, tol_key="m"):
    np_ = sum(r[f"n_{tier}"] for r in recs)
    nm = sum(r["n_meas"] for r in recs)
    mt = sum(r["m_e3_wide"] if tol_key == "wide" else r[f"m_{tier}"]
             for r in recs)
    p = mt / np_ if np_ else (1.0 if nm == 0 else 0.0)
    rc = mt / nm if nm else (1.0 if np_ == 0 else 0.0)
    f1 = 2 * p * rc / (p + rc) if (p + rc) > 0 else 0.0
    errs = [e for r in recs for e in r["errs_e3"]] if tier == "e3" else []
    return {"precision": round(p, 4), "recall": round(rc, 4),
            "f1": round(f1, 4), "n_pred": np_, "n_meas": nm, "n_matched": mt,
            "n_traj": len(set(r["traj"] for r in recs)),
            "timing_mae_s": round(float(np.mean(np.abs(errs))), 3) if errs else None}


def make_cond_predictor(base, delta_low):
    """情况 A 条件阈值: 低功率持续动作下 L5(51.72) entry += δ_g。
    证据: h1/v2 × T2_10/T2_40 四独立条件 L5 实测事件 quiet 均低于
    标定 entry 41.11 (41.03–41.09), 全速/切换均 ≥41.10 — 跨重复稳定偏移。
    仅诊断用, 不写回正式 params。"""
    p = copy.deepcopy(base)
    for lv in p["levels"]:
        if abs(lv["cap_pct"] - 51.74) < 0.01 and lv.get("entry_C") is not None:
            lv["entry_C"] = float(lv["entry_C"]) + delta_low
    for m in p.get("models", {}).values():
        for lv in m.get("levels", []):
            if abs(lv["cap_pct"] - 51.74) < 0.01 and lv.get("entry_C") is not None:
                lv["entry_C"] = float(lv["entry_C"]) + delta_low
    return ph.CpuPerformanceCeilingPredictor(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--delta-low", type=float, default=-0.06,
                    help="低功率持续动作 L5 条件阈值偏移 δ_g (情况 A, 正则化均值)")
    args = ap.parse_args()

    base = ph.load_params(os.path.join(RES, "perf_headroom_params.json"))
    dp = json.load(open(os.path.join(RES, "dual_params.json")))
    sch = Scheduler(dp, 45.0, horizon=float(max(HORIZONS)))
    predictor = ph.CpuPerformanceCeilingPredictor(base)
    gw = {g["sleep_ms"]: float(g["equivalent_W"])
          for g in json.load(open(os.path.join(RES, "pace_v3_gears_npu_gears.json")))["gears"]}
    rp_path = os.path.join(RES, "perf_residual_params.json")
    if not os.path.exists(rp_path):
        raise SystemExit("先运行 fit_c2_residual.py 生成 perf_residual_params.json")
    rp = json.load(open(rp_path))
    model = pres.load_model(rp["model"])
    predictor_c = make_cond_predictor(base, args.delta_low)
    print(f"[event_diag] residual model={rp['chosen']} lam={rp.get('lam')} "
          f"delta_low={args.delta_low}", flush=True)

    all_recs, cond_recs = [], []
    for batch, pattern in (("h1", "perf_traj_*_h1_phases.json"),
                           ("v2", "perf_traj_*_v2_phases.json")):
        for csv_path, ph_path in vpm.discover_test_trajs(os.path.join(DATA, pattern)):
            d, mask, meta = vpm.load_traj(csv_path, ph_path)
            name = meta.get("name", os.path.basename(csv_path))
            hist_arr = fcr.history_arrays(d, mask, meta, gw)
            recs = window_records(predictor, model, sch, gw, d, mask, meta,
                                  name, batch, args.stride, hist_arr)
            all_recs += recs
            if name in LOW_POWER_NAMES:
                recs_c = window_records(predictor_c, model, sch, gw, d, mask,
                                        meta, name, batch, args.stride, hist_arr)
                cond_recs += recs_c
            print(f"[event_diag] {name}@{batch}: windows={len(recs)}", flush=True)

    out = {"experiment": "C2 Phase2 three-tier event error localization",
           "residual_model": rp["chosen"], "tol_s": TOL, "tol_wide_s": TOL_WIDE,
           "tiers": {"E1": "实测quiet→迟滞 (阈值映射)",
                     "E2": "原始RC→迟滞 (热预测)",
                     "E3": "校正→迟滞 (剩余)"},
           "by_batch": {}}
    for batch in ("h1", "v2"):
        br = [r for r in all_recs if r["batch"] == batch]
        ben = {"by_horizon": {}, "low_power_by_horizon": {}}
        for h in HORIZONS:
            hr = [r for r in br if r["h"] == h]
            ben["by_horizon"][str(h)] = {t: prf(hr, t) for t in ("e1", "e2", "e3")}
            ben["by_horizon"][str(h)]["e3_wide10"] = prf(hr, "e3", "wide")
            lr = [r for r in hr if r["low_power"]]
            ben["low_power_by_horizon"][str(h)] = {
                t: prf(lr, t) for t in ("e1", "e2", "e3")}
        # TTT MAE / 窗口分类 / 预警时间 (补充口径)。
        ttt = [(r["ttt_e3"], r["ttt_meas"]) for r in br
               if r["ttt_e3"] is not None and r["ttt_meas"] is not None]
        ben["ttt_mae_s"] = (round(float(np.mean([abs(a - b) for a, b in ttt])), 3)
                            if ttt else None)
        wc = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for r in br:
            y, yh = r["n_meas"] > 0, r["n_e3"] > 0
            wc["tp" if (y and yh) else "fp" if yh else "fn" if y else "tn"] += 1
        ben["window_classification"] = wc
        lead = [r["ttt_meas"] - r["ttt_e3"] for r in br
                if r["ttt_e3"] is not None and r["ttt_meas"] is not None]
        ben["mean_lead_time_s"] = (round(float(np.mean(lead)), 3) if lead else None)
        # failure_reason 直方图 (E3 未匹配实测事件)。
        fh = {}
        for r in br:
            for ev in r["events"]:
                if not ev["matched"]:
                    fh[ev["failure_reason"]] = fh.get(ev["failure_reason"], 0) + 1
        ben["failure_reason_histogram"] = fh
        ben["n_false_alarm_events"] = sum(len(r["false_alarms"]) for r in br)
        # 情况 A 条件阈值对照 (低功率用 cond, 其余不变)。
        cr = [r for r in cond_recs if r["batch"] == batch]
        mix = [r for r in br if not r["low_power"]] + cr
        ben["conditional_threshold"] = {
            "delta_low_C": args.delta_low,
            "low_power_by_horizon": {
                str(h): {t: prf([r for r in cr if r["h"] == h], t)
                         for t in ("e1", "e2", "e3")} for h in HORIZONS},
            "overall_by_horizon": {
                str(h): {t: prf([r for r in mix if r["h"] == h], t)
                         for t in ("e1", "e2", "e3")} for h in HORIZONS}}
        out["by_batch"][batch] = ben
        print(f"\n[event_diag] === {batch} ===", flush=True)
        for h in HORIZONS:
            e3 = ben["by_horizon"][str(h)]["e3"]
            lp = ben["low_power_by_horizon"][str(h)]["e3"]
            print(f"  h={h:2d} E3 F1={e3['f1']} ({e3['n_matched']}/{e3['n_meas']}) "
                  f"low_power F1={lp['f1']} ({lp['n_matched']}/{lp['n_meas']})",
                  flush=True)
        print(f"  failure_reasons={fh}", flush=True)
        ct = ben["conditional_threshold"]
        for h in HORIZONS:
            lp = ct["low_power_by_horizon"][str(h)]["e3"]
            ov = ct["overall_by_horizon"][str(h)]["e3"]
            print(f"  [cond δ={args.delta_low}] h={h:2d} low E3 F1={lp['f1']} "
                  f"({lp['n_matched']}/{lp['n_meas']}) overall E3 F1={ov['f1']}",
                  flush=True)

    # 逐事件明细 (低功率优先全量, 其余截断防爆)。
    out["events_detail"] = [
        {"traj": r["traj"], "batch": r["batch"], "h": r["h"], "i": r["i"],
         "gear": r["gear"], "low_power": r["low_power"],
         "events": r["events"], "false_alarms": r["false_alarms"]}
        for r in all_recs if r["low_power"] or r["events"] or r["false_alarms"]]
    # 条件阈值诊断 (情况 A 判据输入): 实测越阈温度 vs 标定 entry 的偏移。
    offsets = []
    for r in all_recs:
        for ev in r["events"]:
            if ev["matched"] and ev["quiet_meas_at_event"] is not None:
                ent = predictor.levels[ev["level"]].get("entry_C")
                if ent is not None:
                    offsets.append({"traj": r["traj"], "gear": r["gear"],
                                    "level": ev["level"],
                                    "offset_C": round(ev["quiet_meas_at_event"] - ent, 3)})
    out["entry_offset_diagnosis"] = {
        "n": len(offsets),
        "mean_offset_C": round(float(np.mean([o["offset_C"] for o in offsets])), 4)
        if offsets else None,
        "note": "情况A仅跨重复稳定偏移才引入条件阈值 T_entry*=T_entry+δ_g (正则化); "
                "本诊断不自动改正式阈值"}
    op = os.path.join(RES, "c2_event_diagnosis.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[event_diag] DONE → {op}", flush=True)


if __name__ == "__main__":
    main()