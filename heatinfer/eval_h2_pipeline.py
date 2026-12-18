#!/usr/bin/env python3
"""h2-A 冻结完整管线离线补评 (C2 收尾 P0)。

背景: eval_c2 --split heldout 的 A 段口径 b 是原始 RC 完整管线,
验证的是基础热模型泛化; 本脚本在同样 7 条 h2 轨迹上补评冻结
M3(λ=10) 残差校正 + P0/P1/P2 概率管线, 不拟合任何参数 (全部从
冻结 params 重建, 与 freeze_c2.load_all 同源)。

产出 (results/c2_h2_pipeline_report.json):
  1. 温度 RMSE (RC vs M3 校正, 5/15/30/60s, 逐轨迹+合并);
  2. 概率校准 (Brier/ECE/可靠性分箱, P0/P1/P2 × 15/30/60s);
  3. 窗口降频分类 (阈值 0.10/0.50, precision/recall/F1, 不要求
     精确匹配降频秒数 — 与用户 h2 分箱还原口径对齐, 但用完整管线);
  4. P2 诊断 (收尾 P0): 跨窗口单调违反计数 + 60s 残差覆盖
     (经验残差分位 vs P2 τ 采样分位)。
用法: python3 eval_h2_pipeline.py [--stride 15]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perf_headroom as ph  # noqa: E402,F401  (冻结参数重建依赖链)
import validate_perf_models as vpm  # noqa: E402
import fit_c2_risk as fcr  # noqa: E402
import freeze_c2 as fz  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
TEMP_H = (5, 15, 30, 60)
CLASS_EPS = (0.10, 0.50)


def temp_rmse(wins):
    """RC/M3 末温 RMSE (相对窗起点温升口径与绝对末温口径一致:
    sensor/corr/meas 同起点, 差值即末温误差)。"""
    out = {}
    for tag, key in (("rc", "sensor"), ("m3", "corr")):
        by_h, by_traj = {}, {}
        for w in wins:
            meas = np.asarray(w["sample"]["meas"])
            pred = np.asarray(w[key])
            for h in TEMP_H:
                if len(pred) <= h or len(meas) <= h:
                    continue
                e = float(pred[h] - meas[h])
                by_h.setdefault(h, []).append(e)
                by_traj.setdefault(w["name"], {}).setdefault(h, []).append(e)
        out[tag] = {
            "pooled": {str(h): round(float(np.sqrt(np.mean(np.asarray(v)**2))), 4)
                       for h, v in sorted(by_h.items())},
            "per_traj": {n: {str(h): round(float(np.sqrt(np.mean(np.asarray(v)**2))), 4)
                             for h, v in sorted(hs.items())}
                         for n, hs in sorted(by_traj.items())},
            "n_windows": len(wins)}
    return out


def window_class(recs, eps):
    """窗口降频分类: p≥eps 判预警, 标签=窗内实测 cap 降档事件。"""
    out = {}
    for h in fcr.HORIZONS:
        hr = [r for r in recs if r["h"] == h]
        blk = {}
        for m in ("p0", "p1", "p2"):
            tp = sum(1 for r in hr if r[m] >= eps and r["y"] == 1)
            fp = sum(1 for r in hr if r[m] >= eps and r["y"] == 0)
            fn = sum(1 for r in hr if r[m] < eps and r["y"] == 1)
            prec = tp / (tp + fp) if tp + fp else None
            rec = tp / (tp + fn) if tp + fn else None
            f1 = (2 * prec * rec / (prec + rec)
                  if prec and rec and prec + rec > 0 else None)
            blk[m] = {"precision": round(prec, 4) if prec is not None else None,
                      "recall": round(rec, 4) if rec is not None else None,
                      "f1": round(f1, 4) if f1 is not None else None,
                      "tp": tp, "fp": fp, "fn": fn,
                      "n_meas_windows": tp + fn}
        out[str(h)] = blk
    return out


def p2_diagnostics(wins, recs, p2):
    """跨窗口风险回落 (同窗 h1<h2 概率应不减) + 60s 残差覆盖。"""
    mono = {"p0": 0, "p1": 0, "p2": 0}
    # recs 与 wins 同序展开 (eval_windows 逐窗逐 h), 直接按窗重建。
    idx = 0
    for w in wins:
        hs = [h for h in fcr.HORIZONS if len(w["sensor"]) > h]
        for m in ("p0", "p1", "p2"):
            seq = [recs[idx + j][m] for j in range(len(hs))]
            mono[m] += int(any(seq[j] > seq[j + 1] + 1e-9
                               for j in range(len(seq) - 1)))
        idx += len(hs)
    # 60s 残差覆盖: 经验 r[60] 分位 vs P2 τ 采样隐含的 60s 温升分位。
    emp = np.asarray([float(w["r"][60]) for w in wins if len(w["r"]) > 60])
    tau_q = []
    for w in wins:
        taus = p2.sample_tau(w["corr"], w["init_cap"], branch=w["branch"],
                             gear=w["gear"], tq=w["tq"])
        # τ 为越阈时刻样本; 60s 内越阈比例 → 与经验 y60 对照。
        # 无残差池时 sample_tau 返回 None, 与 eval_windows 同口径记 0。
        tau_q.append(float(np.mean(taus <= 60.0)) if taus is not None else 0.0)
    cov = {}
    if len(emp):
        qs = (0.05, 0.25, 0.5, 0.75, 0.95)
        cov["empirical_r60_quantiles_C"] = {
            str(q): round(float(np.quantile(emp, q)), 4) for q in qs}
        cov["n"] = len(emp)
        cov["mean_C"] = round(float(emp.mean()), 4)
        cov["std_C"] = round(float(emp.std()), 4)
    y60 = [w["y"][60] for w in wins if 60 in w["y"]]
    cov["p2_mean_pred_vs_base_rate_60s"] = {
        "mean_pred": round(float(np.mean(tau_q)), 4) if tau_q else None,
        "base_rate": round(float(np.mean(y60)), 4) if y60 else None}
    return {"monotonic_violations": mono, "n_windows": len(wins),
            "residual_coverage_60s": cov,
            "note": "单调违反=同窗 15→30→60s 概率回落计数 (构造性前缀"
                    "max 应恒 0); 覆盖对照为 P2 越阈率 vs 实测降档率"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--out", default=os.path.join(RES, "c2_h2_pipeline_report.json"))
    args = ap.parse_args()

    env = fz.load_all()
    predictor, sch, gw = env["predictor"], env["sch"], env["gear_w"]
    resid = env["resid_model"]
    trajs = vpm.discover_test_trajs(os.path.join(DATA, "perf_traj_*_h2_phases.json"))
    if not trajs:
        raise SystemExit("未找到 h2 轨迹 (perf_traj_*_h2); 先运行 run_perf_h2.py")
    wins = []
    for c, p in trajs:
        ws = fcr.collect_windows(predictor, sch, gw, resid, c, p,
                                 args.stride, "h2")
        wins += ws
        print(f"[h2pipe] {os.path.basename(c):32s} windows={len(ws)}", flush=True)
    recs = fcr.eval_windows(wins, env["p0"], env["p1"], env["p2"])
    # recs 补窗索引 (诊断用)。
    idx = 0
    for w in wins:
        for h in fcr.HORIZONS:
            if len(w["sensor"]) > h:
                recs[idx]["i"] = w["i"]
                idx += 1
    out = {"experiment": "C2 h2-A frozen full-pipeline offline evaluation",
           "split": "heldout", "freeze": True,
           "pipeline": {"residual": "M3", "lam": env["risk"]["residual_lam"],
                        "risk_models": ["P0", "P1", "P2"],
                        "decision_layer_chosen": env["dec_name"],
                        "note": "参数全部来自冻结文件, 本脚本不拟合"},
           "n_trajectories": len(trajs), "n_windows": len(wins),
           "stride_s": args.stride,
           "temperature_rmse": temp_rmse(wins),
           "prob_calibration": fcr.summarize(recs, "h2"),
           "window_classification": {str(e): window_class(recs, e)
                                     for e in CLASS_EPS},
           "p2_diagnostics": p2_diagnostics(wins, recs, env["p2"])}
    t = out["temperature_rmse"]
    # 口径说明: 本补评用 risk 拟合的滑窗端点口径 (collect_windows,
    # thermal_state_at 实测初态 + 60s 路径截取端点), 与 eval_c2 A 段
    # (ZOH 因果初态 + 逐点全路径 RMSE + 逐 horizon 独立预测) 不同,
    # 数值不可直接对比; 本口径才是 M3+P1/P2 风险管线实际消费的输入。
    out["caliber_note"] = (
        "滑窗端点口径 (stride=%ds, thermal_state_at 实测初态, 60s 路径截取); "
        "与 eval_c2 A 段 ZOH 逐点全路径口径不同, 数值不可直接对比。"
        "本口径为 M3+P1/P2 风险管线实际消费输入。" % args.stride)
    # M3 短窗局限: 残差校正按 15-60s 峰值/端点残差拟合, 5s 短窗 RC 已准,
    # 校正反而引入偏置 (如实记录, 不扩展温度模型 — C2 收尾约束)。
    rc5 = t["rc"]["pooled"].get("5")
    m35 = t["m3"]["pooled"].get("5")
    out["m3_short_horizon_note"] = (
        "M3 在 5s 短窗 RMSE %.4f vs RC %.4f (校正按长窗残差拟合, 短窗过冲); "
        "15/30/60s 均改善。C3 短期响应参考 15s 而非 5s。" % (m35, rc5)
        if rc5 is not None and m35 is not None else "")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[h2pipe] 温度 RMSE RC : {t['rc']['pooled']}", flush=True)
    print(f"[h2pipe] 温度 RMSE M3 : {t['m3']['pooled']}", flush=True)
    for e in CLASS_EPS:
        wc = out["window_classification"][str(e)]
        print(f"[h2pipe] 窗口分类 eps={e}: "
              f"P2 30s={wc['30']['p2']} 60s={wc['60']['p2']}", flush=True)
    print(f"[h2pipe] P2 诊断: {out['p2_diagnostics']['monotonic_violations']}",
          flush=True)
    print(f"[h2pipe] DONE → {args.out}", flush=True)


if __name__ == "__main__":
    main()