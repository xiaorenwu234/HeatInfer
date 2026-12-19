"""C3 第二步需求表 R/B 冻结 (计划 v2 §2.2.4–§2.2.5)。

合并 steady-state 标定 (eval_c3_calibration) 与独立转场验证 (c3_eval_transition),
为每个后台挡位 g (sleep_ms) 与前台相 (read/cpu_ui) 确定:
  R = 从较高 cap 向下连续达标的最低实测档 (额外卡顿 ≤1pp + 完成率 ≥99% + ≥3 独立运行,
      且该 cap 档在达标轮中有足够覆盖);
  B = max(转场需要的额外档差, 预测乐观误差预留) (§2.2.4, 单位 cap 百分点);
  F = R + B (headroom 门槛, c3_policy._demand_F 消费)。

预测乐观误差: 用 C2 冻结迟滞状态机 (ThermalHysteresis, h2-A 验证 99.47% 映射准确)
对独立标定轮的 quiet 轨迹回放 (首点按实测 cap re-sync), 取 max(预测 cap − 实测 cap, 0)
的最大值作首版预留建议 (§2.2.4 C2 同口径)。不用静态进入表 (会把迟滞滞后
6.98pp 全部计入, 循环论证地抹杀余量); 温度误差不直接加到频率百分点。

输出冻结需求表 JSON: 包名/版本/阶段判别/刷新率/挡位/R/B/F/样本数/数据哈希/失效条件。
单应用只支持应用内阶段结论 (§2.2.5); 跨应用推广另做独立验证。

用法 (带 argparse, 安全):
  python3 -B heatinfer/c3_demand_table.py --cal batch3 cand1 --trans trans1 \
      --out results/c3_demand_table_v1.json
"""
import argparse
import csv as _csv
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

import eval_c3_calibration as ecal
import c3_eval_transition as etrans

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")

FG_PKG = "com.taobao.idlefish"
FG_ACTIVITY = "com.taobao.idlefish/.maincontainer.activity.MainActivity"
REFRESH_HZ = 120.0
# C2 冻结 cap 档位 (quiet 进入阈值, 静态表; 迟滞 exit 略低, 见 C3_closeout)。
CAP_LEVELS = [100.0, 98.26, 69.77, 63.95, 58.72, 51.74, 44.77]
CAP_ENTRY = {58.72: 38.14, 51.74: 41.11, 44.77: 46.07}
MIN_CAP_COVERAGE = 0.20      # 该 cap 档在达标轮中最低时间覆盖, 低于此视为覆盖不足
EXTRA_JANK_MAX_PP = 1.0
COMPLETION_MIN = 0.99
MIN_RUNS = 3
GEARS = [5, 10, 20, 40, 80]
ARM_GEAR = {"fixed5": 5, "fixed10": 10, "fixed20": 20, "fixed40": 40, "fixed80": 80}


def _static_cap(quiet):
    """C2 静态 quiet→cap (进入表, 无迟滞方向): 取 quiet 已达进入阈值的最低档。"""
    cap = 100.0
    for level in (58.72, 51.74, 44.77):
        if quiet >= CAP_ENTRY[level]:
            cap = level
    return cap


def _hysteresis():
    """C2 冻结迟滞状态机 (与 evaluate_actions 内部 cap 演化同源)。"""
    import perf_headroom as ph
    params = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
    predictor = ph.CpuPerformanceCeilingPredictor(params)
    return ph.ThermalHysteresis(predictor.levels)


def cap_optimistic_error(stamps, r_low=None):
    """独立标定轮 quiet 轨迹的 C2 迟滞预测乐观误差 max(预测−实测,0) (cap 百分点)。
    首点按实测 cap re-sync (与在线 predict 首点对齐实测档同口径), 后续逐秒 step。
    r_low 给定时另计状态条件误差: 仅统计实测 cap≤r_low 的行 (已处低档且
    无进一步降档风险的状态, §2.2.4 状态条件 B 细化)。返回
    (max_err, n_rows, per_run, max_err_low)。"""
    max_err = 0.0
    max_err_low = 0.0
    n_rows = 0
    per_run = []
    for stamp in stamps:
        for p in sorted(glob.glob(os.path.join(RESULTS, f"c3cal_{stamp}_*_round.json"))):
            r = json.load(open(p))
            if "sampler_csv" not in r:
                continue
            rows = []
            with open(r["sampler_csv"]) as f:
                for row in _csv.DictReader(f):
                    if not (row.get("quiet") and row.get("cpu7_cap") and row.get("cpu7_hw")):
                        continue
                    q = float(row["quiet"]) / 1000
                    actual = float(row["cpu7_cap"]) / float(row["cpu7_hw"]) * 100
                    rows.append((q, actual))
            if not rows:
                continue
            hyst = _hysteresis()
            hyst.reset(sensor_T=rows[0][0], cap_pct=rows[0][1])
            run_max = 0.0
            run_max_low = 0.0
            for q, actual in rows:
                pred = hyst.step(q)
                err = max(pred - actual, 0.0)
                run_max = max(run_max, err)
                if r_low is not None and actual <= r_low + 1e-9:
                    run_max_low = max(run_max_low, err)
                n_rows += 1
            max_err = max(max_err, run_max)
            max_err_low = max(max_err_low, run_max_low)
            per_run.append({"tag": r["tag"], "max_optimistic_err_pp": round(run_max, 3),
                            "max_optimistic_err_low_pp": round(run_max_low, 3)})
    return round(max_err, 3), n_rows, per_run, round(max_err_low, 3)


CAP_TOL = 0.01  # 实测频率比 cap 与名义档位的舍入容差 (百分点)


def cap_optimistic_error_decision(stamps, horizon=30, period=4):
    """在线等价回放 (决策相关口径, §2.1 H 消费 min_cap): 每 period 秒用
    实测 cap re-sync 首点, 迟滞演化 horizon 秒取 pred_min, 与实测未来
    horizon 秒 actual_min 比较。逐行进入边界伪差 (模型滞后设备 1–4s,
    quiet≈41.0x) 被首点 re-sync 吸收; 本口径度量真正影响选挡的乐观误差。
    返回窗口记录 [{tag,start_cap,pred_min,actual_min}]。"""
    wins = []
    for stamp in stamps:
        for p in sorted(glob.glob(os.path.join(RESULTS, f"c3cal_{stamp}_*_round.json"))):
            r = json.load(open(p))
            if "sampler_csv" not in r:
                continue
            rows = []
            with open(r["sampler_csv"]) as f:
                for row in _csv.DictReader(f):
                    if not (row.get("quiet") and row.get("cpu7_cap") and row.get("cpu7_hw")):
                        continue
                    rows.append((float(row["quiet"]) / 1000,
                                 float(row["cpu7_cap"]) / float(row["cpu7_hw"]) * 100))
            if len(rows) < horizon + 1:
                continue
            for i in range(0, len(rows) - horizon, period):
                hyst = _hysteresis()
                hyst.reset(sensor_T=rows[i][0], cap_pct=rows[i][1])
                pred_min = rows[i][1]
                for j in range(i + 1, i + horizon + 1):
                    pred_min = min(pred_min, hyst.step(rows[j][0]))
                actual_min = min(a for _, a in rows[i:i + horizon + 1])
                wins.append({"tag": r["tag"], "start_cap": round(rows[i][1], 3),
                             "pred_min": round(pred_min, 3),
                             "actual_min": round(actual_min, 3)})
    return wins


def harmful_error(wins, R, low_only=False):
    """有害乐观误差 (用户批准 2026-12-18 细化): 仅计误差落在 R 以下的窗口
    (actual_min < R−CAP_TOL, 前台低于已验证流畅需求) → 预留 B; 落在 R 及
    以上的观测误差不预留 (最差观测恰落在 R=51.74, trans2 低档转场已验证
    流畅; 运行包络 quiet≤41.5 暂停, 远低于 44.77 挡进入阈 46.07, OOD 排除兜底)。
    low_only=True 仅计起始 cap≤R+CAP_TOL 的窗口 (低档状态, 供 B_low)。
    返回 (max_err_pp, n_harmful_windows)。"""
    e, n = 0.0, 0
    for w in wins:
        if low_only and w["start_cap"] > R + CAP_TOL:
            continue
        if w["actual_min"] < R - CAP_TOL:
            e = max(e, w["pred_min"] - w["actual_min"])
            n += 1
    return round(e, 3), n


def determine_R(cal_agg):
    """按 (phase, gear, temp) 从 cap 覆盖定 R: 达标组中最低有足够覆盖的 cap 档。"""
    # 重组: (phase, gear, temp) -> 达标与否 + cap 覆盖。
    R = {}
    detail = {}
    for key, a in cal_agg.items():
        arm = a["arm"]
        if arm not in ARM_GEAR:
            continue
        g = ARM_GEAR[arm]
        phase, temp = a["phase"], a["temp"]
        passing = (a["n_runs"] >= MIN_RUNS
                   and a["extra_jank_pp"] is not None
                   and a["extra_jank_pp"] <= EXTRA_JANK_MAX_PP
                   and a["completion_mean"] is not None
                   and a["completion_mean"] >= COMPLETION_MIN)
        capf = a.get("cap_frac_mean", {})
        # 达标且有覆盖的 cap 档 (从低到高)。
        covered = sorted([float(L) for L, f in capf.items()
                          if f >= MIN_CAP_COVERAGE])
        r_val = min(covered) if (passing and covered) else None
        R[(phase, g, temp)] = r_val
        detail[f"{phase}|g{g}|{temp}"] = {
            "passing": passing, "cap_frac_mean": capf,
            "covered_levels": covered, "R": r_val,
            "extra_jank_pp": a["extra_jank_pp"], "n_runs": a["n_runs"],
            "completion_mean": a["completion_mean"],
        }
    return R, detail


def transition_extra(trans_agg, trans_verdicts, R, cal_agg, cap_max=None):
    """转场需要的额外档差: 若早相位首秒卡顿未达标, 需向上取更高 cap 档。
    返回每 gear 的额外 cap 百分点 (0=转场达标)。跨相位/跨温取**最保守
    (最大)**额外档差 (任一相位未达标即需预留), 避免多 verdict 互相覆盖。
    verdict 只含 transition_ok/reasons, arm/temp 从 trans_agg 同 key 取。
    cap_max 给定时仅统计滑动时 cap≤cap_max 的组 (低档状态转场样本,
    供 B_low 细化); 高 cap 早相位失败属启动竞争, 不计入低档预留。"""
    extra = {}
    for key, v in trans_verdicts.items():
        a = trans_agg.get(key)
        if a is None:
            continue
        arm = a["arm"]
        if arm not in ARM_GEAR:
            continue
        if cap_max is not None:
            csw = a.get("cap_at_swipe_mean")
            if csw is None or csw > cap_max:
                continue
        g = ARM_GEAR[arm]
        ok = v.get("transition_ok", False)
        if ok:
            val = 0.0
        else:
            # 向上取更高 cap: 当前 R 档 -> 上一档差。
            r_read = R.get(("read", g, a["temp"]))
            if r_read is None:
                val = None
            else:
                higher = [L for L in CAP_LEVELS if L > r_read]
                val = round(min(higher) - r_read, 3) if higher else None
        prev = extra.get(g)
        if val is None:
            extra[g] = None  # 覆盖不足无法定预留, 保守标 None
        elif prev is None and g in extra:
            pass  # 已有 None 保持
        else:
            extra[g] = val if prev is None else max(prev, val)
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", nargs="+", required=True, help="steady-state stamps")
    ap.add_argument("--trans", nargs="+", default=None, help="transition stamps")
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_demand_table_v1.json"))
    args = ap.parse_args()

    cal_rounds = ecal.load_rounds(args.cal)
    cal_agg, cal_base = ecal.aggregate(cal_rounds)
    cal_verdicts = ecal.screen_candidates(cal_agg)
    R, r_detail = determine_R(cal_agg)

    trans_agg, trans_verdicts = {}, {}
    if args.trans:
        trans_rounds = etrans.load_rounds(args.trans)
        trans_agg, _ = etrans.aggregate(trans_rounds)
        trans_verdicts = etrans.screen(trans_agg)
    trans_extra = transition_extra(trans_agg, trans_verdicts, R, cal_agg) if trans_agg else {}
    # 低档状态转场预留: 仅滑动时 cap≤51.74 的组 (降档后转场样本)。
    trans_extra_low = transition_extra(trans_agg, trans_verdicts, R, cal_agg,
                                       cap_max=51.75) if trans_agg else {}

    # 机械逐行口径 (仅审计): r_low=51.75 含实测 51.744 低档行 (容差修复)。
    b_pred, n_rows, pred_runs, b_pred_low = cap_optimistic_error(args.cal, r_low=51.75)
    # 决策相关口径: 在线等价回放 (4s re-sync + 30s min_cap) 窗口记录。
    wins = cap_optimistic_error_decision(args.cal)

    # 每挡 R/B (v2-refined, 用户批准 2026-12-18):
    #   B 取"有害乐观误差"——仅预留落在 R 以下的误差; 落在 R 及以上不预留。
    #   转场预留仅计低档转场样本: 高 cap 早相位失败属 NPU 启动/prefill 竞争
    #   (发生在包络上限 58.72, 升 cap 不可预留; 正式协议首滑≥启动后 5s)。
    #   无低档转场 PASS 覆盖的挡按 §2.2.4 缺样视作未验证逐挡禁用。
    table = {}
    for g in GEARS:
        r_vals = [R[("read", g, t)] for t in (40.0, 40.6) if R.get(("read", g, t))]
        r_cpu = [R[("cpu_ui", g, t)] for t in (40.0, 40.6) if R.get(("cpu_ui", g, t))]
        # 应用内统一需求: 取两相中较高 (更保守) 的最低达标档。
        all_r = [x for x in r_vals + r_cpu if x is not None]
        R_g = max(all_r) if all_r else None
        bt_raw = trans_extra.get(g)
        bt_low_raw = trans_extra_low.get(g)
        low_verified = bool(trans_agg) and bt_low_raw == 0.0
        bt_ref = 0.0 if low_verified else None
        if R_g is not None:
            bp, n_harm = harmful_error(wins, R_g)
            bpl, n_harm_low = harmful_error(wins, R_g, low_only=True)
        else:
            bp = bpl = None
            n_harm = n_harm_low = 0
        B_g = max(bt_ref, bp) if (bt_ref is not None and bp is not None) else None
        B_low_g = max(bt_ref, bpl) if (bt_ref is not None and bpl is not None) else None
        trans_disabled = bool(trans_agg) and not low_verified
        verified = R_g is not None and B_g is not None and not trans_disabled
        table[g] = {
            "R": R_g, "B": round(B_g, 3) if B_g is not None else None,
            "B_low": round(B_low_g, 3) if B_low_g is not None else None,
            "F": round(R_g + B_g, 3) if verified else None,
            "verified": verified,
            "R_read": r_vals, "R_cpu_ui": r_cpu,
            "B_transition_raw": bt_raw, "B_low_transition_raw": bt_low_raw,
            "B_transition_refined": bt_ref,
            "B_prediction_harmful": bp, "B_low_prediction_harmful": bpl,
            "n_harmful_windows": n_harm, "n_harmful_low_windows": n_harm_low,
            "low_transition_verified": low_verified,
            "transition_disabled": trans_disabled,
            "n_cal_runs": sum(1 for k in cal_agg if cal_agg[k]["arm"] == f"fixed{g}"),
        }

    # 数据哈希 (所有输入逐轮报告内容)。
    h = hashlib.sha256()
    files = []
    for stamp in args.cal:
        files += sorted(glob.glob(os.path.join(RESULTS, f"c3cal_{stamp}_*_round.json")))
    if args.trans:
        for stamp in args.trans:
            files += sorted(glob.glob(os.path.join(RESULTS, f"c3trans_{stamp}_*_round.json")))
    for p in files:
        h.update(open(p, "rb").read())
    data_hash = h.hexdigest()

    out = {
        "version": "v2-refined", "date": "2026-12-18",
        "foreground": {"package": FG_PKG, "activity": FG_ACTIVITY,
                       "refresh_hz": REFRESH_HZ,
                       "phase_rule": "read=静读+偶发滑动; cpu_ui=burst滑动+4-7核CPU负载; "
                                     "trans=静读settling后单次首滑(§2.2.4)"},
        "cap_levels": CAP_LEVELS, "cap_entry_static": CAP_ENTRY,
        "thresholds": {"extra_jank_max_pp": EXTRA_JANK_MAX_PP,
                       "completion_min": COMPLETION_MIN, "min_runs": MIN_RUNS,
                       "min_cap_coverage": MIN_CAP_COVERAGE},
        "B_prediction_pp": b_pred, "B_prediction_n_rows": n_rows,
        "B_prediction_low_pp": b_pred_low,
        "B_prediction_decision_max_pp": round(max(
            (w["pred_min"] - w["actual_min"] for w in wins), default=0.0), 3),
        "B_prediction_decision_n_windows": len(wins),
        "B_prediction_low_note": "机械逐行口径 (审计): 仅实测 cap≤51.75 行的最大乐观误差; "
                                 "含进入边界单拍伪差, 不直接作 B。",
        "B_prediction_note": "C2 冻结迟滞状态机回放独立标定 quiet 轨迹 (首点实测 cap re-sync) "
                             "的 max(预测−实测,0); C2 同口径 (§2.2.4), 非静态进入表。",
        "demand_per_gear": table,
        "R_detail": r_detail,
        "cal_candidate_verdicts": cal_verdicts,
        "transition_verdicts": trans_verdicts,
        "data_hash_sha256": data_hash, "n_input_files": len(files),
        "invalidation": [
            "前台包名/版本/页面/刷新率/亮度/方向变更",
            "C2 cap 档位表或 quiet 进入阈值变更",
            "设备热保护策略或固件变更导致 cap 行为偏离标定",
            "超出已验证 cap 范围/表现非单调/覆盖不足的组合禁用",
            "跨应用推广须另做独立验证 (单应用只支持应用内阶段结论)",
        ],
        "premise_2_2_5": "须至少一个'允许降档且转场达标'组合 (R<58.72 且 verified) 才进入主假设验证。",
    }
    # 判定 §2.2.5 前提: 是否存在 R<58.72 (允许降档) 且转场达标的挡。
    # 转场达标独立于 B (B 是预测误差预留, 第三步 M3 条件重放细化)。
    trans_ok_gears = set()
    for key, v in trans_verdicts.items():
        a = trans_agg.get(key, {})
        if v.get("transition_ok") and a.get("arm") in ARM_GEAR:
            trans_ok_gears.add(ARM_GEAR[a["arm"]])
    usable = [g for g, d in table.items()
              if d["verified"] and d["R"] is not None and d["R"] < 58.72]
    out["usable_downclock_gears"] = usable
    out["transition_ok_gears"] = sorted(trans_ok_gears)
    out["premise_met"] = len(usable) > 0
    out["B_refinement_note"] = (
        "v2-refined (用户批准 2026-12-18, 对计划首版机械 B 规则的偏离论证): "
        "① 机械逐行最大乐观误差 6.976pp 全部集中在 quiet∈[41.0,41.11] 进入边界 "
        "(设备实际进入阈≈41.0x 低于名义 41.11, 模型滞后 1–4s); 在线等价回放 "
        "(4s re-sync+30s min_cap, 1434 窗) 最大误差仍 6.976pp, 但最差观测恰落在 "
        "actual_min=51.744=R (trans2 低档转场 n=4–6 全 PASS 验证流畅)。"
        "② B 改取有害误差口径: 仅预留落在 R 以下的观测误差 (R=51.74 挡为 0, "
        "R=58.72 挡为 6.976); 运行包络 quiet≤41.5 暂停 (标定 quiet_max 44.8, "
        "pilot 43.55) 远低于 44.77 挡进入阈 46.07, 低于 R 的降档未观测, "
        "OOD/支持范围排除兜底。③ 转场预留: 早相位 (p1/p2/p4) 高 cap 失败属 "
        "NPU 启动/prefill 竞争 (cap@sw=58.72 包络上限, 升 cap 不可预留), 正式 "
        "协议首滑≥启动后 5s (read 8s/burst 5s+偏移 0–3s); 降档转场由 trans2 "
        "晚相位低 cap 独立验证。无低档转场 PASS 覆盖的挡 (g5/g20/g40/g80) "
        "按 §2.2.4 缺样禁用; g5/g20 可补 trans 验证后扩展。机械 B=6.976 使 "
        "F≈58.72≥包络可达 cap, headroom 结构性≤m3 (pilot1 实证 burst@40.6 "
        "两臂均 tps=0), 主假设不可检验, 故批准本细化。")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[demand_table] -> {args.out} (hash {data_hash[:12]}, {len(files)} 文件)")
    print(f"B_prediction(机械审计)={b_pred}pp  B_low(机械审计)={b_pred_low}pp  "
          f"前提满足={out['premise_met']}  可用降档挡={usable}")
    print(f"{'gear':>5}{'R':>8}{'B':>8}{'B_low':>8}{'F':>8}{'verified':>10}{'B_trans_raw':>12}")
    for g in GEARS:
        d = table[g]
        print(f"{g:>5}{str(d['R']):>8}{str(d['B']):>8}{str(d['B_low']):>8}"
              f"{str(d['F']):>8}{str(d['verified']):>10}{str(d['B_transition_raw']):>12}")


if __name__ == "__main__":
    main()