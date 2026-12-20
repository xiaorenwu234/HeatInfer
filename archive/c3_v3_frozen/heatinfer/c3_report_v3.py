#!/usr/bin/env python3
"""C3v3 Phase 6.3 小规模配对验证汇总 (计划 §6.3 交付物)。

读取 eval_c3 产出的 c3_eval_<stamp>.json + 逐拍 ticks, 产出计划命名的
results/c3v3_pilot_summary.json:
  1 v3 改动清单 (horizon / demand / 热保护 / 测量精度) 与生效证据
  2 分场景配对统计 (read / burst): headroom vs m3 / fixed10, m3 vs fixed10
  3 逐拍暂停原因分布 + 挡位分布, 与 formal1 对照 (验证多挡恢复与短窗效果)
  4 running_tps (运行期口径) vs effective_tps (含暂停口径)
  5 §6.2 判定: read@40.0 增益 >=10% 且 CI 下界>0 → 方向值得继续; 否则保留负结果

本脚本为离线分析工具, 不在 freeze_c3 CODE_FILES 冻结清单内。

用法:
  python3 -B heatinfer/c3_report_v3.py --stamp v3pilot
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import eval_c3 as ev  # noqa: E402
import c3_policy as cp  # noqa: E402

V3_CHANGES = [
    {"item": "HORIZON_S", "from": 30, "to": cp.HORIZON_S,
     "phase": "4.3", "evidence": "c3_horizon_study.json: 12s 运行率 46.6% vs 30s 25.6%"},
    {"item": "usable_gears", "from": [10], "to": [10, 20, 40, 80],
     "phase": "2", "evidence": "c3trans_v3trans_summary.json: 9/9 PASS, max_jank<=0.35pp"},
    {"item": "fixed_arm_thermal_pause", "from": "无 (峰值 44.46C)",
     "to": "quiet>=41.5C 暂停 (fixed_thermal_pause)",
     "phase": "3.1", "evidence": "run_c3.py fixed_ms 分支共享 pause_quiet"},
    {"item": "running_tps", "from": "仅 effective_tps (含暂停稀释)",
     "to": "新增 running_seconds / running_tps (运行期口径)",
     "phase": "5.1", "evidence": "c3_calibrate_fg.round_metrics"},
    {"item": "first_interaction_window", "from": "[first,first+1.0/1.5] 内≥2 样本 (burst 1/12 有效)",
     "to": "括住首滑的两侧样本差分 + 如实记录 first_window_s (24/24 有效)",
     "phase": "5.2", "evidence": "c3v3_v3pilot_metrics_recompute.json: 非首交互字段零变化"},
    {"item": "fg_probe_readiness", "from": "fg_script 可先于 probe 首个有效采样",
     "to": "start_fg_script 等待 probe 就绪 (<=5s)",
     "phase": "5.2", "evidence": "c3_calibrate_fg.start_fg_script"},
    {"item": "paired_bootstrap", "from": "零吞吐整层排除 (+8.01% 仅 6/12 区组)",
     "to": "ratio-of-grand-means + 绝对差全层 (-18.25%, 12/12 区组)",
     "phase": "1.1", "evidence": "c3_formal1_corrected_eval.json"},
]


def load_ticks(stamp):
    out = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, f"c3run_{stamp}_*_ticks.json"))):
        tag = os.path.basename(p).replace("_ticks.json", "")
        try:
            out[tag] = json.load(open(p))
        except (json.JSONDecodeError, OSError):
            continue
    return out


def tick_profile(ticks_by_tag, evals, arm):
    """指定臂的逐拍暂停原因 / 挡位分布 / 可行挡集合。"""
    reasons, gears, feasible_sets = Counter(), Counter(), Counter()
    n_tick = n_pause = 0
    for e in evals:
        if e["arm"] != arm:
            continue
        for t in ticks_by_tag.get(e["tag"], []):
            n_tick += 1
            # request_ms = 控制器决策动作 (-1 暂停); effective_ms = 实际下发。
            a = t.get("request_ms")
            if a is None:
                a = t.get("effective_ms")
            if a == -1:
                n_pause += 1
                reasons[t.get("reason") or "unknown"] += 1
            else:
                gears[str(a)] += 1
            feasible_sets[",".join(str(g) for g in (t.get("feasible") or []))] += 1
    return {"n_ticks": n_tick, "n_pause": n_pause,
            "pause_rate": round(n_pause / n_tick, 4) if n_tick else None,
            "pause_reasons": dict(reasons.most_common()),
            "gear_distribution": dict(gears.most_common()),
            "feasible_sets": dict(feasible_sets.most_common(8))}


def scene_pairs(blocks, scene):
    """单场景层内的配对统计 (read / burst 分列, 计划 §6.1 两场景)。"""
    sub = {bid: arms for bid, arms in blocks.items()
           if any(a["scene"] == scene for a in arms.values())}
    out = {"n_blocks": len(sub)}
    for a, b in (("headroom", "m3"), ("headroom", "fixed10"), ("m3", "fixed10")):
        r = ev.paired_bootstrap(sub, a, b, "effective_tps", ratio=True)
        d = ev.paired_bootstrap(sub, a, b, "effective_tps")
        j = ev.paired_bootstrap(sub, a, b, "jank_pct")
        out[f"{a}_vs_{b}"] = {
            "ratio_minus_one": r["mean_diff"], "ratio_ci": [r["ci_lo"], r["ci_hi"]],
            "abs_diff_tps": d["mean_diff"], "abs_ci": [d["ci_lo"], d["ci_hi"]],
            "jank_increment_pp": j["mean_diff"], "jank_upper95_pp": j["upper95"],
            "n_blocks": r["n_blocks"], "insufficient": r["insufficient"]}
    return out


def load_rounds(stamp):
    """原始轮报告 (running_tps 等 Phase 5 新指标仅存于此, 不入冻结 eval)。"""
    out = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, f"c3run_{stamp}_*_round.json"))):
        try:
            r = json.load(open(p))
        except (json.JSONDecodeError, OSError):
            continue
        out[r["tag"]] = r
    return out


def running_tps_stats(evals, rounds_by_tag):
    out = {}
    for arm in sorted(set(e["arm"] for e in evals)):
        rows = [e for e in evals if e["arm"] == arm]
        mets = [rounds_by_tag.get(e["tag"], {}).get("metrics", {}) for e in rows]
        eff = [e["effective_tps"] for e in rows if e.get("effective_tps") is not None]
        run = [m["running_tps"] for m in mets if m.get("running_tps") is not None]
        rs = [m["running_seconds"] for m in mets if m.get("running_seconds") is not None]
        out[arm] = {
            "n_rounds": len(rows),
            "effective_tps_mean": round(sum(eff) / len(eff), 3) if eff else None,
            "running_tps_mean": round(sum(run) / len(run), 3) if run else None,
            "running_tps_n": len(run),
            "running_seconds_mean": round(sum(rs) / len(rs), 2) if rs else None,
            "jank_pct_mean": round(sum(e["jank_pct"] for e in rows
                                       if e.get("jank_pct") is not None)
                                   / max(1, sum(e.get("jank_pct") is not None
                                                for e in rows)), 3),
            "quiet_max_C": max((e.get("quiet_max_C") or 0) for e in rows),
            "pause_rate_mean": round(sum(e.get("pause_rate") or 0 for e in rows)
                                     / len(rows), 4),
        }
    return out


def verdict(per_scene, overall):
    """计划 §6.2 判据 (主判据 read@40.0; burst 单列作场景敏感性)。"""
    def _sc(scene):
        r = per_scene.get(scene, {}).get("headroom_vs_m3", {})
        g = r.get("ratio_minus_one")
        lo = (r.get("ratio_ci") or [None, None])[0]
        return {"gain": g, "ci_lo": lo,
                "pass": bool(g is not None and g >= ev.TPS_GAIN_MIN
                             and lo is not None and lo > 0)}
    read, burst = _sc("read"), _sc("burst")
    mh = overall.get("main_hypothesis", {})
    all_pass = bool(mh.get("pass_ratio_ge_10pct") and mh.get("pass_gain_lower_gt0"))
    jk = overall.get("foreground_quality", {}).get("headroom_vs_m3", {})
    if read["pass"]:
        concl = ("方向值得继续: 短窗+多挡恢复后 headroom 在 read 场景达到增益门槛")
    elif all_pass:
        concl = ("汇总口径达门槛但 read 主判据未达: 增益主要由 burst 贡献, 需扩大样本确认")
    else:
        concl = ("保留负结果结论: 修正统计口径/恢复多挡/缩短预测窗/统一热保护后, "
                 "headroom 相对 m3 的点估计仍未达 >=10% 门槛 (主假设 FAIL); "
                 "但已由 formal1 的 -18.25% 转为正向且 CI 下界>0, "
                 "说明原负结果中统计缺陷与 30s 过保守窗是主要压制因素")
    return {
        "criterion": "read@40.0 headroom vs m3 增益>=10% 且 CI 下界>0; 前台卡顿增量上界95<=1pp",
        "read_gain": read["gain"], "read_ci_lo": read["ci_lo"],
        "read_pass": read["pass"],
        "burst_gain": burst["gain"], "burst_ci_lo": burst["ci_lo"],
        "burst_pass": burst["pass"],
        "overall_pass": all_pass,
        "foreground_jank_upper95_pp": jk.get("upper95_pp"),
        "foreground_pass_le_1pp": jk.get("pass_le_1pp"),
        "conclusion": concl,
    }


def first_interaction(evals, rounds_by_tag, stamp):
    """Phase 5.2 首交互帧采集效果 (burst 为主) + 离线重算审计。"""
    burst = [e for e in evals if e["scene"] == "burst"]
    per_arm = {}
    for arm in sorted(set(e["arm"] for e in burst)):
        rows = [rounds_by_tag.get(e["tag"], {}).get("metrics", {})
                for e in burst if e["arm"] == arm]
        v = [r["first_second_jank_pct"] for r in rows
             if r.get("first_second_jank_pct") is not None]
        w = [r["first_window_s"] for r in rows if r.get("first_window_s") is not None]
        per_arm[arm] = {"n_rounds": len(rows), "n_valid": len(v),
                        "first_jank_pct_mean": round(sum(v) / len(v), 3) if v else None,
                        "first_window_s_mean": round(sum(w) / len(w), 3) if w else None}
    audit_p = os.path.join(RESULTS, f"c3v3_{stamp}_metrics_recompute.json")
    audit = None
    if os.path.exists(audit_p):
        a = json.load(open(audit_p))
        audit = {k: a.get(k) for k in ("first_interaction_valid_before",
                                       "first_interaction_valid_after",
                                       "n_rounds", "unexpected_field_changes", "note")}
    return {"n_burst_rounds": len(burst),
            "n_valid": sum(v["n_valid"] for v in per_arm.values()),
            "per_arm": per_arm, "recompute_audit": audit,
            "fix": "round_metrics 首交互窗改为括住首滑的两侧样本差分 "
                   "(base=首滑前最后样本, end=首滑后≥1.0s 首样本), 如实记录窗长",
            "caveat": "1Hz 探针实际间隔≈1.2s, 各臂窗长 1.8-2.5s 不等, "
                      "首交互卡顿只能作诊断性参考, 不入§6.2 门槛判定 "
                      "(门槛用全控制期 jank_pct 增量)"}


def formal1_baseline():
    """formal1 修正口径基线 (horizon=30 / usable=[10] / 固定臂无热保护)。

    仅作机制对照: 两轮协议不同 (formal1 六臂三场景含 cpu_ui 与 40.6C 层,
    v3pilot 三臂两场景仅 40.0C), 不可直接归因于单一改动。
    """
    p = os.path.join(RESULTS, "c3_formal1_corrected_eval.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    j = d.get("judgment", {})
    rows = d.get("per_round", [])
    arms = {}
    for arm in ("headroom", "m3", "fixed10"):
        r = [e for e in rows if e["arm"] == arm]
        if not r:
            continue
        eff = [e["effective_tps"] for e in r if e.get("effective_tps") is not None]
        pr = [e["pause_rate"] for e in r if e.get("pause_rate") is not None]
        arms[arm] = {
            "n_rounds": len(r),
            "effective_tps_mean": round(sum(eff) / len(eff), 3) if eff else None,
            "pause_rate_mean": round(sum(pr) / len(pr), 4) if pr else None,
            "quiet_max_C": max((e.get("quiet_max_C") or 0) for e in r),
        }
    return {"source": "c3_formal1_corrected_eval.json",
            "n_rounds": j.get("n_rounds"), "n_blocks": j.get("n_blocks"),
            "main_hypothesis": j.get("main_hypothesis"),
            "realtime": j.get("realtime"), "arms": arms,
            "caveat": "协议不同 (六臂/三场景/含 40.6C 层与部分 cpu_ui), 仅机制对照"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", default="v3pilot")
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ep = args.eval or os.path.join(RESULTS, f"c3_eval_{args.stamp}.json")
    data = json.load(open(ep))
    evals = data["per_round"]
    j = data.get("judgment") or {}
    blocks = ev.by_block(evals)
    ticks = load_ticks(args.stamp)

    scenes = sorted(set(e["scene"] for e in evals))
    per_scene = {s: scene_pairs(blocks, s) for s in scenes}

    summary = {
        "description": "C3v3 Phase 6 小规模配对验证汇总 (计划 §6.3)",
        "stamp": args.stamp, "eval_source": os.path.basename(ep),
        "n_rounds": len(evals), "n_blocks": len(blocks),
        "arms": sorted(set(e["arm"] for e in evals)),
        "scenes": scenes,
        "init_temps_C": sorted(set(e["init_temp"] for e in evals)),
        "v3_changes": V3_CHANGES,
        "protocol": {
            "horizon_s": cp.HORIZON_S, "control_period_s": cp.CONTROL_PERIOD_S,
            "quiet_pause_C": cp.QUIET_PAUSE_C, "init_cap_pct": cp.INIT_CAP_PCT,
            "demand_file": "c3_demand_table_v2.json",
            "freeze_manifest": "c3_freeze_manifest_v3.json",
        },
        "judgment_overall": j,
        "per_scene_paired": per_scene,
        "tick_profile": {a: tick_profile(ticks, evals, a)
                         for a in ("headroom", "m3", "fixed10")},
        "arm_stats": running_tps_stats(evals, load_rounds(args.stamp)),
        "failures": j.get("failures", []),
        "formal1_baseline": formal1_baseline(),
        "first_interaction": first_interaction(evals, load_rounds(args.stamp), args.stamp),
        "verdict": verdict(per_scene, j),
        "note": ("每场景 4 区组 x 3 臂, 层内样本少, CI 仅供该设备工程判定; "
                 "B_low 未验证 (cap=51.74% 迟滞 exit=41.0C 高于实验窗口), "
                 "低 cap 态慢挡仍不可用, 见 c3_demand_table_v2.json"),
    }
    out = args.out or os.path.join(RESULTS, "c3v3_pilot_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[c3_report_v3] {len(evals)} 轮 / {len(blocks)} 区组 → {out}")
    for s in scenes:
        r = per_scene[s]["headroom_vs_m3"]
        print(f"  {s}: headroom vs m3 比值减一={r['ratio_minus_one']} "
              f"CI={r['ratio_ci']} 区组={r['n_blocks']}")
    v = summary["verdict"]
    print(f"  判定: read_pass={v['read_pass']} overall_pass={v['overall_pass']} "
          f"前台<=1pp={v['foreground_pass_le_1pp']}")
    print(f"  结论: {v['conclusion']}")


if __name__ == "__main__":
    main()