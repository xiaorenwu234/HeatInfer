#!/usr/bin/env python3
"""C3 final P1 离线重判 (质量规则语义修正后, 最终收尾计划 §4 P1/§4.3)。

背景: 初版 judge_round 把 1.0pp 当**逐轮绝对**卡顿上限套到所有臂, 误将 burst
fg_only 基线 (45 滑动天然 ~1.8pp) 判无效。计划原文 (§4 P1) 明确: "先在独占数据上
约定绝对流畅度上限...再用**额外卡顿 <=1 个百分点**...作候选筛选。独占自身不合格
的场景单列"; §4.3 "卡顿率**增量**单侧 95% 上界 <=1pp"。即 1.0pp 是**增量**门槛,
绝对上限**分场景**从 fg_only mean+3std 锁定, fg_only 基线不被绝对上限判失败。

本脚本用修正后的 run_c3_p1_batch.judge_round (结构有效) + aggregate (分场景绝对
锁定 + 增量质量 + 单侧95%上界) 对**已保存的真机逐轮报告**离线重判, 不重跑设备。
覆写 c3_p1_calibration_<stamp>.json 与规则文件 (修正语义, 阈值 1.0pp 不变)。
用法: python3 -B heatinfer/c3_p1_reaggregate.py --stamp p1a
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
sys.path.insert(0, HERE)
import run_c3_p1_batch as batch  # noqa: E402  (修正后的 judge_round/aggregate)

RULES_PATH = os.path.join(FINAL_DIR, "c3_p1_quality_rules.json")


def corrected_rules(old):
    """把旧规则转换为修正语义 (阈值 1.0pp 不变, 仅澄清绝对/增量分离)。"""
    r = json.loads(json.dumps(old))            # deep copy
    vr = r["valid_round"]
    inc = vr.pop("jank_pct_max_pp", 1.0)       # 旧"绝对"值实为增量门槛
    r["quality_gate"] = {
        "jank_increment_max_pp": inc,
        "increment_one_sided_95_ub_max_pp": inc,
        "probe20_absolute_le_scene_target": True,
        "note": "1.0pp 是 probe20-fg_only 增量门槛 (§4 P1/§4.3), 非逐轮绝对上限; "
                "绝对上限分场景从 fg_only mean+3std 锁定; fg_only 基线不被绝对上限判失败。",
    }
    r["valid_pair"]["both_arms_structurally_valid"] = True
    r["valid_pair"]["quality_pass_required"] = True
    r["absolute_fluency_target"] = {
        "metric": "jank_pct",
        "source": "fg_only 独立前台对照 (无后台) 的 P1 实测基线, 分场景",
        "lock_rule": "分场景取 fg_only 结构有效轮 jank_pct 的 mean+3*std 作为绝对流畅度上限 "
                     "(§4 P1 独占数据锁定); 先写规则, 数值待 P1 跑完锁定; 不与 1.0pp 取小 "
                     "(1.0pp 是增量门槛, 语义不同)。",
        "status": "pending_lock",
        "per_scene": {},
    }
    r["semantic_correction"] = {
        "stamp": "2026-12-20",
        "reason": "初版误把 1.0pp 当逐轮绝对上限套到 fg_only 基线, 致 burst fg_only "
                  "(天然 ~1.8pp) 误判无效。按计划原文修正为增量门槛 + 分场景绝对锁定。",
        "threshold_unchanged": True,
        "locked_before_candidates": True,
    }
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", default="p1a")
    ap.add_argument("--rules", default=RULES_PATH)
    args = ap.parse_args()
    old_rules = json.load(open(args.rules))
    rules = corrected_rules(old_rules)

    pattern = os.path.join(FINAL_DIR, f"c3final_P1_*_{args.stamp}_round.json")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[reagg] 无 {pattern} 报告, 退出")
        sys.exit(1)
    results = []
    for f in files:
        report = json.load(open(f))
        tag = report["tag"]
        ticks_path = os.path.join(FINAL_DIR, f"{tag}_ticks.json")
        ticks = json.load(open(ticks_path)) if os.path.exists(ticks_path) else []
        valid, checks = batch.judge_round(report, ticks, rules)
        m = report.get("metrics", {})
        results.append({"tag": tag, "scene": report["scene"], "arm": report["arm"],
                        "repeat": report["repeat"], "valid": valid, "checks": checks,
                        "jank_pct": m.get("jank_pct"),
                        "effective_tps": m.get("effective_tps"),
                        "low_cap_tick_fraction": report.get("low_cap_tick_fraction"),
                        "abort_reason": report.get("abort_reason")})
        print(f"[reagg] {tag} structural_valid={valid} jank={m.get('jank_pct')}")

    summary = batch.aggregate(results, rules)
    out = {"stamp": args.stamp, "rules_path": args.rules,
           "rules_locked_before_candidates": rules["locked_before_candidates"],
           "semantic_correction": rules["semantic_correction"],
           "rounds": results, "summary": summary,
           "reaggregated": True}
    out_path = os.path.join(FINAL_DIR, f"c3_p1_calibration_{args.stamp}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    # 回写分场景锁定目标到规则。
    rules["absolute_fluency_target"]["per_scene"] = \
        summary["absolute_fluency_target"]["per_scene"]
    rules["absolute_fluency_target"]["status"] = (
        "locked" if any(s["status"] == "locked"
                        for s in summary["absolute_fluency_target"]["per_scene"].values())
        else "no_valid_fg_only")
    with open(args.rules, "w") as f:
        json.dump(rules, f, indent=2, ensure_ascii=False)

    print(f"[reagg] 结构有效轮 {summary['n_valid_rounds']}/{summary['n_rounds']}")
    for scene, p in summary["pairs"].items():
        print(f"  {scene}: 质量配对={p['n_valid_pairs']}/{p['n_structural_pairs']} "
              f"meets_min={p['meets_min']} 增量95%上界={p['increment_one_sided_95_ub_pp']}pp "
              f"绝对目标={p['absolute_target_pp']}pp")
    print(f"[reagg] → {out_path}")


if __name__ == "__main__":
    main()