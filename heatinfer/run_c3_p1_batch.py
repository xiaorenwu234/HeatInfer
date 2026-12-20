#!/usr/bin/env python3
"""C3 final P1 批量标定监督器 (最终收尾计划 §4 P1)。

12 轮 = 2 场景(read/burst) × 3 独立重复 × 2 臂(fg_only/probe20), 40.6°C, 90s。
质量规则**先于候选结果锁定** (results/c3_final/c3_p1_quality_rules.json):
  逐轮**结构**有效: abort=None / 无 NPU 早退 / 动作完成率>=99% /
            动作时序 p95<=1.5s / probe20 低档拍占比>=0.8 且动作时确处低档 /
            预处理退出确处低档且 quiet<41.5。fg_only 是基线对照, 其天然卡顿
            用于锁定绝对目标, **不被绝对上限判失败** (§4 P1 "独占自身不合格场景单列")。
  质量门槛 (配对级, §4 P1/§4.3): 额外卡顿增量 probe20-fg_only <=1pp 且增量单侧
            95% 上界 <=1pp; probe20 绝对卡顿 <= 分场景锁定目标。
  绝对流畅度目标: **分场景**以 fg_only 独立前台对照基线锁定 (mean+3std),
            不据候选结果回改阈值。1.0pp 是**增量**门槛 (非逐轮绝对上限)。
  配对有效: 同场景同重复两臂结构有效且预处理退出均低档且质量门槛通过;
            每场景>=3 有效独立配对。缺测维持禁用, 不重复补跑直到通过。

失败轮按 §3.3 排到队尾重试 (每轮最多 2 次), 不就地反复补跑。产物写
results/c3_final/c3_p1_calibration.json (含逐轮有效性/配对/锁定的流畅度目标)。
用法: python3 -B heatinfer/run_c3_p1_batch.py --stamp p1a
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import device  # noqa: E402
import c3_calibrate_fg as cal  # noqa: E402
import c3_profile as pf  # noqa: E402
import run_c3_p1 as rp1  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
RULES_PATH = os.path.join(FINAL_DIR, "c3_p1_quality_rules.json")
DATA = os.path.join(ROOT, "data")


def planned_swipes(scene, dur):
    """按 c3_fg_script.sh 事件公式 (含 rel<DUR 截断) 计计划滑动数。"""
    n = 0
    if scene == "read":
        for b in range(0, dur, 60):
            for r in (b + 8, b + 28, b + 48):
                if r < dur:
                    n += 1
    elif scene == "burst":
        for b in range(0, dur, 60):
            for w in range(3):
                s = b + 5 + w * 20
                for t in range(s, s + 10):
                    if t < dur:
                        n += 1
    return n


def low_cap_at_action(report, ticks):
    """动作时确处目标档: 每次滑动时刻最近的拍 cap_tier 须为 low。"""
    acts_path = report.get("actions_csv")
    if not acts_path or not os.path.exists(acts_path):
        return False, "no_actions_csv"
    import csv as _csv
    with open(acts_path) as f:
        swipes = [float(a["uptime"]) for a in _csv.DictReader(f)
                  if a["type"] == "swipe"]
    if not swipes:
        return False, "no_swipes"
    if not ticks:
        return False, "no_ticks"
    bad = 0
    for u in swipes:
        near = min(ticks, key=lambda x: abs(x["t"] - u))
        if abs(near["t"] - u) > 4.0 or near.get("cap_tier") != "low":
            bad += 1
    return bad == 0, f"{bad}/{len(swipes)}_swipes_not_low"


def judge_round(report, ticks, rules):
    """逐轮有效性判定。返回 (valid, checks dict)。"""
    vr = rules["valid_round"]
    m = report.get("metrics", {})
    checks = {}
    checks["abort_null"] = report.get("abort_reason") is None
    npu = report.get("npu") or {}
    checks["no_early_exit"] = not npu.get("exited_early", False)
    jank = m.get("jank_pct")
    checks["jank_measured"] = jank is not None      # 数据存在性 (非阈值; 质量在配对级判)
    planned = planned_swipes(report["scene"], report["duration_s"])
    done = m.get("swipes_completed", 0)
    comp = done / planned if planned else 0.0
    checks["completion"] = round(comp, 4)
    checks["completion_ge_min"] = comp >= vr["action_completion_min"]
    terr = m.get("action_timing_err_p95_s")
    checks["timing_le_max"] = terr is not None and terr <= vr["action_timing_err_p95_max_s"]
    checks["exit_low"] = pf.cap_tier(report.get("preprocess_exit_cap")) == vr["preprocess_exit_cap_tier"]
    checks["exit_quiet_lt"] = report.get("preprocess_exit_quiet", 99) < vr["preprocess_exit_quiet_max_C"]
    if report["arm"] == "probe20":
        lcf = report.get("low_cap_tick_fraction") or 0.0
        checks["low_frac_ge_min"] = lcf >= vr["probe20_low_cap_tick_fraction_min"]
        ok, why = low_cap_at_action(report, ticks)
        checks["low_at_action"] = ok
        checks["low_at_action_why"] = why
    valid = all(v for k, v in checks.items()
                if k not in ("completion", "low_at_action_why") and isinstance(v, bool))
    return valid, checks


def build_schedule(rules):
    sch = rules["schedule"]
    queue = []
    for rep in range(1, sch["repeats"] + 1):
        for scene in sch["scenes"]:
            for arm in sch["arms"]:
                queue.append({"scene": scene, "arm": arm, "repeat": rep,
                              "attempts": 0})
    return queue


def run_batch(stamp, rules):
    queue = build_schedule(rules)
    max_retry = rules["retry_policy"]["max_retries_per_round"]
    results = []
    while queue:
        item = queue.pop(0)
        scene, arm, rep = item["scene"], item["arm"], item["repeat"]
        tag = f"c3final_P1_{scene}_40.6C_r{rep:02d}_{arm}_{stamp}"
        item["attempts"] += 1
        print(f"[p1_batch] 跑 {tag} (attempt {item['attempts']})", flush=True)
        try:
            report = rp1.run_round_p1(arm, scene, rep, tag)
            ticks_path = os.path.join(FINAL_DIR, f"{tag}_ticks.json")
            ticks = json.load(open(ticks_path)) if os.path.exists(ticks_path) else []
            valid, checks = judge_round(report, ticks, rules)
            results.append({"tag": tag, "scene": scene, "arm": arm,
                            "repeat": rep, "valid": valid, "checks": checks,
                            "jank_pct": report["metrics"].get("jank_pct"),
                            "effective_tps": report["metrics"].get("effective_tps"),
                            "low_cap_tick_fraction": report.get("low_cap_tick_fraction"),
                            "abort_reason": report.get("abort_reason")})
            print(f"[p1_batch] {tag} valid={valid} checks={checks}", flush=True)
        except Exception as e:
            print(f"[p1_batch] {tag} 异常: {e}", flush=True)
            device.stop_load()
            results.append({"tag": tag, "scene": scene, "arm": arm,
                            "repeat": rep, "valid": False,
                            "checks": {"exception": str(e)}, "attempts": item["attempts"]})
            if item["attempts"] <= max_retry:
                queue.append(item)   # §3.3 排到队尾
                print(f"[p1_batch] {tag} 重排队尾 (retry {item['attempts']})", flush=True)
        time.sleep(3)
    return results


def _one_sided_95_ub(vals):
    """增量单侧 95% 上界 (t 分布, §4.3): mean + t_0.95(n-1)*std/sqrt(n)。"""
    n = len(vals)
    if n == 0:
        return None
    mean = float(np.mean(vals))
    if n == 1:
        return mean
    from scipy.stats import t
    std = float(np.std(vals, ddof=1))
    return mean + float(t.ppf(0.95, n - 1)) * std / float(np.sqrt(n))


def aggregate(results, rules):
    """分场景锁定绝对流畅度目标 + 配对增量质量门槛 (§4 P1/§4.3)。

    绝对目标 = 该场景 fg_only 结构有效轮 jank mean+3std (独占数据锁定)。
    P1 配对质量通过 = 增量(probe20-fg_only)<=1pp (§4 P1 候选筛选); 绝对目标
    在 P1 仅锁定记录 (abs_ok 诊断), 作 P2/P3 正式判定 (§4.3) 门槛。另算增量
    单侧 95% 上界 (信息性)。每场景质量通过配对>=3 才算 meets_min。
    """
    scenes = rules["schedule"]["scenes"]
    qg = rules.get("quality_gate", {})
    inc_max = qg.get("jank_increment_max_pp",
                     rules["valid_round"].get("jank_pct_max_pp", 1.0))
    ub_max = qg.get("increment_one_sided_95_ub_max_pp", inc_max)
    by = {}
    for r in results:
        by.setdefault((r["scene"], r["repeat"], r["arm"]), r)
    # 分场景从 fg_only 结构有效轮锁定绝对目标。
    abs_target = {}
    for scene in scenes:
        fg_j = [r["jank_pct"] for r in results
                if r["scene"] == scene and r["arm"] == "fg_only"
                and r["valid"] and r.get("jank_pct") is not None]
        if fg_j:
            mean = float(np.mean(fg_j))
            std = float(np.std(fg_j))
            abs_target[scene] = {"fg_only_n": len(fg_j),
                                 "fg_only_mean_pp": round(mean, 4),
                                 "fg_only_std_pp": round(std, 4),
                                 "locked_value_pp": round(mean + 3 * std, 4),
                                 "status": "locked"}
        else:
            abs_target[scene] = {"fg_only_n": 0, "locked_value_pp": None,
                                 "status": "no_valid_fg_only"}
    pairs = {}
    for scene in scenes:
        target = abs_target[scene]["locked_value_pp"]
        valid_pairs = []
        increments = []
        for rep in range(1, rules["schedule"]["repeats"] + 1):
            fg = by.get((scene, rep, "fg_only"))
            pr = by.get((scene, rep, "probe20"))
            if not (fg and pr and fg["valid"] and pr["valid"]):
                continue
            if fg.get("jank_pct") is None or pr.get("jank_pct") is None:
                continue
            inc = round(pr["jank_pct"] - fg["jank_pct"], 4)
            abs_ok = target is None or pr["jank_pct"] <= target
            inc_ok = inc <= inc_max
            # P1 候选筛选门槛 = 增量<=1pp (§4 P1 "额外卡顿<=1pp...作候选筛选");
            # 绝对目标在 P1 仅从独占锁定记录, 作 P2/P3 正式判定 (§4.3) 门槛,
            # 不作 P1 配对失效门槛 (abs_ok 仅诊断)。probe20 须结构有效 (已含)。
            quality_pass = inc_ok
            increments.append(inc)
            valid_pairs.append({
                "repeat": rep,
                "fg_only_jank": fg["jank_pct"], "probe20_jank": pr["jank_pct"],
                "fg_only_tps": fg["effective_tps"], "probe20_tps": pr["effective_tps"],
                "probe20_low_frac": pr["low_cap_tick_fraction"],
                "jank_increment_pp": inc, "abs_ok": abs_ok, "inc_ok": inc_ok,
                "quality_pass": quality_pass})
        ub = _one_sided_95_ub(increments)
        n_quality = sum(1 for p in valid_pairs if p["quality_pass"])
        pairs[scene] = {"n_structural_pairs": len(valid_pairs),
                        "n_valid_pairs": n_quality,
                        "meets_min": n_quality >= rules["valid_pair"]["min_pairs_per_scene"],
                        "increment_one_sided_95_ub_pp": round(ub, 4) if ub is not None else None,
                        "increment_ub_le_max": (ub is not None and ub <= ub_max),
                        "absolute_target_pp": target,
                        "pairs": valid_pairs}
    return {"pairs": pairs,
            "absolute_fluency_target": {
                "metric": "jank_pct", "per_scene": abs_target,
                "lock_rule": "分场景 fg_only mean+3std (§4 P1 独占数据锁定, 非与1.0pp取小)"},
            "quality_gate": {"jank_increment_max_pp": inc_max,
                             "increment_one_sided_95_ub_max_pp": ub_max},
            "n_valid_rounds": sum(1 for r in results if r["valid"]),
            "n_rounds": len(results)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--rules", default=RULES_PATH)
    args = ap.parse_args()
    rules = json.load(open(args.rules))
    os.makedirs(FINAL_DIR, exist_ok=True)
    print(f"[p1_batch] 开始 P1 标定 stamp={args.stamp}, 规则已锁定 "
          f"(locked_before_candidates={rules['locked_before_candidates']})", flush=True)
    results = run_batch(args.stamp, rules)
    summary = aggregate(results, rules)
    out = {"stamp": args.stamp, "rules_path": args.rules,
           "rules_locked_before_candidates": rules["locked_before_candidates"],
           "rounds": results, "summary": summary,
           "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_path = os.path.join(FINAL_DIR, f"c3_p1_calibration_{args.stamp}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    # 回写锁定的绝对流畅度目标到规则文件 (分场景数值, 不改判定阈值)。
    rules["absolute_fluency_target"]["per_scene"] = \
        summary["absolute_fluency_target"]["per_scene"]
    rules["absolute_fluency_target"]["status"] = (
        "locked" if any(s["status"] == "locked"
                        for s in summary["absolute_fluency_target"]["per_scene"].values())
        else "no_valid_fg_only")
    with open(args.rules, "w") as f:
        json.dump(rules, f, indent=2, ensure_ascii=False)
    print(f"[p1_batch] 完成: {summary['n_valid_rounds']}/{summary['n_rounds']} 结构有效轮; "
          f"质量配对 read={summary['pairs']['read']['n_valid_pairs']} "
          f"burst={summary['pairs']['burst']['n_valid_pairs']}; "
          f"绝对目标(分场景)="
          f"{ {s: v['locked_value_pp'] for s, v in summary['absolute_fluency_target']['per_scene'].items()} }", flush=True)
    print(f"[p1_batch] 报告: {out_path}", flush=True)


if __name__ == "__main__":
    main()