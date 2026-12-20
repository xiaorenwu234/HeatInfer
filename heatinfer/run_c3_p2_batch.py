#!/usr/bin/env python3
"""C3 final P2 一次性开发筛选批量监督器 (最终收尾计划 §4 P2 / D3)。

20 轮 = 2 场景(read/burst) × 2 初温(40.0/40.6°C) × 1 组 × 5 臂
(fg_only/m3_ref/fixed10/strict_twin/headroom_final), 每轮 180s。
顺序在排程中固定 (规则文件预声明, 层内臂序按层索引旋转)。候选 A+B 已在
D2 固定, 不在同批挑最高分版本。每轮子进程隔离运行 run_c3_final.py
(--frozen, 冻结哈希校验通过才开跑; 异常轮排到队尾最多 2 次, 结构无效不重跑)。

主指标 Y = 设备时钟内完成 decode token 数 / 计划 180s (§1);
G = mean(Y_headroom_final)/mean(Y_m3_ref) - 1, 四层等权。
比较: vs m3_ref (主假设>20%) / vs fixed10 (配对差单侧95%下界>0, 工程诊断) /
vs strict_twin (降档贡献探索) / vs fg_only (前台损害增量<=1pp)。
差距拆解: ΔY = tps_m·Δrun/180 + run_h·Δtps/180 + B 段贡献。
筛选只提供继续投入与否的工程判断 (每层 1 组不能证明显著性);
通过 → 冻结确认版进 P3; 未通过 → 直接写结项报告。不据结果改阈值。

注意: 批量运行期间禁止编辑共享代码模块 (子进程逐轮 import, 中途改动致
前后轮语义不一致且冻结哈希失配)。WSL 后台务必 < /dev/null。
用法: python3 -B heatinfer/run_c3_p2_batch.py --stamp p2a [--dry-run]
输出: results/c3_final/c3_p2_screening_<stamp>.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import device  # noqa: E402
import c3_final_freeze as frz  # noqa: E402
import run_c3_p1_batch as p1b  # noqa: E402  (复用 planned_swipes)

RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
RULES_PATH = os.path.join(FINAL_DIR, "c3_p2_rules.json")
DEMAND = os.path.join(FINAL_DIR, "c3_demand_table_final.json")
PY = sys.executable
ARMS_BG = ("m3_ref", "fixed10", "strict_twin", "headroom_final")


def judge_round(report, rules):
    """P2 逐轮结构有效性 (质量/吞吐在配对级判)。返回 (valid, checks)。"""
    vr = rules["valid_round"]
    m = report.get("metrics", {})
    npu = report.get("npu") or {}
    b = report.get("b") or {}
    checks = {}
    checks["abort_null"] = report.get("abort_reason") is None
    early = npu.get("exited_early", False)
    checks["no_unexpected_early_exit"] = (
        not early or bool(npu.get("b_round_end_expiry")))
    checks["jank_measured"] = m.get("jank_pct") is not None
    planned = p1b.planned_swipes(report["scene"], report["duration_s"])
    done = m.get("swipes_completed", 0)
    comp = done / planned if planned else 0.0
    checks["completion"] = round(comp, 4)
    checks["completion_ge_min"] = comp >= vr["action_completion_min"]
    terr = m.get("action_timing_err_p95_s")
    checks["timing_le_max"] = (terr is not None
                               and terr <= vr["action_timing_err_p95_max_s"])
    if report["arm"] in ARMS_BG:
        checks["tokens_measured"] = m.get("completed_tokens") is not None
    # B 诊断 (不作结构门槛: 核验失败回退 A 是预声明行为)。
    if report["arm"] in ("headroom_final", "strict_twin"):
        evs = [e for e in b.get("events", []) if e.get("kind") == "b_expiry"]
        checks["b_enabled"] = b.get("enabled")
        checks["b_n_short_runs"] = b.get("n_short_runs", 0)
        checks["b_n_restarts"] = b.get("n_restarts", 0)
        checks["b_all_verified"] = all(e.get("verified") for e in evs)
        checks["b_degraded"] = b.get("disabled_reason") is not None
    valid = all(v for k, v in checks.items()
                if isinstance(v, bool)
                and k not in ("b_enabled", "b_all_verified", "b_degraded"))
    return valid, checks


def build_schedule(rules):
    sch = rules["schedule"]
    layers = [(s, t) for s in sch["scenes"] for t in sch["temps"]]
    arms = sch["arms"]
    queue = []
    for i, (scene, temp) in enumerate(layers):
        order = arms[i % len(arms):] + arms[:i % len(arms)]
        for arm in order:
            queue.append({"scene": scene, "temp": temp, "arm": arm,
                          "group": 1, "repeat": 1, "attempts": 0})
    return queue


def run_one(item, stamp, rules):
    """子进程隔离跑单轮 (异常不污染监督器; 心跳 daemon 随进程退出)。"""
    scene, temp, arm = item["scene"], item["temp"], item["arm"]
    tag = (f"c3final_P2_{scene}_{temp:.1f}C_r{item['repeat']:02d}_"
           f"{arm}_{stamp}")
    cmd = [PY, "-B", os.path.join(HERE, "run_c3_final.py"),
           "--phase", "P2", "--arm", arm, "--scene", scene,
           "--temp", str(temp), "--repeat", str(item["repeat"]),
           "--duration", str(rules["schedule"]["duration_s"]),
           "--recovery", str(rules["schedule"]["recovery_s"]),
           "--frozen", "--demand", DEMAND, "--stamp", stamp]
    log_path = os.path.join(FINAL_DIR, f"{tag}.runlog")
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf,
                              stderr=subprocess.STDOUT, cwd=ROOT, timeout=900)
    rp = os.path.join(FINAL_DIR, f"{tag}_round.json")
    if proc.returncode != 0 or not os.path.exists(rp):
        raise RuntimeError(f"rc={proc.returncode} round_report_missing "
                           f"(log: {os.path.basename(log_path)})")
    return json.load(open(rp)), tag


def run_batch(stamp, rules):
    queue = build_schedule(rules)
    max_retry = rules["retry_policy"]["max_retries_per_round"]
    results = []
    while queue:
        item = queue.pop(0)
        item["attempts"] += 1
        label = (f"{item['scene']}_{item['temp']:.1f}C_{item['arm']} "
                 f"(attempt {item['attempts']})")
        print(f"[p2_batch] 跑 {label}", flush=True)
        try:
            report, tag = run_one(item, stamp, rules)
            valid, checks = judge_round(report, rules)
            m = report.get("metrics", {})
            b = report.get("b") or {}
            results.append({
                "tag": tag, "scene": item["scene"], "temp": item["temp"],
                "arm": item["arm"], "group": item["group"],
                "repeat": item["repeat"], "valid": valid, "checks": checks,
                "jank_pct": m.get("jank_pct"),
                "completed_tokens": m.get("completed_tokens"),
                "Y": (round(m["completed_tokens"] / report["duration_s"], 4)
                      if m.get("completed_tokens") is not None else None),
                "effective_tps": m.get("effective_tps"),
                "running_seconds": m.get("running_seconds"),
                "running_tps": m.get("running_tps"),
                "quiet_max_C": m.get("quiet_max_C"),
                "b_n_short_runs": b.get("n_short_runs", 0),
                "b_accumulated_tokens": b.get("accumulated_tokens", 0),
                "b_segment_tokens": b.get("segment_tokens", 0),
                "b_degraded": b.get("disabled_reason"),
                "abort_reason": report.get("abort_reason")})
            print(f"[p2_batch] {tag} valid={valid} Y={results[-1]['Y']} "
                  f"jank={m.get('jank_pct')} b_runs={b.get('n_short_runs', 0)}",
                  flush=True)
        except Exception as e:
            print(f"[p2_batch] {label} 异常: {e}", flush=True)
            device.stop_load()
            results.append({"tag": None, "scene": item["scene"],
                            "temp": item["temp"], "arm": item["arm"],
                            "group": item["group"], "repeat": item["repeat"],
                            "valid": False, "checks": {"exception": str(e)},
                            "attempts": item["attempts"]})
            if item["attempts"] <= max_retry:
                queue.append(item)      # §3.3 排到队尾
                print(f"[p2_batch] {label} 重排队尾", flush=True)
        time.sleep(3)
    return results


def _one_sided_95_lb(vals):
    """配对差单侧 95% 下界 (t 分布): mean - t_0.95(n-1)*std/sqrt(n)。"""
    n = len(vals)
    if n == 0:
        return None
    mean = float(np.mean(vals))
    if n == 1:
        return mean
    from scipy.stats import t
    std = float(np.std(vals, ddof=1))
    return mean - float(t.ppf(0.95, n - 1)) * std / float(np.sqrt(n))


def aggregate(results, rules):
    """逐层配对 + 四层等权 G + 差距拆解 + 工程判断 (规则预声明, 不改阈值)。"""
    sch = rules["schedule"]
    layers = [(s, t) for s in sch["scenes"] for t in sch["temps"]]
    by = {}
    for r in results:
        if r.get("tag"):
            by[(r["scene"], r["temp"], r["arm"])] = r
    abs_target = {"read": 0.6104, "burst": 2.0921}   # P1 锁定 (诊断用)
    per_layer = {}
    g_layers, fixed_diffs, quality_ok_layers = [], [], []
    for scene, temp in layers:
        key = f"{scene}_{temp:.1f}C"
        arms = {a: by.get((scene, temp, a)) for a in sch["arms"]}
        h, m3 = arms["headroom_final"], arms["m3_ref"]
        f10, st, fg = arms["fixed10"], arms["strict_twin"], arms["fg_only"]
        structural = all(a is not None and a["valid"] for a in arms.values())
        entry = {"structural_valid": structural,
                 "arms": {a: ({"Y": r["Y"], "jank_pct": r["jank_pct"],
                               "running_seconds": r["running_seconds"],
                               "running_tps": r["running_tps"],
                               "b_n_short_runs": r.get("b_n_short_runs", 0),
                               "b_accumulated_tokens": r.get("b_accumulated_tokens", 0),
                               "b_segment_tokens": r.get("b_segment_tokens", 0)}
                              if r else None) for a, r in arms.items()}}
        if h and m3 and h["Y"] is not None and m3["Y"]:
            g = h["Y"] / m3["Y"] - 1
            entry["G_vs_m3"] = round(g, 4)
            g_layers.append(g)
            # 差距拆解: ΔY = tps_m·Δrun/180 + run_h·Δtps/180
            dur = sch["duration_s"]
            rh, rm = h["running_seconds"] or 0, m3["running_seconds"] or 0
            th, tm = h["running_tps"] or 0, m3["running_tps"] or 0
            entry["gap_decomposition"] = {
                "delta_Y": round(h["Y"] - m3["Y"], 4),
                "runtime_term": round(tm * (rh - rm) / dur, 4),
                "rate_term": round(rh * (th - tm) / dur, 4),
                "b_tokens_share": (round(h["b_segment_tokens"]
                                         / h["completed_tokens"], 4)
                                   if h.get("completed_tokens") else None)}
        if h and f10 and h["Y"] is not None and f10["Y"] is not None:
            d = h["Y"] - f10["Y"]
            entry["diff_vs_fixed10"] = round(d, 4)
            fixed_diffs.append(d)
        if h and st and h["Y"] is not None and st["Y"] is not None:
            entry["diff_vs_strict_twin"] = round(h["Y"] - st["Y"], 4)
        if h and fg and h["jank_pct"] is not None and fg["jank_pct"] is not None:
            inc = h["jank_pct"] - fg["jank_pct"]
            entry["jank_increment_vs_fg_only_pp"] = round(inc, 4)
            entry["jank_abs_target_pp"] = abs_target[scene]
            entry["jank_abs_le_target"] = h["jank_pct"] <= abs_target[scene]
            quality_ok_layers.append(inc <= 1.0)
        per_layer[key] = entry
    mean_g = float(np.mean(g_layers)) if len(g_layers) == len(layers) else None
    lb = _one_sided_95_lb(fixed_diffs)
    primary = mean_g is not None and mean_g > 0.20
    quality = bool(quality_ok_layers) and all(quality_ok_layers) \
        and len(quality_ok_layers) == len(layers)
    judgment = {
        "mean_G_four_layer_equal_weight": round(mean_g, 4) if mean_g is not None else None,
        "primary_gt_20pct": primary,
        "quality_gate_all_layers": quality,
        "fixed10_diff_one_sided_95_lb": round(lb, 4) if lb is not None else None,
        "fixed10_replacement_lb_gt_0": lb is not None and lb > 0,
        "all_layers_structural": all(e["structural_valid"] for e in per_layer.values()),
        "continue_to_P3": bool(primary and quality
                               and all(e["structural_valid"] for e in per_layer.values())),
        "note": rules["judgment_rule"]["note"],
    }
    return {"per_layer": per_layer, "judgment": judgment,
            "n_valid_rounds": sum(1 for r in results if r["valid"]),
            "n_rounds": len(results)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--rules", default=RULES_PATH)
    ap.add_argument("--dry-run", action="store_true", help="只打印排程不跑设备")
    args = ap.parse_args()
    rules = json.load(open(args.rules))
    assert rules["locked_before_screening"], "规则须先于筛选锁定"
    queue = build_schedule(rules)
    if args.dry_run:
        for i, q in enumerate(queue):
            print(f"{i+1:2d}. {q['scene']}_{q['temp']:.1f}C {q['arm']}")
        return
    manifest = frz.verify()         # 冻结哈希零失配才开跑 (§6 版本适配器)
    os.makedirs(FINAL_DIR, exist_ok=True)
    device.keep_awake()
    print(f"[p2_batch] 开始 P2 筛选 stamp={args.stamp} candidate={rules['candidate']} "
          f"freeze={manifest['stamp']} rounds={len(queue)}", flush=True)
    results = run_batch(args.stamp, rules)
    summary = aggregate(results, rules)
    out = {"stamp": args.stamp, "rules_path": args.rules,
           "candidate": rules["candidate"],
           "freeze_manifest_stamp": manifest["stamp"],
           "rules_locked_before_screening": rules["locked_before_screening"],
           "rounds": results, "summary": summary,
           "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_path = os.path.join(FINAL_DIR, f"c3_p2_screening_{args.stamp}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    j = summary["judgment"]
    print(f"[p2_batch] 完成 {summary['n_valid_rounds']}/{summary['n_rounds']} 结构有效; "
          f"meanG={j['mean_G_four_layer_equal_weight']} "
          f"primary={j['primary_gt_20pct']} quality={j['quality_gate_all_layers']} "
          f"fixed10_lb={j['fixed10_diff_one_sided_95_lb']} "
          f"continue_to_P3={j['continue_to_P3']}", flush=True)
    print(f"[p2_batch] 报告: {out_path}", flush=True)


if __name__ == "__main__":
    main()