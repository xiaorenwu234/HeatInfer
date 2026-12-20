#!/usr/bin/env python3
"""C3 formal1 可复现统计复核 (用户审计口径)。

修正原 paired_bootstrap 的零吞吐分层排除缺陷:
  旧版 ratio=True 时 b=0 → val=None → valid_layers 排除整层,
  导致 40.6°C 两个温度层全丢, +8.01% 仅基于 6/12 完整区组。
修正后采用 ratio-of-grand-means (先层内平均各臂, 再汇总求比值),
  保留全部 12 完整区组 (4 层), 得 -18.25% CI[-36.08%, +13.26%]。

本脚本独立于 eval_c3 的 judgment 管线, 直接读 per_round 数据重算:
  1. 逐层均值表 (headroom / m3 / ratio)
  2. 全 12 区组 bootstrap CI (ratio-of-grand-means + 绝对差)
  3. 决策分布统计 (暂停率 / 各挡运行次数)
  4. 固定臂热保护不对称审计 (峰值温度)

用法:
  python3 -B heatinfer/audit_c3_formal1.py [--eval results/c3_eval_formal1.json]
输出:
  results/c3_formal1_audit.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import eval_c3 as ev  # noqa: E402

SEED = 20261218
N_BOOT = 10000


def layer_table(blocks):
    """逐层 (scene, init_temp) 均值表。"""
    layers = defaultdict(lambda: {"headroom": [], "m3": [], "blocks": []})
    for bid, arms in sorted(blocks.items()):
        if "headroom" not in arms or "m3" not in arms:
            continue
        a = arms["headroom"].get("effective_tps")
        b = arms["m3"].get("effective_tps")
        if a is None or b is None:
            continue
        L = (arms["headroom"]["scene"], arms["headroom"]["init_temp"])
        layers[L]["headroom"].append(a)
        layers[L]["m3"].append(b)
        layers[L]["blocks"].append(bid)
    table = []
    for L in sorted(layers):
        d = layers[L]
        ma = float(np.mean(d["headroom"]))
        mb = float(np.mean(d["m3"]))
        ratio = (ma / mb - 1.0) if mb > 0 else None
        table.append({"scene": L[0], "init_temp": L[1],
                      "n_blocks": len(d["blocks"]),
                      "headroom_mean_tps": round(ma, 4),
                      "m3_mean_tps": round(mb, 4),
                      "ratio_minus_one": round(ratio, 4) if ratio is not None else None,
                      "blocks": d["blocks"]})
    return table


def decision_stats(evals):
    """动态臂决策分布 (从 per_round 汇总字段统计)。"""
    stats = {}
    for arm in ("headroom", "m3"):
        rounds = [e for e in evals if e.get("arm") == arm
                  and not e.get("failed")]
        n_decisions = 0
        n_pause = 0
        gear_counts = defaultdict(int)
        for r in rounds:
            nt = r.get("n_ticks", 0)
            n_decisions += nt
            gd = r.get("gear_distribution", {})
            for g, cnt in gd.items():
                if int(g) == -1:
                    n_pause += cnt
                else:
                    gear_counts[int(g)] += cnt
        stats[arm] = {
            "n_rounds": len(rounds),
            "n_decisions": n_decisions,
            "n_pause": n_pause,
            "pause_rate": round(n_pause / n_decisions, 4) if n_decisions else None,
            "gear_run_counts": dict(sorted(gear_counts.items())),
        }
    return stats


def fixed_arm_thermal(evals):
    """固定臂峰值温度审计 (无 41.5°C 暂停逻辑)。"""
    out = {}
    for arm in ("fixed10", "fixed20"):
        rounds = [e for e in evals if e.get("arm") == arm
                  and not e.get("failed")]
        peaks = [r["quiet_max_C"] for r in rounds
                 if r.get("quiet_max_C") is not None]
        out[arm] = {
            "n_rounds": len(rounds),
            "peak_quiet_max": round(max(peaks), 3) if peaks else None,
            "peak_quiet_mean": round(float(np.mean(peaks)), 3) if peaks else None,
            "n_above_41_5": sum(1 for p in peaks if p >= 41.5),
            "note": "固定臂无 quiet>=41.5 暂停, 仅 hard_limit 中止",
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default=os.path.join(RESULTS, "c3_eval_formal1.json"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_formal1_audit.json"))
    args = ap.parse_args()

    data = json.load(open(args.eval))
    evals = data["per_round"]
    blocks = ev.by_block(evals)
    complete = {bid: arms for bid, arms in blocks.items() if len(arms) >= 6}

    # 1. 逐层均值表
    table = layer_table(complete)

    # 2. 修正 bootstrap
    pb_ratio = ev.paired_bootstrap(complete, "headroom", "m3",
                                   "effective_tps", ratio=True)
    pb_abs = ev.paired_bootstrap(complete, "headroom", "m3",
                                 "effective_tps", ratio=False)

    # 3. 决策分布
    decisions = decision_stats(evals)

    # 4. 固定臂热保护
    thermal = fixed_arm_thermal(evals)

    # 5. 旧版 bug 复现 (仅低温层)
    old_layers = {L: v for L, v in
                  {(arms["headroom"]["scene"], arms["headroom"]["init_temp"]): None
                   for arms in complete.values()}.items()}
    # 直接用旧逻辑: 排除含 b=0 的层
    bug_layers = defaultdict(list)
    for bid, arms in complete.items():
        a = arms["headroom"]["effective_tps"]
        b = arms["m3"]["effective_tps"]
        L = (arms["headroom"]["scene"], arms["headroom"]["init_temp"])
        val = (a / b - 1.0) if b else None
        bug_layers[L].append(val)
    bug_valid = {L: v for L, v in bug_layers.items()
                 if all(x is not None for x in v)}
    bug_point = float(np.mean([np.mean(v) for v in bug_valid.values()]))

    audit = {
        "description": "C3 formal1 统计复核 (修正零吞吐分层排除)",
        "eval_source": os.path.basename(args.eval),
        "n_rounds": len(evals),
        "n_complete_blocks": len(complete),
        "layer_table": table,
        "corrected_ratio": {
            "method": "ratio-of-grand-means (层等权, 先层内平均再汇总求比)",
            "mean_ratio_minus_one": pb_ratio["mean_diff"],
            "ci_lo": pb_ratio["ci_lo"], "ci_hi": pb_ratio["ci_hi"],
            "n_blocks": pb_ratio["n_blocks"], "n_layers": pb_ratio["n_layers"],
        },
        "absolute_diff": {
            "mean_diff_tps": pb_abs["mean_diff"],
            "ci_lo": pb_abs["ci_lo"], "ci_hi": pb_abs["ci_hi"],
        },
        "old_bug": {
            "description": "旧版 valid_layers 排除含 b=0 的整层",
            "n_valid_layers": len(bug_valid),
            "valid_layer_keys": [list(L) for L in sorted(bug_valid)],
            "n_blocks_used": sum(len(v) for v in bug_valid.values()),
            "biased_mean_ratio": round(bug_point, 4),
            "note": "仅 6 个低初温区组, 高温层全丢, 正结果被人为放大",
        },
        "decision_stats": decisions,
        "fixed_arm_thermal": thermal,
        "seed": SEED, "n_boot": N_BOOT,
    }
    with open(args.out, "w") as f:
        json.dump(audit, f, ensure_ascii=False, indent=1)
    print(f"[audit] {len(complete)} complete blocks, {len(table)} layers")
    print(f"[audit] corrected ratio = {pb_ratio['mean_diff']:.4f} "
          f"CI [{pb_ratio['ci_lo']:.4f}, {pb_ratio['ci_hi']:.4f}]")
    print(f"[audit] old bug ratio = {bug_point:.4f} "
          f"(only {sum(len(v) for v in bug_valid.values())} blocks)")
    print(f"[audit] → {args.out}")


if __name__ == "__main__":
    main()