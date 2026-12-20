#!/usr/bin/env python3
"""C3v3 Phase 5.2 离线重算首交互窗 (不重采数据)。

背景: 冻结采集期 round_metrics 的首交互窗判据为 "[first, first+1.0/1.5] 内 ≥2
探针样本", 而 1Hz 探针实际间隔≈1.2s (dumpsys 开销), 导致 burst 首交互帧有效率
仅 1/12。Phase 5.2 已把判据改为括住首滑的两侧样本差分 (base/end), 并如实记录
窗长 first_window_s。

本脚本对已采集轮次用**修正后的冻结代码**重算 metrics: 原始 CSV (sampler/fg/
actions) 与 phases 完全不动, 仅重算派生指标; 逐字段比对证明除首交互窗相关字段
外其余指标逐位一致, 再写回 round json。原 metrics 备份到
results/c3v3_pilot_metrics_original.json 供审计。

用法:
  python3 -B heatinfer/c3_recompute_metrics.py --stamp v3pilot [--dry-run]
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import c3_calibrate_fg as cal  # noqa: E402

FIRST_KEYS = ("first_second_jank_pct", "first_window_s", "first_window_n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", default="v3pilot")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(RESULTS, f"c3run_{args.stamp}_*_round.json")))
    if not paths:
        raise SystemExit(f"无 c3run_{args.stamp}_*_round.json")
    originals, news, diffs, changed = {}, {}, [], []
    for p in paths:
        rep = json.load(open(p))
        old = rep.get("metrics", {})
        new = cal.round_metrics(rep)
        originals[rep["tag"]] = old
        news[rep["tag"]] = new
        d = {k: {"old": old.get(k), "new": new.get(k)}
             for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
        unexpected = [k for k in d if k not in FIRST_KEYS]
        diffs.append({"tag": rep["tag"], "arm": rep["arm"], "scene": rep["scene"],
                      "changed_fields": d, "unexpected_changes": unexpected})
        if unexpected:
            print(f"  !! {rep['tag']} 非首交互字段变化: {unexpected}", flush=True)
        if not args.dry_run:
            rep["metrics"] = new
            rep["metrics_recomputed"] = {
                "reason": "Phase 5.2 首交互窗判据修正 (原始 CSV 未改)",
                "tool": "c3_recompute_metrics.py",
                "changed_fields": sorted(d),
            }
            with open(p, "w") as f:
                json.dump(rep, f, indent=2, ensure_ascii=False)
            changed.append(rep["tag"])

    def _valid(ms):
        return sum(1 for m in ms if m.get("first_second_jank_pct") is not None)
    old_valid = _valid(list(originals.values()))
    new_valid = _valid(list(news.values()))
    burst = [d for d in diffs if d["scene"] == "burst"]
    summary = {
        "description": "C3v3 Phase 5.2 首交互窗离线重算审计",
        "stamp": args.stamp, "n_rounds": len(paths), "dry_run": args.dry_run,
        "first_interaction_valid_before": old_valid,
        "first_interaction_valid_after": new_valid,
        "n_burst_rounds": len(burst),
        "unexpected_field_changes": [d["tag"] for d in diffs if d["unexpected_changes"]],
        "per_round": diffs,
        "note": "原始 sampler/fg/actions CSV 与 phases 未修改; 仅派生 metrics 重算。",
    }
    out = os.path.join(RESULTS, f"c3v3_{args.stamp}_metrics_recompute.json")
    if not args.dry_run:
        with open(os.path.join(RESULTS, f"c3v3_{args.stamp}_metrics_original.json"), "w") as f:
            json.dump(originals, f, indent=2, ensure_ascii=False)
        with open(out, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[recompute] {len(paths)} 轮; 首交互有效 {old_valid} → {new_valid}; "
          f"非预期字段变化 {len(summary['unexpected_field_changes'])}")
    print(f"[recompute] burst {len(burst)} 轮; 写回 {len(changed)} 轮"
          + (" (dry-run)" if args.dry_run else f" → {out}"))


if __name__ == "__main__":
    main()