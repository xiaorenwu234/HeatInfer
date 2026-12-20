#!/usr/bin/env python3
"""C3v3 Phase 2: 慢挡转场验证 (gears 20/40/80)。

目标: 补齐 demand table 中 gears 20/40/80 的 B (转场预留),
使 headroom 恢复多挡调度能力 (当前仅 gear 10 可用)。

迟滞约束: quiet_therm 51.74% exit=41.0°C, 实验窗口 40.0-40.6°C 低于 exit,
无法在该窗口维持 cap=51.74%。按计划 §2.3 接受 cap=58.72% 态验证。
验证结果填入 B (高 cap 转场预留), B_low 仍为 None (低 cap 未验证)。

实验设计:
  - 场景: trans (静读 settling 后首滑)
  - 初态: quiet 40.0-40.6°C, cap=58.72% (标准调理)
  - 每挡 3 次独立转场, swipe_t=2s (选挡后立即交互)
  - 判据: extra_jank <= 1pp, completion >= 99%

用法:
  python3 -B heatinfer/c3_transition_v3.py [--gears 20 40 80] [--repeats 3] [--stamp v3trans]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import c3_calibrate_fg as cal  # noqa: E402
from c3_calibrate_fg import device, RESULTS  # noqa: E402

GEAR_ARMS = {20: "fixed20", 40: "fixed40", 80: "fixed80"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gears", nargs="*", type=int, default=[20, 40, 80])
    ap.add_argument("--temps", nargs="*", type=float, default=[40.0, 40.6])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--recovery", type=int, default=15)
    ap.add_argument("--swipe-t", type=float, default=2.0)
    ap.add_argument("--stamp", default="v3trans")
    args = ap.parse_args()

    arms = [GEAR_ARMS[g] for g in args.gears if g in GEAR_ARMS]
    print(f"[trans_v3] gears={args.gears} arms={arms} temps={args.temps} "
          f"repeats={args.repeats} swipe_t={args.swipe_t}")
    print(f"[trans_v3] 预计 {len(arms)*len(args.temps)*args.repeats} 轮, "
          f"每轮约 3-5 min (含调理)")

    reports = []
    total = len(arms) * len(args.temps) * args.repeats
    idx = 0
    for temp in args.temps:
        for rep in range(args.repeats):
            for arm in arms:
                tag = f"c3trans_{args.stamp}_{idx:02d}_{arm}_t{temp:g}_r{rep}"
                idx += 1
                print(f"\n[trans_v3] === {idx}/{total} {tag} ===", flush=True)
                try:
                    r = cal.run_round(arm, temp, "trans", args.duration, 0,
                                      tag, args.recovery, swipe_t=args.swipe_t)
                    reports.append(r)
                    m = r.get("metrics", {})
                    print(f"  jank={m.get('jank_pct')}% "
                          f"first_s={m.get('first_second_jank_pct')}% "
                          f"quiet_max={m.get('quiet_max_C')}°C "
                          f"cap_mean={m.get('cap_pct_mean')}%", flush=True)
                except RuntimeError as e:
                    print(f"  FAILED: {e}", flush=True)
                    reports.append({"tag": tag, "arm": arm, "temp": temp,
                                    "error": str(e)})
                    device.stop_load()

    # 汇总
    out = os.path.join(RESULTS, f"c3trans_{args.stamp}_summary.json")
    summary = {
        "description": "C3v3 Phase 2 慢挡转场验证 (cap=58.72% 态)",
        "gears": args.gears, "arms": arms, "temps": args.temps,
        "repeats": args.repeats, "swipe_t": args.swipe_t,
        "duration_s": args.duration,
        "n_rounds": len(reports),
        "n_failed": sum(1 for r in reports if "error" in r),
        "rounds": reports,
        "note": "B_low 仍为 None (低 cap 态未验证, exit=41.0 > 窗口 40.6); "
                "B 为高 cap 转场预留, 用于 cap=58.72% 时的 headroom 调度",
    }
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[trans_v3] 汇总 → {out} ({len(reports)} 轮, "
          f"{summary['n_failed']} 失败)")


if __name__ == "__main__":
    main()