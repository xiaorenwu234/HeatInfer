"""C3 第二步独立转场验证 (计划 v2 §2.2.4)。

用独立转场重放, 在不同决策相位触发首次滑动, 特别覆盖 "刚选完挡就开始滑动"
(控制段起点即固定挡发布时刻, swipe_t=1/2s 即选挡后立即交互)。复用标定单轮引擎
run_round (scene=trans), 记录每次首滑后首秒卡顿、滑动时刻 cap 与 quiet。

与 steady-state 标定 (batch3/cand1, read_cpu_ui) 分开: 本脚本只产出转场样本,
供需求表 R/B 冻结时计算 "转场需要的额外档差" 与首版预留 B (§2.2.4)。

用法 (带 argparse, 安全):
  python3 -B heatinfer/c3_transition.py --arms fixed10 fixed20 fixed40 fixed80 \
      --temps 40.0 40.6 --phases 1 2 4 8 --repeats 3 --duration 30 --stamp trans1
"""
import argparse
import json
import os
import time

import c3_calibrate_fg as cal
from c3_calibrate_fg import run_round, device, RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=["fixed10", "fixed20"])
    ap.add_argument("--temps", nargs="*", type=float, default=[40.0, 40.6])
    ap.add_argument("--phases", nargs="*", type=float, default=[1, 2, 4, 8],
                    help="首次滑动相对控制起点秒数 (覆盖刚选完挡就滑动)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--recovery", type=int, default=15)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    args = ap.parse_args()

    rounds = []
    for temp in args.temps:
        for rep in range(args.repeats):
            for arm in args.arms:
                for ph in args.phases:
                    rounds.append((arm, temp, ph, rep))
    reports = []
    for i, (arm, temp, ph, rep) in enumerate(rounds):
        tag = f"c3trans_{args.stamp}_{i:02d}_{arm}_p{ph:g}_r{rep}"
        try:
            rep_json = run_round(arm, temp, "trans", args.duration, 0, tag,
                                 args.recovery, swipe_t=ph)
            reports.append(rep_json)
        except RuntimeError as e:
            print(f"[c3_trans] {tag} 失败: {e}", flush=True)
            reports.append({"tag": tag, "arm": arm, "swipe_t": ph,
                            "error": str(e)})
            device.stop_load()
    out = os.path.join(RESULTS, f"c3trans_{args.stamp}_summary.json")
    with open(out, "w") as f:
        json.dump({"rounds": reports, "n": len(reports),
                   "phases": args.phases, "arms": args.arms}, f,
                  indent=2, ensure_ascii=False)
    print(f"[c3_trans] 汇总 -> {out} ({len(reports)} 轮)")


if __name__ == "__main__":
    main()