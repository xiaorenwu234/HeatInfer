#!/usr/bin/env python3
"""C3v3 Phase 4.1: formal1 逐拍暂停原因分布 + 触线验证 (离线)。

统计 formal1 headroom 臂**实际执行**的逐拍记录 (区别于 c3_horizon_study.py 的
反事实回放): 暂停原因分布、gear10 predicted_touch_redline 占比, 并对每次预测
触线暂停检查后续 ~8s (2 拍) 实际 quiet 是否真的触线, 量化"浪费的机会"。

纯离线: 只读 results/ 的 ticks json, 不触设备, 不改任何原始数据。

用法:
  python3 -B heatinfer/c3_pause_analysis.py [--pattern c3run_formal1*_headroom_ticks.json]
输出:
  results/c3_formal1_pause_analysis.json
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402

QUIET_PAUSE_C = cp.QUIET_PAUSE_C
FUTURE_TICKS = 2          # 后续 2 拍 ≈ 8s (控制周期 4s)


def load_ticks(pattern):
    """加载 ticks 文件, 返回 [(basename, ticks)]。ticks 顶层为 list。"""
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, pattern))):
        d = json.load(open(f))
        ts = d if isinstance(d, list) else d.get("ticks", [])
        if ts:
            out.append((os.path.basename(f), ts))
    return out


def analyze(rounds, strict=False):
    n_ticks = n_pause = n_run = 0
    reasons = defaultdict(int)
    gears = defaultdict(int)
    nfg = 0
    ptr = []                      # gear10 predicted_touch_redline 暂停拍
    quiet_redline = []

    for _, ticks in rounds:
        n = len(ticks)
        for i, t in enumerate(ticks):
            n_ticks += 1
            req = t.get("request_ms")
            if req is None:
                req = t.get("effective_ms")
            if req == -1:
                n_pause += 1
                r = t.get("reason") or "unknown"
                reasons[r] += 1
                if r == "quiet_redline":
                    quiet_redline.append(t.get("quiet"))
                if r == "no_feasible_gear":
                    nfg += 1
                    g10 = (t.get("per_gear") or {}).get("10", {})
                    if "predicted_touch_redline" in (g10.get("reason") or ""):
                        fut = [ticks[j].get("quiet")
                               for j in range(i + 1, min(i + FUTURE_TICKS + 1, n))]
                        fut = [q for q in fut if q is not None]
                        ptr.append(max(fut) if fut else None)
            else:
                n_run += 1
                gears[str(req)] += 1

    touched = sum(1 for q in ptr if q is not None and q >= QUIET_PAUSE_C)
    # 口径说明: 轮末拍无后续样本 (future=None) 无法验证是否触线, 按"未触线"计入
    # wasted, 即 wasted = len(ptr) - touched。这是乐观上界 (与 Phase 4.1 原分析一致);
    # 严格口径 (仅计可验证拍) 用 --strict。fq 统计量始终只用了可验证拍。
    fq = [q for q in ptr if q is not None]
    unverifiable = len(ptr) - len(fq)
    wasted = (sum(1 for q in fq if q < QUIET_PAUSE_C) if strict
              else len(ptr) - touched)
    qr = [q for q in quiet_redline if q is not None]

    return {
        "n_files": len(rounds),
        "n_ticks": n_ticks,
        "n_pauses": n_pause,
        "pause_rate": round(n_pause / n_ticks, 4) if n_ticks else None,
        "pause_reason_distribution": dict(sorted(reasons.items(), key=lambda x: -x[1])),
        "gear10_analysis": {
            "no_feasible_gear_count": nfg,
            "gear10_predicted_touch_redline_count": len(ptr),
            "pct_of_nfg": round(len(ptr) / nfg, 4) if nfg else None,
            "actually_touched_within_8s": touched,
            "wasted_opportunities": wasted,
            "waste_rate": round(wasted / len(ptr), 4) if ptr else None,
            "future_quiet_max_mean": round(float(np.mean(fq)), 3) if fq else None,
            "future_quiet_max_p95": round(float(np.percentile(fq, 95)), 3) if fq else None,
        },
        "quiet_redline_pauses": {
            "count": len(quiet_redline),
            "quiet_mean": round(float(np.mean(qr)), 3) if qr else None,
            "quiet_min": round(float(np.min(qr)), 3) if qr else None,
            "quiet_max": round(float(np.max(qr)), 3) if qr else None,
        },
        "run_gear_distribution": dict(sorted(gears.items(), key=lambda x: int(x[0]))),
        "n_runs": n_run,
    }, unverifiable


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="c3run_formal1*_headroom_ticks.json")
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_formal1_pause_analysis.json"))
    ap.add_argument("--strict", action="store_true",
                    help="wasted 仅计有后续样本的可验证拍 (默认为原口径: 无后续样本按未触线计)")
    args = ap.parse_args()

    rounds = load_ticks(args.pattern)
    if not rounds:
        print(f"[pause_analysis] 无匹配 ticks: {args.pattern}")
        return 1
    a, unverifiable = analyze(rounds, strict=args.strict)
    g = a["gear10_analysis"]
    wr = g["waste_rate"]
    a["conclusion"] = (
        f"30s horizon 极度保守: {g['no_feasible_gear_count']}次预测触线暂停中"
        f"{wr*100:.1f}%实际未触线, 短窗(8-12s)有望大幅减少无效暂停"
        if wr is not None else "样本不足, 无法判定预测窗保守性")

    with open(args.out, "w") as f:
        json.dump(a, f, ensure_ascii=False, indent=1)
    print(f"[pause_analysis] {a['n_files']} 文件 / {a['n_ticks']} 拍 / "
          f"{a['n_pauses']} 暂停 ({a['pause_rate']*100:.2f}%) / {a['n_runs']} 运行")
    print(f"  原因分布: {a['pause_reason_distribution']}")
    print(f"  gear10 预测触线 {g['gear10_predicted_touch_redline_count']}, "
          f"实际触线 {g['actually_touched_within_8s']}, 浪费 {g['wasted_opportunities']} "
          f"({wr*100:.1f}%)" if wr is not None else "  gear10 预测触线样本不足")
    if unverifiable:
        print(f"  注: {unverifiable} 拍位于轮末无后续样本, 不可验证"
              f"{'(严格口径已排除)' if args.strict else '(原口径按未触线计, 乐观上界)'}")
    print(f"  运行挡位: {a['run_gear_distribution']}")
    print(f"[pause_analysis] → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())