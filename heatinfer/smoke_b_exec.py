#!/usr/bin/env python3
"""B 执行路径强制冒烟驱动 (机制验证, **非候选行为/非筛选数据**)。

自然触发带极窄 (A 12s 窗与 B 8.7s 窗预测近同时触线, bsmoke2/3 均 0 次),
为在 P2 筛选前真机验证 runner B 执行接线 (短租约锚定/心跳固定 deadline/
run-hold/强制到期 rc=75 核验/收割计数/重启热暂停/暂停>=4s/热机门控),
本驱动 monkeypatch fp.decide_a_b: A 判 no_feasible_gear (守卫通过) 时强制
(10, 8s) 短动作, 最多 3 次后恢复原决策。不改任何冻结文件; 守卫早停/红线
保护/设备强制到期全部原样生效。产物 stamp=bforce*, 不进 P2 聚合。
用法: python3 -B heatinfer/smoke_b_exec.py [--temp 40.0] [--duration 90]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import device  # noqa: E402
import c3_profile as pf  # noqa: E402
import c3_final_policy as fp  # noqa: E402
import run_c3_final as rf  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temp", type=float, default=40.0)
    ap.add_argument("--duration", type=int, default=90)
    ap.add_argument("--max-forced", type=int, default=3)
    ap.add_argument("--stamp", default="bforce1")
    args = ap.parse_args()
    orig = fp.decide_a_b
    state = {"n": 0}

    def forced(arm, preds, cg, cap, profile, guards, *,
               horizon=fp.HORIZON_S, preds_b=None):
        d = orig(arm, preds, cg, cap, profile, guards,
                 horizon=horizon, preds_b=preds_b)
        if (state["n"] < args.max_forced and d["action"] == -1
                and d.get("pause_reason") == "no_feasible_gear"):
            state["n"] += 1
            d["action"] = (10, fp.SHORT_RUN_S)
            d["reason"] = "b_short_run_FORCED_SMOKE"
            d["b_used"] = True
            print(f"[bforce] 强制 B #{state['n']} (机制验证, 非候选行为)",
                  flush=True)
        return d

    fp.decide_a_b = forced
    profile = pf.load_profile(os.path.join(FINAL_DIR,
                                           "c3_demand_table_final.json"))
    tag = f"c3final_P2_read_{args.temp:.1f}C_r01_headroom_final_{args.stamp}"
    device.keep_awake()
    try:
        rf.run_round_final("headroom_final", "P2", args.temp, "read",
                           args.duration, 0, tag, profile, frozen=True,
                           recovery_s=20, repeat=1,
                           demand_path=os.path.join(FINAL_DIR,
                                                    "c3_demand_table_final.json"))
    finally:
        fp.decide_a_b = orig
        device.stop_load()
    print(f"[bforce] 完成 forced={state['n']} stamp={args.stamp}", flush=True)


if __name__ == "__main__":
    main()