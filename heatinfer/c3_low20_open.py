#!/usr/bin/env python3
"""C3 final 低 cap 20ms 开放决策 (最终收尾计划 §2.1.3, P2 前一次性)。

预注册规则 (D2 ab_offline_comparison.support_range.low_cap_20ms_status):
"P1 probe20 质量配对通过可作开放依据, 开放须更新需求表 B_low/low_verified (P2 前)"。
本脚本据已锁定的 P1 标定结果执行该规则, 不据候选结果调阈值:
  证据门槛: read/burst 各 >=3 质量配对 (增量<=1pp) 且 probe20 低档拍占比>=0.8。
  满足 → 生成 c3_demand_table_final.json (gear20 B_low=0.0/low_verified=true,
  零预留与 gear10 低档同口径), 写开放决策记录; 不满足 → 维持禁用并记录。
c3_profile.MIGRATION["low"][20] 已同步改 path_conditional (代码注释引本决策)。
v2 原表不动 (历史回放/归档可复现)。纯离线, 不触设备。
用法: python3 -B heatinfer/c3_low20_open.py [--stamp p1a]
"""
import argparse
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stamp", default="p1a")
    args = ap.parse_args()
    cal_path = os.path.join(FINAL_DIR, f"c3_p1_calibration_{args.stamp}.json")
    cal = json.load(open(cal_path))
    pairs = cal["summary"]["pairs"]
    ev = {}
    ok = True
    for scene in ("read", "burst"):
        p = pairs[scene]
        low_fracs = [x["probe20_low_frac"] for x in p["pairs"]]
        scene_ok = (p["n_valid_pairs"] >= 3 and p["meets_min"]
                    and p["increment_ub_le_max"]
                    and all(f is not None and f >= 0.8 for f in low_fracs))
        ok = ok and scene_ok
        ev[scene] = {"n_valid_pairs": p["n_valid_pairs"],
                     "increment_one_sided_95_ub_pp": p["increment_one_sided_95_ub_pp"],
                     "probe20_low_cap_tick_fractions": low_fracs,
                     "pass": scene_ok}
    v2_path = os.path.join(RESULTS, "c3_demand_table_v2.json")
    v2 = json.load(open(v2_path))
    decision = {
        "date": "2026-12-20", "phase_gate": "P2 前 (筛选开始前固定)",
        "rule_source": "最终收尾计划 §2.1.3 + D2 support_range.low_cap_20ms_status "
                       "(预注册: P1 probe20 质量配对通过可作开放依据)",
        "evidence_source": os.path.basename(cal_path),
        "evidence": ev,
        "opened": ok,
        "limitation": "P1 probe20 为低 cap 态持续 20ms 运行 (90s×6 轮, low_frac=1.0), "
                      "未含独立高→低转场轮; 开放依预注册规则, 路径 cap 证据 "
                      "(path_conditional) 与 H>=0 预测门槛仍在线把关。",
        "matrix_change": {"MIGRATION.low.20": "disabled -> path_conditional"},
        "threshold_unchanged": True,
    }
    out_table = os.path.join(FINAL_DIR, "c3_demand_table_final.json")
    if ok:
        t = json.loads(json.dumps(v2))
        t["version"] = "final-v1"
        t["parent"] = "c3_demand_table_v2.json"
        t["description"] = ("C3 final: 低 cap 20ms 按预注册规则开放 "
                            "(P1 probe20 质量配对 3/3×2 场景, low_frac=1.0); "
                            "B_low=0.0 零预留与 gear10 低档同口径")
        c20 = t["demand_per_gear"]["20"]
        c20["B_low"] = 0.0
        c20["F"] = c20["R"]
        c20["low_transition_verified"] = True
        c20["low_transition_data"] = {
            "source": os.path.basename(cal_path),
            "cap_state": 51.74,
            "n_rounds": sum(len(pairs[s]["pairs"]) for s in ("read", "burst")),
            "criterion": "P1 预注册: 增量卡顿<=1pp 质量配对>=3/场景 且 low_frac>=0.8",
            "pass": True,
            "limitation": decision["limitation"],
        }
        t["note"] = ("低 cap 20ms 已开放 (P2 起生效); 40/80 低档与 5ms 维持禁用; "
                     "v2 原表保留供历史回放")
        with open(out_table, "w") as f:
            json.dump(t, f, indent=2, ensure_ascii=False)
        decision["table"] = os.path.basename(out_table)
        decision["table_sha256"] = hashlib.sha256(
            open(out_table, "rb").read()).hexdigest()
    else:
        decision["table"] = "c3_demand_table_v2.json (维持禁用)"
    dec_path = os.path.join(FINAL_DIR, "low20_opening_decision.json")
    with open(dec_path, "w") as f:
        json.dump(decision, f, indent=2, ensure_ascii=False)
    print(f"[low20_open] opened={ok} evidence={ {s: e['pass'] for s, e in ev.items()} }")
    print(f"[low20_open] → {dec_path}" + (f" + {out_table}" if ok else ""))


if __name__ == "__main__":
    main()