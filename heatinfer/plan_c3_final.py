#!/usr/bin/env python3
"""C3 最终收尾排程提案生成器 (最终收尾计划 §6, 方案稿, 尚未上机)。

以 75bca7b 的 v3pilot 为开发依据, 生成 experiments/c3_final_proposal.json:
收益预算 + 96 个独立标签 + 场景/重复/初温/顺序/种子/相位。确定性, 不触设备。

三段 (计划 §4):
  P1 低档授权与测量标定  12 轮 = 2 场景 x 3 独立重复 x 2 臂 (fg_only/probe20),
     初温 40.6°C, 90 s/轮。每配对组比较 fg_only 与 probe20, 只取证据不直接
     加入调度白名单。
  P2 一次性开发筛选      20 轮 = 2 场景 x 2 初温 x 1 组 x 5 臂
     (fg_only/m3_ref/fixed10/strict_twin/headroom_final), 180 s/轮。顺序固定,
     每层 1 组不能证明显著性, 只提供继续投入与否的工程判断。
  P3 独立正式确认        64 轮 = 2 场景 x 2 初温 x 4 独立重复 x 4 臂
     (fg_only/m3_ref/headroom_final/fixed10), 16 区组, 180 s/轮。每层 4 组用
     四臂 Williams 平衡: 四个位置每臂各一次, 12 个有向相邻对各一次,
     相位 0/1/2/3 s 各一次。新种子, 完整独立复位, 禁止并入 v3pilot/标定/筛选。

重要: 本文件**不是**现有 run_c3.py 的执行协议。它只产出排程提案与内置校验
(顺序平衡/总时间/标签唯一性)。实现时须另加显式版本适配器, 拒绝未知臂、
未冻结或越阶段运行 (见计划 §6 "已交付排程")。未修改 v3 冻结代码。

用法:
  python3 -B heatinfer/plan_c3_final.py            # 写 json 并将同一提案输出到 stdout
  python3 -B heatinfer/plan_c3_final.py --no-write # 只输出到 stdout, 不写文件
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gen_c3_protocol as gp  # noqa: E402  (复用 Williams 构造与平衡校验)

SEED = 20261220                 # 新种子 (区别于 v3pilot 20261218; 亦为 §5.2 bootstrap 种子)
DATE = "2026-12-20"
PARENT_FREEZE = "c3_freeze_manifest_v3.json"
PARENT_COMMIT = "75bca7b"
SCENES = ["read", "burst"]      # cpu_ui 留作既有执行限制, 不并入主结果 (§4)
INIT_TEMPS = [40.0, 40.6]
CONTROL_PERIOD_S = 4.0
HORIZON_S = 12                  # 沿用 v3 (C3v3 Phase 4: 30→12)
RECOVERY_OBSERVE_S = 30
INIT_CAP_PCT = 58.72
QUIET_PAUSE_C = 41.5
CAP_ENTRY_C = 41.11
TPS_PRIOR = {5: 35.85, 10: 31.87, 20: 23.90, 40: 15.93, 80: 7.97}

# 各段臂集合 (计划 §4 表)。probe20 仅 P1 取证据; strict_twin 仅 P2 筛选消融。
P1_ARMS = ["fg_only", "probe20"]
P2_ARMS = ["fg_only", "m3_ref", "fixed10", "strict_twin", "headroom_final"]
P3_ARMS = ["fg_only", "m3_ref", "headroom_final", "fixed10"]
P1_TEMPS = [40.6]
P1_REPEATS = 3
P1_DURATION_S = 90
P2_REPEATS = 1
P2_DURATION_S = 180
P3_REPEATS = 4
P3_DURATION_S = 180
# P2 顺序在排程中固定 (每层 1 组, 不做平衡推断)。
P2_FIXED_ORDER = ["fg_only", "m3_ref", "fixed10", "strict_twin", "headroom_final"]

# 收益预算 (§1.1, 仅按 v3pilot 40.0°C 数据预算, 单位 tok/s; 实际判定用新配对基线)。
BENEFIT_BUDGET = {
    "unit": "tok/s",
    "source": "v3pilot 40.0°C (仅作量级预算, 非收益承诺)",
    "target_gain": 0.20,
    "rows": [
        {"scope": "read", "m3": 15.036, "headroom_current": 15.658,
         "m3_x1.20": 18.044, "still_needed": 2.386,
         "static_slow_to_10ms": 0.886},
        {"scope": "burst", "m3": 7.013, "headroom_current": 7.968,
         "m3_x1.20": 8.415, "still_needed": 0.447,
         "static_slow_to_10ms": 0.664},
        {"scope": "total", "m3": 11.024, "headroom_current": 11.813,
         "m3_x1.20": 13.229, "still_needed": 1.416,
         "static_slow_to_10ms": 0.775},
    ],
    "fixed10_reference": {"m3_or_fixed10_mean": 14.824, "x1.20": 17.789,
                          "dev_target_range": [13.5, 14.0]},
    "per_tick_evidence": {
        "n_requests": 339, "gear10_feasible_ticks": 125,
        "gear10_used_ticks": 98,
        "remaining_27_breakdown": {"step_up_40ms": 8, "step_up_20ms": 8,
                                   "pause_recovery_20ms": 11},
        "unique_feasible_20ms_ticks": 20,
        "static_gain_tok_s": 0.775,
        "residual_gap_10ms_run_ticks_per_180s": 0.91,
        "note": "静态估算忽略升温/实际执行时长/后续暂停, 仅估收益量级, 不预测闭环",
    },
}


def _rounds(order, scene, temp, repeat, phase, duration, block_id, kind,
            enters_main):
    """把一个区组展开为逐轮记录 (含独立标签)。"""
    rounds = []
    for arm in order:
        label = f"c3final_{kind}_{scene}_{temp:.1f}C_r{repeat:02d}_{arm}"
        rounds.append({
            "label": label, "attempt_id": label, "arm": arm,
            "scene": scene, "init_temp_C": temp, "repeat": repeat,
            "phase_offset_s": phase, "duration_s": duration,
            "block_id": block_id, "kind": kind,
            "enters_main_result": enters_main,
        })
    return rounds


def build_p1():
    """P1 标定 12 轮: 2 场景 x 3 重复 x 2 臂, 40.6°C, 90 s。"""
    blocks, rounds = [], []
    for scene in SCENES:
        for r in range(P1_REPEATS):
            bid = f"p1_{scene}_{r:02d}"
            order = list(P1_ARMS)
            phase = r % 4
            blocks.append({
                "block_id": bid, "kind": "p1", "scene": scene,
                "init_temp_C": P1_TEMPS[0], "repeat": r,
                "phase_offset_s": phase, "duration_s": P1_DURATION_S,
                "order": order, "paired_arms": ["fg_only", "probe20"],
                "enters_main_result": False,
                "note": "probe20 只取低档证据, 不直接加入调度白名单"})
            rounds += _rounds(order, scene, P1_TEMPS[0], r, phase,
                              P1_DURATION_S, bid, "p1", False)
    return blocks, rounds


def build_p2():
    """P2 筛选 20 轮: 2 场景 x 2 初温 x 1 组 x 5 臂, 180 s, 顺序固定。"""
    blocks, rounds = [], []
    bid_n = 0
    for scene in SCENES:
        for ti, temp in enumerate(INIT_TEMPS):
            bid = f"p2_{scene}_{ti}"
            order = list(P2_FIXED_ORDER)
            phase = bid_n % 4
            blocks.append({
                "block_id": bid, "kind": "p2", "scene": scene,
                "init_temp_C": temp, "repeat": 0,
                "phase_offset_s": phase, "duration_s": P2_DURATION_S,
                "order": order, "enters_main_result": False,
                "note": "每层 1 组, 只提供工程判断, 不能证明显著性"})
            rounds += _rounds(order, scene, temp, 0, phase,
                              P2_DURATION_S, bid, "p2", False)
            bid_n += 1
    return blocks, rounds


def build_p3():
    """P3 确认 64 轮: 2 场景 x 2 初温 x 4 重复 x 4 臂, 16 区组 Williams。"""
    n = len(P3_ARMS)
    design = gp.williams_design(n)
    checks = gp.balance_checks(design, n)
    if not checks["all_pass"]:
        raise RuntimeError(f"P3 Williams 平衡校验失败: {checks}")
    blocks, rounds = [], []
    for scene in SCENES:
        for ti, temp in enumerate(INIT_TEMPS):
            for r in range(P3_REPEATS):
                bid = f"p3_{scene}_{ti}_{r:02d}"
                order = [P3_ARMS[i] for i in design[r]]
                phase = r % 4          # 每层相位 0/1/2/3 各一次
                blocks.append({
                    "block_id": bid, "kind": "p3", "scene": scene,
                    "init_temp_C": temp, "repeat": r,
                    "phase_offset_s": phase, "duration_s": P3_DURATION_S,
                    "order": order, "enters_main_result": True,
                    "note": "新种子完整独立复位, 禁止并入 v3pilot/标定/筛选"})
                rounds += _rounds(order, scene, temp, r, phase,
                                  P3_DURATION_S, bid, "p3", True)
    return blocks, rounds, design, checks


def time_budget(rounds):
    """控制时间 / 恢复观察 / 准备调理估算 (§6)。"""
    by_kind = {}
    for rd in rounds:
        k = rd["kind"]
        by_kind.setdefault(k, {"rounds": 0, "control_s": 0})
        by_kind[k]["rounds"] += 1
        by_kind[k]["control_s"] += rd["duration_s"]
    control_s = sum(rd["duration_s"] for rd in rounds)
    recovery_s = len(rounds) * RECOVERY_OBSERVE_S
    prep_lo_min = len(rounds) * 2
    prep_hi_min = len(rounds) * 5
    total_lo_min = control_s / 60 + recovery_s / 60 + prep_lo_min
    total_hi_min = control_s / 60 + recovery_s / 60 + prep_hi_min
    screen_rounds = sum(1 for rd in rounds if rd["kind"] in ("p1", "p2"))
    screen_control_s = sum(rd["duration_s"] for rd in rounds
                           if rd["kind"] in ("p1", "p2"))
    return {
        "by_phase": {k: {"rounds": v["rounds"],
                         "control_min": round(v["control_s"] / 60, 1)}
                     for k, v in sorted(by_kind.items())},
        "total_rounds": len(rounds),
        "control_min": round(control_s / 60, 1),
        "recovery_observe_min": round(recovery_s / 60, 1),
        "prep_condition_min_range": [prep_lo_min, prep_hi_min],
        "total_estimated_h_range": [round(total_lo_min / 60, 2),
                                    round(total_hi_min / 60, 2)],
        "to_screening_end": {"rounds": screen_rounds,
                             "control_min": round(screen_control_s / 60, 1)},
    }


def proposal_checks(rounds, p3_checks):
    """内置校验: 标签唯一性 / 总数 / 各段轮数 / P3 平衡 / 时间。"""
    labels = [rd["label"] for rd in rounds]
    uniq = len(labels) == len(set(labels))
    counts = {k: sum(1 for rd in rounds if rd["kind"] == k)
              for k in ("p1", "p2", "p3")}
    tb = time_budget(rounds)
    # P3 每层 (scene x temp) 4 组构成 Williams: 每位置每臂各一次 + 12 有向对。
    layer_ok = True
    for scene in SCENES:
        for temp in INIT_TEMPS:
            bs = [b for b in P3_BLOCKS
                  if b["scene"] == scene and b["init_temp_C"] == temp]
            orders = [b["order"] for b in bs]
            cols = all(sorted(o[c] for o in orders) == sorted(P3_ARMS)
                       for c in range(len(P3_ARMS)))
            pairs = {}
            for o in orders:
                for a, b in zip(o, o[1:]):
                    pairs[(a, b)] = pairs.get((a, b), 0) + 1
            phases = sorted(b["phase_offset_s"] for b in bs)
            layer_ok &= (len(bs) == 4 and cols
                         and len(pairs) == 12
                         and all(v == 1 for v in pairs.values())
                         and phases == [0, 1, 2, 3])
    checks = {
        "labels_unique": bool(uniq),
        "n_labels": len(labels),
        "total_rounds_96": len(rounds) == 96,
        "phase_round_counts": counts,
        "counts_expected": counts == {"p1": 12, "p2": 20, "p3": 64},
        "p3_williams_all_pass": bool(p3_checks["all_pass"]),
        "p3_directed_pairs_12": p3_checks["n_directed_pairs"] == 12,
        "p3_per_layer_balanced": bool(layer_ok),
        "control_min_270": tb["control_min"] == 270.0,
        "recovery_min_48": tb["recovery_observe_min"] == 48.0,
        "screen_control_min_78": tb["to_screening_end"]["control_min"] == 78.0,
    }
    checks["all_pass"] = all(v for k, v in checks.items()
                             if isinstance(v, bool))
    return checks, tb


# build_p3 在 proposal_checks 中引用 P3_BLOCKS, 先占位再于 build_proposal 填充。
P3_BLOCKS = []


def build_proposal():
    global P3_BLOCKS
    p1_blocks, p1_rounds = build_p1()
    p2_blocks, p2_rounds = build_p2()
    p3_blocks, p3_rounds, design, p3_checks = build_p3()
    P3_BLOCKS = p3_blocks
    rounds = p1_rounds + p2_rounds + p3_rounds
    checks, tb = proposal_checks(rounds, p3_checks)
    if not checks["all_pass"]:
        raise RuntimeError(f"排程提案内置校验失败: {checks}")
    return {
        "version": "c3_final_proposal_v1",
        "date": DATE,
        "status": "方案稿, 尚未上机; 非 run_c3 执行协议",
        "parent_freeze": PARENT_FREEZE,
        "parent_commit": PARENT_COMMIT,
        "seed": SEED,
        "scenes": SCENES,
        "init_temps_C": INIT_TEMPS,
        "control_period_s": CONTROL_PERIOD_S,
        "horizon_s": HORIZON_S,
        "recovery_observe_s": RECOVERY_OBSERVE_S,
        "init_cap_pct": INIT_CAP_PCT,
        "guards": {"quiet_pause_C": QUIET_PAUSE_C,
                   "cap_entry_C": CAP_ENTRY_C},
        "tps_prior": TPS_PRIOR,
        "arms_by_phase": {"p1": P1_ARMS, "p2": P2_ARMS, "p3": P3_ARMS},
        "benefit_budget": BENEFIT_BUDGET,
        "design": {
            "p1": {"scenes": len(SCENES), "repeats": P1_REPEATS,
                   "arms": len(P1_ARMS), "rounds": len(p1_rounds),
                   "duration_s": P1_DURATION_S, "init_temps_C": P1_TEMPS},
            "p2": {"scenes": len(SCENES), "temps": len(INIT_TEMPS),
                   "repeats": P2_REPEATS, "arms": len(P2_ARMS),
                   "blocks": len(p2_blocks), "rounds": len(p2_rounds),
                   "duration_s": P2_DURATION_S, "order": "fixed"},
            "p3": {"scenes": len(SCENES), "temps": len(INIT_TEMPS),
                   "repeats": P3_REPEATS, "arms": len(P3_ARMS),
                   "blocks": len(p3_blocks), "rounds": len(p3_rounds),
                   "duration_s": P3_DURATION_S, "order": "williams",
                   "design_indices": design, "balance_checks": p3_checks},
        },
        "time_budget": tb,
        "proposal_checks": checks,
        "blocks": p1_blocks + p2_blocks + p3_blocks,
        "rounds": rounds,
        "notes": [
            "每轮按同一程序恢复, 计时前核对实际起始 quiet 在目标 ±0.10°C、cap=58.72%。",
            "组内极差 >0.15°C 仅做敏感性标记, 不剔除主结果。",
            "P3 新种子完整独立复位, 禁止并入 v3pilot/标定/筛选数据。",
            "正式轮缺测不插补; 策略导致的停载/超时/零产出计失败。",
            "主指标 Y=设备时钟内完成 decode token 数 / 计划 180s; 四层等权。",
            "本提案不是执行协议; 实现须加版本适配器拒绝未知臂/未冻结/越阶段运行。",
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(
        ROOT, "experiments", "c3_final_proposal.json"))
    ap.add_argument("--no-write", action="store_true",
                    help="只输出到 stdout, 不写文件")
    args = ap.parse_args()
    proposal = build_proposal()
    if not args.no_write:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(proposal, f, indent=2, ensure_ascii=False)
            f.write("\n")   # 与 stdout 的 print 尾随换行一致, 保证逐字节相同
    # 将同一提案输出到标准输出 (§6 "只将相同提案输出到标准输出")。
    print(json.dumps(proposal, indent=2, ensure_ascii=False))
    c = proposal["proposal_checks"]
    tb = proposal["time_budget"]
    print(f"\n[plan_c3_final] 校验 all_pass={c['all_pass']} "
          f"标签唯一={c['labels_unique']} 总轮={c['n_labels']} "
          f"P1/P2/P3={c['phase_round_counts']}", file=sys.stderr)
    print(f"[plan_c3_final] 控制 {tb['control_min']}min + 恢复 "
          f"{tb['recovery_observe_min']}min; 总估算 "
          f"{tb['total_estimated_h_range']}h; 到筛选末 "
          f"{tb['to_screening_end']['control_min']}min", file=sys.stderr)
    if not args.no_write:
        print(f"[plan_c3_final] 写入 {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()