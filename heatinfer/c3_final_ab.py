#!/usr/bin/env python3
"""C3 final 候选 A/B 离线比较 (最终收尾计划 §3 / D2)。

在旧 339 拍 (v3pilot headroom) 上统计:
  - 候选 A (decide_a, 优先恢复 10ms 直接转移) 相对 v3 记录动作的可行变化与差异原因。
  - 候选 B 触发条件: A 无合格运行挡 (no_feasible_gear) 且设备**尚未触线**
    (非 quiet_redline 守卫暂停), 此时评估 10/20ms 运行 8s 暂停 4s 的短动作。
  - 旧 tick 仅含部分 M3 特征, 由 per_gear 反推 per_candidate 的模拟**均列近似**
    (approximate=True), **不给未执行动作计真实收益** (no real benefit counted)。

B 启用须时序可证明 (§3B): 设备端按 uptime 强制到期暂停 + 核验过期日志 +
旧挡执行延迟有界 + 附加模型不超计算预算。任一不满足 → 禁用 B 回退 A。
本脚本只做离线触发刻画; 时序证明由 c3_final_b_timing.py 真机验证后给出。
筛选前据此固定唯一候选 A 或 A+B, 不在同一批试验里挑成绩最高版本。

纯离线, 不触设备。用法: python3 -B heatinfer/c3_final_ab.py
输出: results/c3_final/ab_offline_comparison.json
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import c3_profile as pf  # noqa: E402
import c3_final_policy as fp  # noqa: E402
import c3_final_replay as rp  # noqa: E402

QUIET_PAUSE_C = 41.5
SHORT_RUN_S = 8.0
SHORT_PAUSE_S = 4.0
B_GEARS = (10, 20)


def reconstruct_preds_final(tick):
    """为**新候选 A** 反推 per_candidate (近似, 不计真实收益)。

    关键区别于 rp.reconstruct_preds: cap_path 用存储的**真实 min_cap 锚点**
    (落在 51.74/58.72 档上) 平铺, 而非 F±1.0。后者是为归档 v3 回放调 H 符号
    设计的, 会使新 resolve 的路径 cap 证据把 52.74/50.74 判为 unknown 档而
    误拒全部挡 (path_unknown_cap_tier 伪影)。真实路径形状未知, 用 min_cap
    平铺仍属近似 (§3 旧 tick 仅含部分 M3 特征)。
    """
    per = {}
    pg = tick.get("per_gear", {})
    for g in fp.ONLINE_GEARS:
        s = pg.get(str(g), pg.get(g, {}))
        reason = s.get("reason", "ok")
        reasons = set(reason.split(",")) if reason != "ok" else set()
        min_cap = s.get("min_cap")
        min_cap = float(min_cap) if min_cap is not None else pf.HIGH_CAP_TIER
        uncertain = "uncertain" in reasons
        ood = "ood" in reasons
        touch = "predicted_touch_redline" in reasons
        incomplete = "path_incomplete" in reasons
        n = rp.HORIZON + 1 if not incomplete else max(2, rp.HORIZON)
        tmax = QUIET_PAUSE_C + 0.1 if touch else 40.0
        per[g] = {"cap_path": [min_cap] * n,
                  "temperature_path": [tmax] * n,
                  "min_cap": min_cap,
                  "uncertain": uncertain, "ood": ood,
                  "hard_throttle": False}
    per[-1] = {"cap_path": [pf.HIGH_CAP_TIER] * (rp.HORIZON + 1),
               "temperature_path": [40.0] * (rp.HORIZON + 1),
               "min_cap": pf.HIGH_CAP_TIER, "uncertain": False, "ood": False,
               "hard_throttle": False}
    return {"per_candidate": per, "action": None}


def analyze_b_trigger(tick, preds_a, decision_a, profile):
    """B 触发刻画 (近似, 不计真实收益)。

    触发条件: A 判 no_feasible_gear 且守卫暂停原因非 quiet_redline (未触线)
    且前台守卫通过。返回 dict (triggered, candidate_gears, reason, approximate)。
    """
    guards = tick.get("guards", {})
    quiet = float(guards.get("quiet", 0.0))
    cap = tick.get("cap")
    pause_reason = decision_a.get("pause_reason")
    # 守卫暂停 (未知前台/切换/帧/质量) 或已触线 → B 不触发。
    if pause_reason is not None and pause_reason != "no_feasible_gear":
        return {"triggered": False, "reason": f"guard_pause:{pause_reason}",
                "approximate": True}
    if quiet >= QUIET_PAUSE_C:
        return {"triggered": False, "reason": "quiet_redline_touched",
                "approximate": True}
    if decision_a["action"] != -1 or pause_reason != "no_feasible_gear":
        return {"triggered": False, "reason": "A_has_feasible_gear",
                "approximate": True}
    # A 无可行挡且未触线: 刻画 B 候选挡授权 (短动作可行性须真机时序证明, 此处仅授权层)。
    cand = []
    for g in B_GEARS:
        F, ok, reason = pf.resolve(profile, g, cap)
        cand.append({"gear": g, "authorized": ok, "auth_reason": reason})
    authorized = [c["gear"] for c in cand if c["authorized"]]
    return {"triggered": True, "reason": "A_no_feasible_not_touched",
            "candidate_gears": cand, "authorized_short_gears": authorized,
            "short_run_s": SHORT_RUN_S, "short_pause_s": SHORT_PAUSE_S,
            "approximate": True, "real_benefit_counted": False,
            "note": "短动作可行性与峰温须真机时序证明; 旧 tick 缺完整温度路径, 仅授权层近似"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="c3run_v3pilot_*_headroom_ticks.json")
    ap.add_argument("--demand", default=os.path.join(RESULTS, "c3_demand_table_v2.json"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_final",
                                                  "ab_offline_comparison.json"))
    ap.add_argument("--b-timing", default=os.path.join(RESULTS, "c3_final",
                                                       "b_timing_verification.json"))
    ap.add_argument("--p1-cal", default=os.path.join(RESULTS, "c3_final",
                                                     "c3_p1_calibration_p1a.json"))
    args = ap.parse_args()
    profile = pf.load_profile(args.demand)
    # B 真机时序证明 (§3B): 全部门槛满足才启用 B, 否则回退 A。
    b_timing = None
    if os.path.exists(args.b_timing):
        b_timing = json.load(open(args.b_timing))
    b_enabled = bool(b_timing and b_timing.get("decision", {}).get("b_enabled"))
    # 实际支持范围: 授权矩阵 (逐 cap 档允许挡) + P1 锁定的分场景绝对流畅度目标。
    support_range = {
        "migration_matrix": pf.MIGRATION,
        "authorized_gears_by_cap_tier": {
            tier: [g for g in pf.ONLINE_GEARS
                   if pf.MIGRATION[tier].get(g) in ("allowed", "path_conditional")]
            for tier in ("high", "low")},
        "low_cap_20ms_status": "新标定合格前禁用 (§2.1.3); P1 probe20 质量配对通过可作"
                               "开放依据, 开放须更新需求表 B_low/low_verified (P2 前)",
    }
    if os.path.exists(args.p1_cal):
        cal = json.load(open(args.p1_cal))
        support_range["p1_absolute_fluency_target_pp"] = {
            s: v.get("locked_value_pp")
            for s, v in cal["summary"]["absolute_fluency_target"]["per_scene"].items()}
        support_range["p1_valid_pairs"] = {
            s: p["n_valid_pairs"] for s, p in cal["summary"]["pairs"].items()}
    rounds = rp.load_ticks(args.pattern)
    n_ticks = 0
    a_changes = []
    a_reasons = Counter()
    v3_reasons = Counter()
    b_triggers = []
    b_trigger_reasons = Counter()
    gear_shift = Counter()
    for fname, ticks in rounds:
        current_gear = 80
        for t in ticks:
            if "state" not in t:
                continue
            n_ticks += 1
            cap = t.get("cap")
            guards = t.get("guards", {})
            preds = reconstruct_preds_final(t)
            da = fp.decide_a("headroom_final", preds, current_gear, cap,
                             profile, guards, horizon=rp.HORIZON)
            act_a = da["action"]
            req_v3 = t.get("request_ms")
            a_reasons[da["reason"]] += 1
            if act_a != req_v3:
                a_changes.append({"file": fname, "t": t.get("t"),
                                  "v3": req_v3, "A": act_a,
                                  "A_reason": da["reason"],
                                  "cap": cap, "approximate": True})
                gear_shift[f"{req_v3}->{act_a}"] += 1
            bt = analyze_b_trigger(t, preds, da, profile)
            b_trigger_reasons[bt["reason"]] += 1
            if bt["triggered"]:
                b_triggers.append({"file": fname, "t": t.get("t"),
                                   "cap": cap, "quiet": guards.get("quiet"),
                                   **bt})
            current_gear = act_a
    result = {
        "pattern": args.pattern, "n_ticks": n_ticks,
        "approximate": True,
        "approximate_note": "旧 tick 仅含部分 M3 特征, per_gear 反推 per_candidate 为近似; "
                            "不给未执行动作计真实收益 (§3)。",
        "candidate_A": {
            "n_changes_vs_v3": len(a_changes),
            "change_rate": round(len(a_changes) / n_ticks, 4) if n_ticks else None,
            "A_reasons": dict(a_reasons),
            "gear_shifts": dict(gear_shift),
            "changes_detail": a_changes[:40]},
        "candidate_B": {
            "n_triggers": len(b_triggers),
            "trigger_rate": round(len(b_triggers) / n_ticks, 4) if n_ticks else None,
            "trigger_reasons": dict(b_trigger_reasons),
            "short_run_s": SHORT_RUN_S, "short_pause_s": SHORT_PAUSE_S,
            "real_benefit_counted": False,
            "triggers_detail": b_triggers[:40],
            "enabled": b_enabled,
            "timing_verification": (b_timing.get("gates") if b_timing else None),
            "conservative_prefix_overshoot_s": (
                b_timing.get("decision", {}).get("conservative_prefix_overshoot_s")
                if b_timing else None),
            "enable_condition": "须 c3_final_b_timing 真机时序证明 (按 uptime 强制到期+过期日志+"
                                "旧挡延迟有界+不超计算预算); 未证明前禁用 B 回退 A (§3B)。"},
        "support_range": support_range,
        "decision": {
            "selected_candidate": "A+B" if b_enabled else "A",
            "rationale": (
                "B 真机时序证明全部门槛满足 (强制到期 rc=75+过期日志可核验+停载过冲有界"
                "+旧挡延迟有界+附加模型不超预算), 按 §3B 升级为 A+B; 短动作 8s 运行/4s 暂停, "
                "保守前缀过冲取实测上界。离线 B 触发刻画仅近似, 不计未执行动作真实收益。"
                if b_enabled else
                "B 时序证明未完成或任一门槛不满足, 按 §3B 禁用 B 回退 A。")
                + " 唯一候选在筛选 (P2) 前固定, 不在同批挑最高分版本。",
            "b_timing_source": args.b_timing if b_timing else None},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"[ab] 旧 {n_ticks} 拍 (近似): A 相对 v3 变化 {len(a_changes)} "
          f"({result['candidate_A']['change_rate']}); A 原因 {dict(a_reasons)}")
    print(f"[ab] 挡位迁移 {dict(gear_shift)}")
    print(f"[ab] B 触发 {len(b_triggers)}/{n_ticks} "
          f"({result['candidate_B']['trigger_rate']}); 原因 {dict(b_trigger_reasons)}")
    print(f"[ab] 当前选定候选: {result['decision']['selected_candidate']} "
          f"(B enabled={b_enabled}); → {args.out}")


if __name__ == "__main__":
    main()