#!/usr/bin/env python3
"""C3 统一解析器 + final 授权矩阵验收 (最终收尾计划 §2.1.4)。

从真实 JSON 到发布动作, 覆盖: null / 字段缺失 / B=0 / 51.744 / 58.721 /
初始挡 / 暂停恢复 / 红线等号 / 无可行挡。旧需求与新需求分开测试:
  - 旧行为复现由 c3_final_replay.py 用归档 v3 代码完成 (339/339)。
  - 本测试只验新解析器 c3_profile + final 策略 c3_final_policy 的授权正确性。

验证项:
  T1 cap 档归一化 (58.72/51.74/51.744/58.721/超容差/未知/null/非有限)。
  T2 真实 v2 需求表授权矩阵 (高/低/未知 cap × 5 挡, 含 40/80 高 cap 修复)。
  T3 单元格缺陷 (null/缺键/B=0/非有限/负 B/未验证) 分别记录原因且不放行。
  T4 路径 cap 证据 (未验证 20ms 低档即使当前高档也禁入; 未知档路径禁入)。
  T5 40/80 高 cap 低态误判修复回归 (旧 _demand_F vs 新 resolve)。
  T6 从 JSON 到发布动作 (初始挡/暂停恢复/无可行挡/红线等号/当前失效直接退)。
  T7 strict_twin 消融 (F=max(F_headroom,当前 cap) 禁止跌破当前档)。
  T8 load_profile/load_demand_dict (premise_met 守卫/usable/向后兼容)。
用法: python3 -B heatinfer/test_c3_profile.py   (退出码 0=全过)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402
import c3_profile as pf  # noqa: E402
import c3_final_policy as fp  # noqa: E402

DEMAND_V2 = os.path.join(RESULTS, "c3_demand_table_v2.json")
FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


def check_true(name, cond):
    check(name, bool(cond), True)


def make_pred(min_cap, start_cap=None, temp_max=40.0, uncertain=False,
              ood=False, horizon=12, n=None):
    if n is None:
        n = horizon + 1
    start = start_cap if start_cap is not None else min_cap
    cap_path = [float(start)] + [float(min_cap)] * (n - 1)
    return {"cap_path": cap_path, "temperature_path": [float(temp_max)] * n,
            "min_cap": float(min_cap), "uncertain": uncertain, "ood": ood,
            "hard_throttle": bool(min_cap < start - 1e-9)}


def make_preds(per_gear, horizon=12):
    per = {g: make_pred(horizon=horizon, **kw) for g, kw in per_gear.items()}
    per[-1] = make_pred(min_cap=58.72, horizon=horizon)
    return {"per_candidate": per, "action": None}


GUARDS_OK = {"quiet": 40.0, "foreground_known": True,
             "switch_confirmed": True, "frame_ok": True, "quality_ok": True}


def t1_cap_tier():
    print("[T1] cap 档归一化 (容差 0.01)")
    check("58.72→high", pf.cap_tier(58.72), "high")
    check("51.74→low", pf.cap_tier(51.74), "low")
    check("51.744→low (频率比容差)", pf.cap_tier(51.744), "low")
    check("58.721→high (频率比容差)", pf.cap_tier(58.721), "high")
    check("51.80→None (超容差)", pf.cap_tier(51.80), None)
    check("58.80→None (超容差)", pf.cap_tier(58.80), None)
    check("51.75→low (误差=0.01 含等号)", pf.cap_tier(51.75), "low")
    check("44.77→None (未知档)", pf.cap_tier(44.77), None)
    check("None→None", pf.cap_tier(None), None)
    check("nan→None", pf.cap_tier(float("nan")), None)
    check("inf→None", pf.cap_tier(float("inf")), None)
    check("字符串→None", pf.cap_tier("abc"), None)


def t2_authorization_matrix():
    print("[T2] 真实 v2 需求表授权矩阵")
    prof = pf.load_profile(DEMAND_V2)
    hi = [58.72] * 13
    lo = [51.74] * 13
    # 高 cap 58.72: 5 禁 / 10 允 / 20 路径条件 / 40,80 允 (需求线 58.72)。
    check("high g5 禁用", pf.resolve(prof, 5, 58.72, hi)[2], "migration_disabled")
    F, ok, r = pf.resolve(prof, 10, 58.72, hi)
    check("high g10 ok", (ok, r), (True, "ok"))
    check("high g10 F=51.74", round(F, 3), 51.74)
    check("high g20 全高路径 ok", pf.resolve(prof, 20, 58.72, hi)[1], True)
    check("high g40 F=58.72 (修复)", round(pf.resolve(prof, 40, 58.72, hi)[0], 2), 58.72)
    check("high g40 ok (修复)", pf.resolve(prof, 40, 58.72, hi)[1], True)
    check("high g80 F=58.72 (修复)", round(pf.resolve(prof, 80, 58.72, hi)[0], 2), 58.72)
    check("high g80 ok (修复)", pf.resolve(prof, 80, 58.72, hi)[1], True)
    # 低 cap 51.74: 5 禁 / 10 允 / 20 未验证拒入 (path_conditional, v2 表无
    # B_low; final 表开放后 ok 见 test_c3_final_b low20_opened) / 40,80 禁。
    check("low g5 禁用", pf.resolve(prof, 5, 51.74, lo)[2], "migration_disabled")
    F, ok, r = pf.resolve(prof, 10, 51.74, lo)
    check("low g10 ok (B_low=0)", (ok, r), (True, "ok"))
    check("low g10 F=51.74", round(F, 3), 51.74)
    check("low g20 未验证拒入", pf.resolve(prof, 20, 51.74, lo)[2], "low_unverified")
    check("low g40 禁用", pf.resolve(prof, 40, 51.74, lo)[2], "migration_disabled")
    check("low g80 禁用", pf.resolve(prof, 80, 51.74, lo)[2], "migration_disabled")
    # 未知 cap: 全暂停。
    for g in pf.ONLINE_GEARS:
        check(f"unknown44.77 g{g} 暂停", pf.resolve(prof, g, 44.77)[2],
              "unknown_cap_tier")


def t3_cell_defects():
    print("[T3] 单元格缺陷分别记录原因且不放行")
    base = {"R": 51.74, "B": 0.0, "B_low": 0.0, "verified": True}
    # null B → null_demand (B=None 不是 0)。
    d = {10: {**base, "B": None}}
    check("B=None→null_demand", pf.resolve(d, 10, 58.72)[2], "null_demand")
    # 缺键 → missing_key。
    check("缺键→missing_key", pf.resolve({}, 10, 58.72)[2], "missing_key")
    # B=0 合法 (明确数值 0 才等于零预留)。
    F, ok, r = pf.resolve({10: base}, 10, 58.72)
    check("B=0 合法 ok", (ok, r), (True, "ok"))
    check("B=0 F=R=51.74", round(F, 3), 51.74)
    # 非有限 B → non_finite_demand。
    check("B=nan→non_finite", pf.resolve({10: {**base, "B": float("nan")}},
                                         10, 58.72)[2], "non_finite_demand")
    check("B=inf→non_finite", pf.resolve({10: {**base, "B": float("inf")}},
                                         10, 58.72)[2], "non_finite_demand")
    # 负 B → negative_B。
    check("B=-1→negative_B", pf.resolve({10: {**base, "B": -1.0}},
                                        10, 58.72)[2], "negative_B")
    # 未验证 → unverified。
    check("verified=False→unverified",
          pf.resolve({10: {**base, "verified": False}}, 10, 58.72)[2], "unverified")
    # 低档 B_low=None → low_unverified (_tier_F 层; resolve 低档 g10 仍要求 B_low)。
    check("low B_low=None→low_unverified",
          pf.resolve({10: {**base, "B_low": None}}, 10, 51.74)[2], "low_unverified")
    # 低档 B_low=0 合法。
    check("low B_low=0 ok", pf.resolve({10: base}, 10, 51.74)[1], True)


def t4_path_evidence():
    print("[T4] 路径 cap 证据 (§2.1.2)")
    prof = pf.load_profile(DEMAND_V2)
    # g20 当前高 cap, 但预测路径进入低档 (B_low=None 未验证) → 禁入。
    path_drop = [58.72, 51.74, 51.74]
    check("g20 高态路径进低档→禁入",
          pf.resolve(prof, 20, 58.72, path_drop)[2], "path_enters_unverified_low")
    # g10 路径进低档 (B_low=0 已验证) → 放行。
    check("g10 路径进低档 (已验证) ok",
          pf.resolve(prof, 10, 58.72, path_drop)[1], True)
    # 路径含未知档 → 禁入。
    path_unknown = [58.72, 44.77, 44.77]
    check("g10 路径含未知档→禁入",
          pf.resolve(prof, 10, 58.72, path_unknown)[2], "path_unknown_cap_tier")
    # 无路径 (None) → 仅当前档授权, 不做路径检查 (向后兼容)。
    check("g20 无路径高态 ok", pf.resolve(prof, 20, 58.72)[1], True)


def t5_4080_fix_regression():
    print("[T5] 40/80 高 cap 低态误判修复回归")
    prof = pf.load_profile(DEMAND_V2)
    # 旧 _demand_F: cap<=R+容差 判低态。若 null 键透传 (B_low=None 显式保留),
    # R=58.72 的 40/80 在高 cap 58.72 误判低态 → B_low=None → 错误排除 (bug)。
    # 这正是计划 §2.1 "不要只将 null 键透传" 警告的情形。
    demand_null = {g: {"R": prof.cells[g]["R"], "B": prof.cells[g]["B"],
                       "B_low": None} for g in (40, 80)}
    for g in (40, 80):
        old_F, old_ok = cp._demand_F(demand_null, g, current_cap=58.72)
        check(f"旧 g{g} null透传高 cap 误排除 (bug)", old_ok, False)
        new_F, new_ok, r = pf.resolve(prof, g, 58.72)
        check(f"新 g{g} 高 cap 修复 ok", (new_ok, r), (True, "ok"))
        check(f"新 g{g} F=58.72", round(new_F, 2), 58.72)
    # 真实 loader 剥离 B_low=None 后旧版高 cap 不误排除, 但低 cap 仍用全 B
    # (F=58.72) 而非禁用; 新矩阵在低 cap 正确禁用 40/80。
    demand_strip = pf.load_demand_dict(DEMAND_V2)
    check("旧 g40 低 cap 用全 B (F=58.72)",
          round(cp._demand_F(demand_strip, 40, 51.74)[0], 2), 58.72)
    check("新 g40 低 cap 迁移禁用", pf.resolve(prof, 40, 51.74)[2],
          "migration_disabled")
    # gear10 高 cap 旧新都可行 (R=51.74 < cap, 旧版不触发低态)。
    check("旧 g10 高 cap 可行", cp._demand_F(demand_strip, 10, 58.72)[1], True)
    check("新 g10 高 cap 可行", pf.resolve(prof, 10, 58.72)[1], True)


def t6_json_to_action():
    print("[T6] 从真实 JSON 到发布动作 (final_gear_metrics + decide_a)")
    prof = pf.load_profile(DEMAND_V2)
    all_hi = {g: {"min_cap": 58.72} for g in pf.ONLINE_GEARS}
    # 初始挡 80, 高 cap 全挡可行 → A 直接选最快 10 (非逐级升速)。
    d = fp.decide_a("headroom_final", make_preds(all_hi), 80, 58.72, prof, GUARDS_OK)
    check("初始挡 80 → 直接 10", d["action"], 10)
    check("直接加速标记", d["accelerated"], True)
    check_true("g5 迁移禁用", not d["per_gear"][5]["feasible"])
    # 暂停恢复 (current=-1), 10 可行 → 直接 10 (非 v3 最慢 80)。
    d = fp.decide_a("headroom_final", make_preds(all_hi), -1, 58.72, prof, GUARDS_OK)
    check("暂停恢复 → 直接最快 10", d["action"], 10)
    check("恢复 reason", d["reason"], "recover_fastest_feasible")
    # 无可行挡 (全挡路径进未知档) → 暂停。
    all_deep = {g: {"min_cap": 44.77, "start_cap": 58.72} for g in pf.ONLINE_GEARS}
    d = fp.decide_a("headroom_final", make_preds(all_deep), 20, 58.72, prof, GUARDS_OK)
    check("无可行挡暂停", d["action"], -1)
    check("无可行挡 reason", d["pause_reason"], "no_feasible_gear")
    # 红线等号 quiet=41.5 → 暂停; 41.49 → 不暂停。
    g_hot = {**GUARDS_OK, "quiet": 41.5}
    d = fp.decide_a("headroom_final", make_preds(all_hi), 20, 58.72, prof, g_hot)
    check("quiet=41.5 等号暂停", d["action"], -1)
    check("quiet 红线 reason", d["pause_reason"], "quiet_redline")
    g_warm = {**GUARDS_OK, "quiet": 41.49}
    d = fp.decide_a("headroom_final", make_preds(all_hi), 20, 58.72, prof, g_warm)
    check_true("quiet=41.49 不暂停", d["action"] != -1)
    # 当前挡失效 → 直接退到任一可行挡 (g10 路径进未知档失效, 20 可行)。
    per = {g: {"min_cap": 58.72} for g in pf.ONLINE_GEARS}
    per[10] = {"min_cap": 44.77, "start_cap": 58.72}
    d = fp.decide_a("headroom_final", make_preds(per), 10, 58.72, prof, GUARDS_OK)
    check("当前 10 失效 → 直接退 20", d["action"], 20)
    check("直接退标记", d["fallback"], True)
    # 低 cap 51.74: 仅 gear10 授权可行 → 选 10。
    all_lo = {g: {"min_cap": 51.74} for g in pf.ONLINE_GEARS}
    d = fp.decide_a("headroom_final", make_preds(all_lo), -1, 51.74, prof, GUARDS_OK)
    check("低 cap 仅 gear10 可行", d["feasible"], [10])
    check("低 cap 选 10", d["action"], 10)
    # 守卫: 质量失败 / 帧失效 / 未知前台 / 切换未确认 一律暂停。
    for key, reason in (("quality_ok", "quality_check_failed"),
                        ("frame_ok", "frame_collection_failed"),
                        ("foreground_known", "unknown_foreground"),
                        ("switch_confirmed", "switch_unconfirmed")):
        gg = {**GUARDS_OK, key: False}
        d = fp.decide_a("headroom_final", make_preds(all_hi), 20, 58.72, prof, gg)
        check(f"守卫 {key}=False 暂停", d["pause_reason"], reason)


def t7_strict_twin():
    print("[T7] strict_twin 消融 (禁止跌破当前档)")
    prof = pf.load_profile(DEMAND_V2)
    # g10 预测降档 58.72→51.74 (B_low=0 已验证)。
    per = {g: {"min_cap": 58.72} for g in pf.ONLINE_GEARS}
    per[10] = {"min_cap": 51.74, "start_cap": 58.72}
    preds = make_preds(per)
    mh = fp.final_gear_metrics(preds, "headroom_final", 58.72, prof, quiet=40.0)
    check("headroom g10 F=51.74", round(mh[10]["F"], 3), 51.74)
    check("headroom g10 H=0 可行", mh[10]["feasible"], True)
    ms = fp.final_gear_metrics(preds, "strict_twin", 58.72, prof, quiet=40.0)
    check("strict g10 F=max(51.74,58.72)=58.72", round(ms[10]["F"], 2), 58.72)
    check("strict g10 H=-6.98 排除", ms[10]["feasible"], False)
    check_true("strict 排除原因 min_cap_below_F", "min_cap_below_F" in ms[10]["reason"])
    # 动作差异: headroom 选 10, strict 禁降档选 20。
    dh = fp.decide_a("headroom_final", preds, 20, 58.72, prof, GUARDS_OK)
    ds = fp.decide_a("strict_twin", preds, 20, 58.72, prof, GUARDS_OK)
    check("headroom 动作 10", dh["action"], 10)
    check("strict 动作 20 (禁跌破当前档)", ds["action"], 20)


def t8_loaders():
    print("[T8] load_profile / load_demand_dict")
    prof = pf.load_profile(DEMAND_V2)
    check("usable_gears", prof.usable, [10, 20, 40, 80])
    check("g5 原因 unverified", prof.reasons[5], "unverified")
    check("g20 原因 ok (高 cap 已验证)", prof.reasons[20], "ok")
    # 向后兼容 dict: 只导出 verified 且 R/B 非 null。
    d = pf.load_demand_dict(DEMAND_V2)
    check_true("dict 不含 g5 (B=null)", 5 not in d)
    check("dict g10 R/B", (d[10]["R"], d[10]["B"]), (51.74, 0.0))
    check("dict g10 B_low=0", d[10]["B_low"], 0.0)
    check_true("dict g20 无 B_low (None)", "B_low" not in d[20])
    # premise_met=False → RuntimeError。
    import json
    import tempfile
    bad = {"premise_met": False, "demand_per_gear": {}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(bad, f)
        bad_path = f.name
    raised = False
    try:
        pf.load_profile(bad_path)
    except RuntimeError:
        raised = True
    os.unlink(bad_path)
    check("premise_met=False 抛 RuntimeError", raised, True)
    # 不存在路径 → None。
    check("不存在路径→None", pf.load_profile("/no/such/file.json"), None)


def main():
    t1_cap_tier()
    t2_authorization_matrix()
    t3_cell_defects()
    t4_path_evidence()
    t5_4080_fix_regression()
    t6_json_to_action()
    t7_strict_twin()
    t8_loaders()
    print(f"\n{'='*50}")
    if FAILS:
        print(f"[test_c3_profile] FAIL: {len(FAILS)} 项 -> {FAILS}")
        sys.exit(1)
    print("[test_c3_profile] 全部 PASS (合成测试, 不代表手机实测)")
    sys.exit(0)


if __name__ == "__main__":
    main()