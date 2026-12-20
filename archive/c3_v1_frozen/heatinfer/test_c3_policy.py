#!/usr/bin/env python3
"""C3 离线策略原型验收 (计划 v2 §5 第一步"已有原型")。

验证项 (合成测试不代表手机实测):
  T1 冻结 M3 接口: predict 调 evaluate_actions, risk_model=None+tps_map=None
     -> action=None, 逐挡 cap_path 长度 H+1, M3 校正开启, 无概率。
  T2 余量边界 (§2.1 示例表): H=0 可选 / H<0 排除; m3 用当前实测档,
     headroom 用 R+B; 已处低档保持时 headroom 仍须退让。
  T3 换挡转移 (§2.3): 当前挡失效退最快可行更慢挡 / 无解暂停 /
     恢复从最慢可行挡 / 稳定每拍最多加速一级 / 不跨越不可行挡。
  T4 保护与守卫: quiet>=41.5 暂停 / 未知前台 / 切换未确认 / 帧失效 /
     质量失败 / 预测触线 / uncertain / ood / 未标定逐挡排除。
  T5 六臂顺序 (§3.3): 20 区组 (2 预试+18 正式), 108 正式轮,
     每场景 6x6 拉丁方 + 有向相邻对平衡。
用法: python3 -B heatinfer/test_c3_policy.py   (退出码 0=全过)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402
import gen_c3_protocol as gp  # noqa: E402

FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


def check_true(name, cond):
    check(name, bool(cond), True)


def make_pred(min_cap, start_cap=None, temp_max=40.0, uncertain=False,
              ood=False, horizon=30, n=None):
    """合成单挡预测: cap_path 长 horizon+1, 最小值 min_cap; 温度路径恒 temp_max。"""
    if n is None:
        n = horizon + 1
    start = start_cap if start_cap is not None else min_cap
    cap_path = [float(start)] + [float(min_cap)] * (n - 1)
    return {"cap_path": cap_path, "temperature_path": [float(temp_max)] * n,
            "min_cap": float(min_cap), "uncertain": uncertain, "ood": ood,
            "hard_throttle": bool(min_cap < start - 1e-9)}


def make_preds(per_gear, horizon=30):
    """per_gear: {g: make_pred kwargs}。补 -1 暂停基线。"""
    per = {g: make_pred(horizon=horizon, **kw) for g, kw in per_gear.items()}
    per[-1] = make_pred(min_cap=cp.INIT_CAP_PCT, horizon=horizon)
    return {"per_candidate": per, "action": None}


GUARDS_OK = {"quiet": 40.0, "foreground_known": True,
             "switch_confirmed": True, "frame_ok": True, "quality_ok": True}


def t1_frozen_interface():
    print("[T1] 冻结 M3 接口 (predict 调 evaluate_actions)")
    env = cp.load_env()
    # 合成热状态: quiet≈40°C, 热点略高, 前台中等负载。
    state = (41.0, 40.5, 40.0)
    hist = {k: 0.0 for k in ("slope10", "slope30", "slope60",
                             "pmean10", "pmean30", "pmean60",
                             "heat60", "t_since_stop", "z30", "z60", "z120")}
    res = cp.predict(env, state, hist, (1.5, 0.5), cp.INIT_CAP_PCT,
                     horizon=30)
    check("action=None (关闭内部选挡)", res["action"], None)
    check("risk_model=hard_gate (关闭 P2)", res["risk_model"], "hard_gate")
    check("M3 残差校正开启", res["residual_correction"], True)
    check("horizon=30", res["horizon_s"], 30.0)
    per = res["per_candidate"]
    check_true("含全部上线挡+暂停",
               all(g in per for g in cp.CANDIDATES))
    check("cap_path 长度 H+1=31", len(per[10]["cap_path"]), 31)
    check("throttle_probability=None (无概率)",
          per[10]["throttle_probability"], None)
    check_true("min_cap 为 cap_path 最小值",
               abs(per[10]["min_cap"] - min(per[10]["cap_path"])) < 1e-9)
    # 首点对齐实测档 (init_cap re-sync)。
    check("cap_path 首点=实测档", per[10]["cap_path"][0], cp.INIT_CAP_PCT)
    # 诊断窗附加 (不参与选挡)。
    res2 = cp.predict(env, state, hist, (1.5, 0.5), cp.INIT_CAP_PCT,
                      horizon=30, diag_horizons=(15, 60))
    check_true("诊断窗 15/60 附加", set(res2["diagnostics"]) == {15, 60})
    check("诊断窗 15 路径长 16",
          len(res2["diagnostics"][15][10]["cap_path"]), 16)
    # 在线默认 recovery_horizon=0 (跳过纯诊断恢复模拟): 选挡相关字段
    # 必须与 rh=120 全一致 (延迟优化不改语义)。
    res3 = cp.predict(env, state, hist, (1.5, 0.5), cp.INIT_CAP_PCT,
                      horizon=30, recovery_horizon=120.0)
    for g in cp.CANDIDATES:
        for k in ("cap_path", "temperature_path", "min_cap",
                  "hard_throttle", "uncertain", "ood"):
            check(f"rh0≡rh120 g={g} {k}",
                  res["per_candidate"][g][k], res3["per_candidate"][g][k])


def t2_headroom_boundary():
    print("[T2] 余量边界 (§2.1 示例表)")
    # 场景 A: 58.72 -> 51.74, 轻负载 F=51.74 -> H=0 可选。
    preds = make_preds({g: {"min_cap": 51.74, "start_cap": 58.72}
                        for g in cp.ONLINE_GEARS})
    demand = {g: {"R": 51.74, "B": 0.0} for g in cp.ONLINE_GEARS}
    m = cp.gear_metrics(preds, "headroom", 58.72, demand, quiet=40.0)
    check("A: H=min_cap-F=0", round(m[10]["H"], 6), 0.0)
    check("A: H=0 可行", m[10]["feasible"], True)
    # 场景 B: 同路径但交互要求更高 F=58.72 -> H=-6.98 排除。
    demand_b = {g: {"R": 58.72, "B": 0.0} for g in cp.ONLINE_GEARS}
    mb = cp.gear_metrics(preds, "headroom", 58.72, demand_b, quiet=40.0)
    check("B: H=-6.98", round(mb[10]["H"], 2), -6.98)
    check("B: H<0 排除", mb[10]["feasible"], False)
    check("B: 排除原因 min_cap_below_F", mb[10]["reason"], "min_cap_below_F")
    # 场景 C: 已处 51.74 保持, 交互要求更高 F=58.72 -> 即使不再降档也退让。
    preds_c = make_preds({g: {"min_cap": 51.74, "start_cap": 51.74}
                          for g in cp.ONLINE_GEARS})
    mc = cp.gear_metrics(preds_c, "headroom", 51.74, demand_b, quiet=40.0)
    check("C: headroom H=-6.98 退让", mc[10]["feasible"], False)
    # m3 对照: F=当前实测档。已处 51.74 保持 -> H=0 可行 (严格不降档)。
    mc_m3 = cp.gear_metrics(preds_c, "m3", 51.74, {}, quiet=40.0)
    check("C: m3 F=当前档 51.74", mc_m3[10]["F"], 51.74)
    check("C: m3 H=0 可行", mc_m3[10]["feasible"], True)
    # m3: 58.72 -> 51.74 预测降档 -> H=-6.98 排除。
    mm3 = cp.gear_metrics(preds, "m3", 58.72, {}, quiet=40.0)
    check("m3: 预测降档 H=-6.98 排除", mm3[10]["feasible"], False)
    # B>0 预留抬高门槛。
    demand_r = {g: {"R": 51.74, "B": 3.0} for g in cp.ONLINE_GEARS}
    mr = cp.gear_metrics(preds, "headroom", 58.72, demand_r, quiet=40.0)
    check("B=3 预留: F=54.74", round(mr[10]["F"], 2), 54.74)
    check("B=3 预留: H=-3.0 排除", mr[10]["feasible"], False)
    # 状态条件 B_low (§2.2.4 细化): cap>R 用保守 B; cap≤R 用 B_low。
    demand_s = {g: {"R": 51.74, "B": 6.976, "B_low": 0.0}
                for g in cp.ONLINE_GEARS}
    ms_hi = cp.gear_metrics(preds, "headroom", 58.72, demand_s, quiet=40.0)
    check("cap>R: F=R+B=58.716", round(ms_hi[10]["F"], 3), 58.716)
    check("cap>R: 预测降档排除", ms_hi[10]["feasible"], False)
    ms_lo = cp.gear_metrics(preds_c, "headroom", 51.74, demand_s, quiet=40.0)
    check("cap≤R: F=R+B_low=51.74", round(ms_lo[10]["F"], 3), 51.74)
    check("cap≤R: 保持低档 H=0 可行", ms_lo[10]["feasible"], True)
    # 无 B_low 键时退化为保守 B (手写/旧表向后兼容)。
    demand_nb = {g: {"R": 51.74, "B": 6.976} for g in cp.ONLINE_GEARS}
    mnb = cp.gear_metrics(preds_c, "headroom", 51.74, demand_nb, quiet=40.0)
    check("无 B_low 键: cap≤R 仍用保守 B", round(mnb[10]["F"], 3), 58.716)
    # 容差 (实测频率比 51.744 vs 名义 51.74): 低档分支必须触发。
    ms_tol = cp.gear_metrics(preds_c, "headroom", 51.744, demand_s, quiet=40.0)
    check("cap=51.744 容差内: F=R+B_low=51.74", round(ms_tol[10]["F"], 3), 51.74)
    check("cap=51.744 低档可行", ms_tol[10]["feasible"], True)
    # 显式 B_low=None: 低档转场未验证 → 逐挡排除 (§2.2.4 缺样)。
    demand_nl = {g: {"R": 51.74, "B": 6.976, "B_low": None}
                 for g in cp.ONLINE_GEARS}
    mnl_lo = cp.gear_metrics(preds_c, "headroom", 51.744, demand_nl, quiet=40.0)
    check("B_low=None: 低档排除", mnl_lo[10]["feasible"], False)
    mnl_hi = cp.gear_metrics(preds, "headroom", 58.72, demand_nl, quiet=40.0)
    check("B_low=None: 高 cap 仍用保守 B", round(mnl_hi[10]["F"], 3), 58.716)
    # v2-refined 主假设关键行为: B=0 时高 cap 允许预测降档 (H=0 可选)。
    demand_v2 = {g: {"R": 51.74, "B": 0.0, "B_low": 0.0}
                 for g in cp.ONLINE_GEARS}
    mv2 = cp.gear_metrics(preds, "headroom", 58.72, demand_v2, quiet=40.0)
    check("v2: 预测降档 58.72->51.74 F=51.74 H=0", round(mv2[10]["H"], 3), 0.0)
    check("v2: 允许降档挡可行 (主假设可检验)", mv2[10]["feasible"], True)
    mm3_v2 = cp.gear_metrics(preds, "m3", 58.72, {}, quiet=40.0)
    check("v2: m3 同路径仍排除 (F=当前档)", mm3_v2[10]["feasible"], False)
    # m3 低档状态公平性: 实测 51.744 vs 模型名义 51.74, H=-0.004 舍入伪差
    # 不得判不可行 (否则 m3 降档后永久暂停, 偏袒 headroom)。
    mm3_lo = cp.gear_metrics(preds_c, "m3", 51.744, {}, quiet=40.0)
    check("m3 低档: H=-0.004 容差内可行", mm3_lo[10]["feasible"], True)
    preds_deep = make_preds({g: {"min_cap": 44.77, "start_cap": 51.74}
                             for g in cp.ONLINE_GEARS})
    mm3_deep = cp.gear_metrics(preds_deep, "m3", 51.744, {}, quiet=40.0)
    check("m3: 预测再降档 51.74->44.77 仍排除", mm3_deep[10]["feasible"], False)


def t3_transitions():
    print("[T3] 换挡转移规则 (§2.3)")
    # 全挡可行 (min_cap 高于门槛): 稳定运行每拍最多加速一级。
    preds = make_preds({g: {"min_cap": 58.72} for g in cp.ONLINE_GEARS})
    demand = {g: {"R": 50.0, "B": 0.0} for g in cp.ONLINE_GEARS}
    # 当前 20ms (idx2), 紧邻更快 10ms 可行 -> 加速到 10。
    d = cp.decide("headroom", preds, 20, 58.72, demand, GUARDS_OK)
    check("稳定加速一级 20->10", d["action"], 10)
    check("accelerated 标记", d["accelerated"], True)
    # 当前 5ms (最快 idx0) -> 保持。
    d = cp.decide("headroom", preds, 5, 58.72, demand, GUARDS_OK)
    check("最快挡保持", d["action"], 5)
    check("保持 reason=hold", d["reason"], "hold")
    # 不跨越不可行挡: 10ms 不可行, 当前 20 -> 不能跳到 5, 保持 20。
    per = {g: {"min_cap": 58.72} for g in cp.ONLINE_GEARS}
    per[10] = {"min_cap": 40.0}  # 10ms 预测深降 -> H<0 不可行
    preds_skip = make_preds(per)
    d = cp.decide("headroom", preds_skip, 20, 58.72, demand, GUARDS_OK)
    check("不跨越不可行挡 (10 不可行) 保持 20", d["action"], 20)
    # 当前挡失效 -> 退最快可行更慢挡。当前 10 失效, 20/40/80 可行 -> 退 20。
    per2 = {g: {"min_cap": 58.72} for g in cp.ONLINE_GEARS}
    per2[10] = {"min_cap": 40.0}
    d = cp.decide("headroom", make_preds(per2), 10, 58.72, demand, GUARDS_OK)
    check("当前失效退最快可行更慢挡 10->20", d["action"], 20)
    check("fallback 标记", d["fallback"], True)
    # 无更慢可行挡 -> 暂停。当前 80 (最慢) 失效, 其余更快也全不可行。
    per3 = {g: {"min_cap": 40.0} for g in cp.ONLINE_GEARS}
    d = cp.decide("headroom", make_preds(per3), 80, 58.72, demand, GUARDS_OK)
    check("无可行挡暂停", d["action"], -1)
    # 恢复 (当前 -1): 从最慢可行挡开始。仅 40/80 可行 -> 选 80。
    per4 = {5: {"min_cap": 40.0}, 10: {"min_cap": 40.0},
            20: {"min_cap": 40.0}, 40: {"min_cap": 58.72},
            80: {"min_cap": 58.72}}
    d = cp.decide("headroom", make_preds(per4), -1, 58.72, demand, GUARDS_OK)
    check("恢复从最慢可行挡 80", d["action"], 80)
    check("恢复 reason", d["reason"], "recover_slowest_feasible")
    # 恢复后下一拍稳定加速一级 80->40。
    d = cp.decide("headroom", make_preds(per4), 80, 58.72, demand, GUARDS_OK)
    check("恢复后加速一级 80->40", d["action"], 40)
    # 两动态臂共用转移规则: m3 同样恢复从最慢可行挡。
    preds_m3 = make_preds({g: {"min_cap": 58.72} for g in cp.ONLINE_GEARS})
    d = cp.decide("m3", preds_m3, -1, 58.72, {}, GUARDS_OK)
    check("m3 恢复从最慢可行挡 80", d["action"], 80)


def t4_protection():
    print("[T4] 保护与守卫")
    preds = make_preds({g: {"min_cap": 58.72} for g in cp.ONLINE_GEARS})
    demand = {g: {"R": 50.0, "B": 0.0} for g in cp.ONLINE_GEARS}
    # quiet 红线 41.5 -> 暂停 (即使预测余量充足)。
    g_hot = {**GUARDS_OK, "quiet": 41.5}
    d = cp.decide("headroom", preds, 20, 58.72, demand, g_hot)
    check("quiet>=41.5 暂停", d["action"], -1)
    check("quiet 红线原因", d["pause_reason"], "quiet_redline")
    # 41.11 cap 转档阈值不触发暂停 (与红线分开)。
    g_cap = {**GUARDS_OK, "quiet": 41.11}
    d = cp.decide("headroom", preds, 20, 58.72, demand, g_cap)
    check_true("41.11 不暂停 (cap 阈值非红线)", d["action"] != -1)
    # 守卫: 未知前台 / 切换未确认 / 帧失效 / 质量失败。
    for key, reason in (("foreground_known", "unknown_foreground"),
                        ("switch_confirmed", "switch_unconfirmed"),
                        ("frame_ok", "frame_collection_failed"),
                        ("quality_ok", "quality_check_failed")):
        gg = {**GUARDS_OK, key: False}
        d = cp.decide("headroom", preds, 20, 58.72, demand, gg)
        check(f"守卫 {key}=False 暂停", d["pause_reason"], reason)
    # 预测触线: 温度路径 max>=41.5 -> 该挡排除。
    preds_touch = make_preds({g: {"min_cap": 58.72, "temp_max": 41.6}
                              for g in cp.ONLINE_GEARS})
    m = cp.gear_metrics(preds_touch, "headroom", 58.72, demand, quiet=40.0)
    check("预测触线排除", m[10]["feasible"], False)
    check_true("预测触线原因", "predicted_touch_redline" in m[10]["reason"])
    # uncertain / ood 排除。
    preds_u = make_preds({g: {"min_cap": 58.72, "uncertain": True}
                          for g in cp.ONLINE_GEARS})
    m = cp.gear_metrics(preds_u, "headroom", 58.72, demand, quiet=40.0)
    check("uncertain 排除", m[10]["feasible"], False)
    preds_o = make_preds({g: {"min_cap": 58.72, "ood": True}
                          for g in cp.ONLINE_GEARS})
    m = cp.gear_metrics(preds_o, "headroom", 58.72, demand, quiet=40.0)
    check("ood 排除", m[10]["feasible"], False)
    # 未标定组合逐挡排除 (headroom 缺需求表)。
    m = cp.gear_metrics(preds, "headroom", 58.72, {}, quiet=40.0)
    check("未标定排除", m[10]["feasible"], False)
    check("未标定原因", m[10]["reason"], "uncalibrated")
    # 路径不完整排除。
    preds_short = make_preds({g: {"min_cap": 58.72, "n": 10}
                              for g in cp.ONLINE_GEARS})
    m = cp.gear_metrics(preds_short, "headroom", 58.72, demand, quiet=40.0)
    check_true("路径不完整排除", "path_incomplete" in m[10]["reason"])
    # 固定臂请求挡。
    check("fixed10 请求 10", cp.fixed_arm_action("fixed10"), 10)
    check("fixed20 请求 20", cp.fixed_arm_action("fixed20"), 20)


def t5_protocol_order():
    print("[T5] 六臂顺序与拉丁方平衡 (§3.3)")
    proto = gp.build_protocol()
    check("区组总数 20", len(proto["blocks"]), 20)
    check("预试轮次 12", proto["pilot"]["rounds"], 12)
    check("正式轮次 108", proto["formal"]["rounds"], 108)
    check("正式区组 18", proto["formal"]["blocks"], 18)
    check("六臂", proto["arms"], cp.ARMS)
    check_true("平衡校验全过", proto["balance_checks"]["all_pass"])
    check("有向相邻对 30", proto["balance_checks"]["n_directed_pairs"], 30)
    # 每场景内 6 区组构成 6x6 拉丁方: 每臂每位置恰好一次。
    for scene in gp.SCENES:
        blocks = [b for b in proto["blocks"]
                  if b["kind"] == "formal" and b["scene"] == scene]
        check(f"{scene} 正式区组 6", len(blocks), 6)
        orders = [b["order"] for b in blocks]
        col_ok = all(sorted(o[c] for o in orders) == sorted(cp.ARMS)
                     for c in range(6))
        check_true(f"{scene} 每位置六臂各一次", col_ok)
        pairs = {}
        for o in orders:
            for a, b in zip(o, o[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
        check_true(f"{scene} 有向相邻对各一次",
                   len(pairs) == 30 and all(v == 1 for v in pairs.values()))
        # 每场景含 2 初态 x 3 重复。
        temps = sorted(b["init_temp_C"] for b in blocks)
        check(f"{scene} 初态分布", temps,
              sorted([40.0, 40.6] * 3))
    # 相位平移 0/1/2/3 循环。
    offsets = [b["phase_offset_s"] for b in proto["blocks"]
               if b["kind"] == "formal"]
    check_true("相位平移在 0..3", all(0 <= o <= 3 for o in offsets))
    # 预试不进入主结果。
    check_true("预试不进主结果",
               all(not b["enters_main_result"] for b in proto["blocks"]
                   if b["kind"] == "pilot"))


def main():
    t1_frozen_interface()
    t2_headroom_boundary()
    t3_transitions()
    t4_protection()
    t5_protocol_order()
    print(f"\n{'='*50}")
    if FAILS:
        print(f"[test_c3_policy] FAIL: {len(FAILS)} 项 -> {FAILS}")
        sys.exit(1)
    print("[test_c3_policy] 全部 PASS (合成测试, 不代表手机实测)")
    sys.exit(0)


if __name__ == "__main__":
    main()