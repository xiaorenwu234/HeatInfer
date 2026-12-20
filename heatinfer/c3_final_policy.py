#!/usr/bin/env python3
"""C3 final 独立策略模块 (最终收尾计划 §3 候选 A)。

与冻结 v3 c3_policy 解耦: 授权/需求线一律走统一解析器 c3_profile.resolve
(键控授权矩阵 + 路径 cap 证据 + 保守迁移表), 不再用旧 _demand_F 的
"cap<=R" 低态误判。预测复用 v3 冻结接口 cp.predict (M3 残差校正, 纯函数)。

本模块只做"授权 + 可行性 + 选挡", 不触设备、不发控制文件、不做快环。
设备接线 (run_c3_final) 与短动作 B 在后续阶段引入。

候选 A 转移规则 (§3A, 区别于 v3):
  - 守卫 (未知前台/切换未确认/帧失效/质量失败/quiet 红线) 一律暂停。
  - 无可行挡暂停。
  - 优先恢复 10 ms: 10 ms 可行时从暂停或慢挡**直接**进入 10 ms,
    禁止无条件从 80 ms 逐级升速。
  - 10 ms 不可行则依次检查 20/40/80 ms, 直接选最快已验证可行挡
    (当前挡失效时允许直接选任一可行挡, 不强制多停一拍)。

strict_twin 消融 (§4 P2): 与 headroom_final 共用支持集合/预测窗/转移/保护/
**短动作资格**, 唯一变化 F_strict = max(F_headroom, 当前 cap), 即禁止跌破当前档。
m3_ref / fixed10 由 runner 分别用 v3 decide(arm="m3") / 固定请求实现,
不在本模块 (保持对照原转移逻辑, 不主动削弱)。

候选 B 短动作 (§3B, 时序证明通过后启用): A 判 no_feasible_gear 且守卫通过
(未触线) 时, 评估 10/20ms 运行 8s 暂停 4s。预测用 (g, dur_eff) 元组候选
(evaluate_actions: 执行 dur 后暂停补齐 H), dur_eff = 8 + 过冲上界 + 旧挡延迟上界
(保守前缀: 假设新挡立即生效且多跑 delay+overshoot, 旧挡更慢/暂停时单位时间
入热更低 → 预测入热支配实际); 预测窗覆盖完整 4s 暂停后峰值。旧挡快于候选挡
时保守前缀不成立 → 该候选排除 (old_gear_faster_than_candidate)。
只执行第一拍 (设备侧短租约强制到期), 下一拍重算; 执行接线在 run_c3_final。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402  (冻结 v3, 仅复用 predict/常量)
import c3_profile as pf  # noqa: E402

ONLINE_GEARS = cp.ONLINE_GEARS            # [5,10,20,40,80] 快->慢
GEAR_INDEX = cp.GEAR_INDEX
HORIZON_S = cp.HORIZON_S                  # 12
QUIET_PAUSE_C = cp.QUIET_PAUSE_C          # 41.5
CAP_TOL = cp.CAP_TOL                      # 0.01
FINAL_ARMS = ("headroom_final", "strict_twin")

# 候选 B 短动作常量 (§3B)。保守前缀上界取 bt2 实测上界 (停载过冲 0.22s /
# 旧挡延迟 0.059s) 向上取整到 0.5/0.2s, 均低于 §3B 门槛 (1.0/1.5s)。
SHORT_RUN_S = 8.0
SHORT_PAUSE_S = 4.0
B_GEARS = (10, 20)
B_OVERSHOOT_UB_S = 0.5
B_GEAR_DELAY_UB_S = 0.2
B_DUR_EFF_S = SHORT_RUN_S + B_OVERSHOOT_UB_S + B_GEAR_DELAY_UB_S   # 8.7
B_HORIZON_S = B_DUR_EFF_S + SHORT_PAUSE_S                          # 12.7 含暂停后峰值


def final_gear_metrics(preds, arm, current_cap, profile, *,
                       horizon=HORIZON_S, quiet=0.0):
    """逐运行挡授权 + 可行性 (候选 A / strict_twin)。

    headroom_final: F,ok,reason = pf.resolve(profile, g, cap, cap_path)。
      授权失败 (migration_disabled / path_enters_unverified_low / null_demand
      / unverified / unknown_cap_tier 等) 直接排除, reason 为互斥主因。
    strict_twin: 同授权, 但 F = max(F_headroom, 当前 cap) 禁止跌破当前档。
    可行 = 授权 ok 且 H>=-CAP_TOL 且路径完整 且非 uncertain/ood 且
      预测温度未触红线 且当前 quiet 未触红线。
    """
    if arm not in FINAL_ARMS:
        raise ValueError(f"final_gear_metrics 仅用于 {FINAL_ARMS}, 收到 {arm}")
    per = preds["per_candidate"]
    out = {}
    for g in ONLINE_GEARS:
        e = per.get(g)
        if e is None:
            out[g] = {"F": None, "H": None, "min_cap": None,
                      "feasible": False, "reason": "no_prediction",
                      "uncertain": True, "ood": False}
            continue
        cap_path = np.asarray(e["cap_path"], dtype=float)
        F, ok, auth_reason = pf.resolve(profile, g, current_cap,
                                        cap_path=e["cap_path"])
        if not ok:
            out[g] = {"F": None, "H": None,
                      "min_cap": float(e["min_cap"]),
                      "feasible": False, "reason": auth_reason,
                      "uncertain": bool(e.get("uncertain")),
                      "ood": bool(e.get("ood"))}
            continue
        if arm == "strict_twin":
            F = max(float(F), float(current_cap))
        temp_path = np.asarray(e["temperature_path"], dtype=float)
        min_cap = float(np.min(cap_path))
        H = min_cap - float(F)
        reasons = []
        if len(cap_path) < int(horizon) + 1:
            reasons.append("path_incomplete")
        if e.get("uncertain"):
            reasons.append("uncertain")
        if e.get("ood"):
            reasons.append("ood")
        if float(np.max(temp_path)) >= QUIET_PAUSE_C:
            reasons.append("predicted_touch_redline")
        if quiet >= QUIET_PAUSE_C:
            reasons.append("quiet_redline")
        if H < -CAP_TOL:
            reasons.append("min_cap_below_F")
        out[g] = {"F": float(F), "H": float(H), "min_cap": min_cap,
                  "feasible": not reasons,
                  "reason": ",".join(reasons) if reasons else "ok",
                  "uncertain": bool(e.get("uncertain")),
                  "ood": bool(e.get("ood"))}
    return out


def _guard_pause(guards):
    """守卫检查 (与 v3 同优先级): 返回暂停原因 (无则 None)。"""
    if not guards.get("foreground_known", True):
        return "unknown_foreground"
    if not guards.get("switch_confirmed", True):
        return "switch_unconfirmed"
    if not guards.get("frame_ok", True):
        return "frame_collection_failed"
    if not guards.get("quality_ok", True):
        return "quality_check_failed"
    if float(guards.get("quiet", 0.0)) >= QUIET_PAUSE_C:
        return "quiet_redline"
    return None


def decide_a(arm, preds, current_gear, current_cap, profile, guards, *,
             horizon=HORIZON_S):
    """候选 A 单周期选挡 (§3A)。返回动作与逐挡诊断。

    arm: headroom_final / strict_twin。current_gear: int 运行挡或 -1 暂停。
    优先最快已验证可行挡 (10 ms 优先), 直接转移不强制逐级升速。
    """
    if arm not in FINAL_ARMS:
        raise ValueError(f"decide_a 仅用于 {FINAL_ARMS}, 收到 {arm}")
    quiet = float(guards.get("quiet", 0.0))
    metrics = final_gear_metrics(preds, arm, current_cap, profile,
                                 horizon=horizon, quiet=quiet)
    feasible = [g for g in ONLINE_GEARS if metrics[g]["feasible"]]
    ood = any(metrics[g]["ood"] for g in ONLINE_GEARS)
    base = {"per_gear": metrics, "feasible": feasible, "ood": ood,
            "arm": arm, "current_gear": int(current_gear),
            "current_cap": float(current_cap)}

    pause_reason = _guard_pause(guards)
    if pause_reason is not None:
        return {**base, "action": -1, "reason": pause_reason,
                "fallback": False, "accelerated": False,
                "pause_reason": pause_reason}
    if not feasible:
        return {**base, "action": -1, "reason": "no_feasible_gear",
                "fallback": False, "accelerated": False,
                "pause_reason": "no_feasible_gear"}

    # 候选 A: 直接选最快可行挡 (ONLINE_GEARS 快->慢, feasible 保序)。
    target = feasible[0]
    fallback = accelerated = False
    if target == current_gear:
        reason = "hold"
    elif current_gear == -1 or current_gear not in GEAR_INDEX:
        reason = "recover_fastest_feasible"   # A 恢复直接最快 (非 v3 最慢)
        accelerated = True
    elif GEAR_INDEX[target] < GEAR_INDEX[current_gear]:
        reason = "accelerate_direct"          # 可跨级直接加速
        accelerated = True
    else:
        reason = "fallback_direct"            # 直接退到任一可行挡
        fallback = True
    return {**base, "action": int(target), "reason": reason,
            "fallback": fallback, "accelerated": accelerated,
            "pause_reason": None}


def b_short_metrics(preds_b, arm, current_cap, current_gear, profile, *,
                    horizon=B_HORIZON_S, quiet=0.0):
    """B 短动作逐挡授权 + 可行性 (与 A 同授权/保护, 预测为 (g,dur_eff) 元组)。

    preds_b: 独立一次 cp.predict(candidates=[(g,B_DUR_EFF_S)...],
    horizon=B_HORIZON_S) 的返回 (per_candidate 以 int g 为键, 不可与 A 的
    int 候选混传——同挡会互相覆盖)。保守前缀仅当旧挡不快于候选挡时成立。
    """
    if arm not in FINAL_ARMS:
        raise ValueError(f"b_short_metrics 仅用于 {FINAL_ARMS}, 收到 {arm}")
    per = preds_b["per_candidate"]
    out = {}
    for g in B_GEARS:
        e = per.get(g)
        if e is None:
            out[g] = {"F": None, "H": None, "min_cap": None,
                      "feasible": False, "reason": "no_prediction"}
            continue
        if (current_gear != -1 and current_gear in GEAR_INDEX
                and GEAR_INDEX[current_gear] < GEAR_INDEX[g]):
            out[g] = {"F": None, "H": None,
                      "min_cap": float(e["min_cap"]), "feasible": False,
                      "reason": "old_gear_faster_than_candidate"}
            continue
        cap_path = np.asarray(e["cap_path"], dtype=float)
        F, ok, auth_reason = pf.resolve(profile, g, current_cap,
                                        cap_path=e["cap_path"])
        if not ok:
            out[g] = {"F": None, "H": None,
                      "min_cap": float(e["min_cap"]),
                      "feasible": False, "reason": auth_reason}
            continue
        if arm == "strict_twin":
            F = max(float(F), float(current_cap))
        temp_path = np.asarray(e["temperature_path"], dtype=float)
        min_cap = float(np.min(cap_path))
        H = min_cap - float(F)
        reasons = []
        if len(cap_path) < int(horizon) + 1:
            reasons.append("path_incomplete")
        if e.get("uncertain"):
            reasons.append("uncertain")
        if e.get("ood"):
            reasons.append("ood")
        if float(np.max(temp_path)) >= QUIET_PAUSE_C:
            reasons.append("predicted_touch_redline")
        if quiet >= QUIET_PAUSE_C:
            reasons.append("quiet_redline")
        if H < -CAP_TOL:
            reasons.append("min_cap_below_F")
        out[g] = {"F": float(F), "H": float(H), "min_cap": min_cap,
                  "feasible": not reasons,
                  "reason": ",".join(reasons) if reasons else "ok"}
    return out


def decide_a_b(arm, preds, current_gear, current_cap, profile, guards, *,
               horizon=HORIZON_S, preds_b=None):
    """候选 A+B 单周期决策 (§3B): A 优先; A 无合格运行挡且未触线时评估 B。

    preds_b=None (B 禁用/未提供短动作预测) 时退化为纯 A。返回在 decide_a
    结果上附加 b_used/b 诊断; B 选中时 action=(g, SHORT_RUN_S) 元组,
    reason="b_short_run"。只执行第一拍, 下一拍重算 (runner 负责)。
    """
    d = decide_a(arm, preds, current_gear, current_cap, profile, guards,
                 horizon=horizon)
    d["b_used"] = False
    d["b"] = None
    if d["action"] != -1:
        return d
    if preds_b is None:
        d["b"] = {"triggered": False, "reason": "b_disabled_or_no_preds"}
        return d
    if d.get("pause_reason") != "no_feasible_gear":
        d["b"] = {"triggered": False,
                  "reason": f"guard_pause:{d.get('pause_reason')}"}
        return d
    quiet = float(guards.get("quiet", 0.0))
    mb = b_short_metrics(preds_b, arm, current_cap, current_gear, profile,
                         horizon=B_HORIZON_S, quiet=quiet)
    feas = [g for g in B_GEARS if mb[g]["feasible"]]
    d["b"] = {"triggered": True, "per_gear": mb, "feasible": feas,
              "short_run_s": SHORT_RUN_S, "short_pause_s": SHORT_PAUSE_S,
              "dur_eff_s": B_DUR_EFF_S, "horizon_s": B_HORIZON_S,
              "overshoot_ub_s": B_OVERSHOOT_UB_S,
              "gear_delay_ub_s": B_GEAR_DELAY_UB_S}
    if feas:
        g = feas[0]                       # 10ms 优先 (快->慢)
        d["action"] = (int(g), SHORT_RUN_S)
        d["reason"] = "b_short_run"
        d["b_used"] = True
        d["pause_reason"] = None
    else:
        d["b"]["reason"] = "b_no_feasible_short_gear"
    return d