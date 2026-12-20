"""C3 单周期性能余量调度策略 (离线原型, 计划 v2 §2.1/2.3)。

主问题: 前台保持流畅的条件下, 允许 CPU 降档能给后台 NPU 推理多带来多少
真实吞吐。本模块只做"预测 + 选挡", 不触设备、不发控制文件、不做快环。
设备接线 (c3_state/run_c3) 在第三步引入, 届时调用本模块的 predict/decide。

设计边界 (与计划严格对齐):
  - 单周期: 每 4 s 一拍, 只执行下一拍动作; 15/60 s 仅作离线诊断。
  - 关闭快环: 不根据触摸或全局 CPU 利用率异步改挡 (PacedQnn fast_loop=False)。
  - 预测复用 C2 冻结接口 evaluate_actions: M3 残差校正逐挡 cap 路径,
    risk_model=None (硬门控, 无概率) + tps_map=None (关闭内部选挡与 P2)。
  - 性能余量 H(t,g) = min_{k=0..30} C_g(k) - F(x,g), 单位百分点。
      m3 臂:       F = 当前实测档 C(t)        (严格不降档对照)
      headroom 臂: F = R(x,g) + B(x,g)        (主方案, 需求表给定)
    H >= 0 且温度/前台质量/不确定/OOD 检查通过的运行挡才可选。
  - 独立保留: 设备热保护 (quiet >= 41.5°C 暂停)、失联暂停、合作终止。
    41.11°C 的 cap 转档阈值与 41.5°C 温度红线分开处理。

挡位语义: sleep_ms 越小吞吐越快、入热越多。ONLINE_GEARS 按 sleep_ms 升序
(快 -> 慢), 索引 0 最快。0 ms 不上线 (仅作历史参考), -1 = 暂停。

转移规则 (§2.3, 两动态臂 m3/headroom 共用):
  - 当前挡失效: 立即退至"最快可行的更慢挡"; 无更慢可行挡则暂停。
  - 恢复 (当前 -1): 从"最慢可行挡"开始。
  - 稳定运行: 每拍最多加速一级 (仅到紧邻更快挡), 不跨越不可行挡。
  - 守卫 (未知前台/切换未确认/帧采集失效/质量失败/quiet 红线) 一律暂停。

本模块为纯函数式离线原型: predict 需 freeze_c2.load_all() 环境;
decide/gear_metrics 可用合成 per_candidate 预测测试, 不依赖设备。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- 冻结常量 (计划 v2) ----
ONLINE_GEARS = [5, 10, 20, 40, 80]          # 快 -> 慢 (sleep_ms 升序), 0 不上线
GEAR_INDEX = {g: i for i, g in enumerate(ONLINE_GEARS)}
CANDIDATES = ONLINE_GEARS + [-1]            # 候选含暂停基线
# 吞吐先验 (tok/s, §2.3): 仅离线诊断/排序参考, 真实吞吐以闭环实测为准。
TPS_PRIOR = {5: 35.85, 10: 31.87, 20: 23.90, 40: 15.93, 80: 7.97}
HORIZON_S = 12                              # 主预测窗 (C3v3: 30→12, 短窗减少虚报暂停)
DIAG_HORIZONS = (15, 60)                    # 离线诊断窗
CONTROL_PERIOD_S = 4.0                      # 单周期拍间隔
QUIET_PAUSE_C = 41.5                        # 温度红线 (独立热保护)
CAP_ENTRY_C = 41.11                         # 51.74% 档进入阈值 (诊断, 非红线)
INIT_CAP_PCT = 58.72                        # 起始 CPU7 档位 (§3.3)
ARMS = ["fg_only", "fixed10", "fixed20", "current", "m3", "headroom"]
DYNAMIC_ARMS = ("m3", "headroom")           # 共用转移规则的两动态臂


def load_env():
    """载入 C2 冻结环境 (predictor/sch/gear_w/resid_model 等)。"""
    import freeze_c2
    return freeze_c2.load_all()


def predict(env, state, history, foreground, init_cap, *,
            horizon=HORIZON_S, candidates=None, power_elapsed_s=0.0,
            diag_horizons=None, recovery_horizon=0.0):
    """每拍预测: 调 C2 evaluate_actions 取 M3 逐挡 cap 路径。

    关闭内部选挡与 P2 (risk_model=None, tps_map=None) -> action=None,
    仅返回 per_candidate 逐挡预测。候选为恒动作 (int 挡位保持 horizon 秒)。
    state=(T1c,T1g,T2); foreground=(pc,pg); history=M3 历史特征 dict
    (fit_c2_residual.history_arrays 口径, None 时标 uncertain)。
    diag_horizons 给定时附加 15/60 s 离线诊断 (不参与选挡)。
    recovery_horizon 默认 0: R(a) 恢复模拟为纯诊断项 (decide 不消费
    recovery_time), 在线跳过省约一半延迟; 已验证 rh=0 与 120 的选挡
    相关字段 (cap/温度路径/min_cap/hard_throttle/uncertain/ood/debt) 全一致。
    离线诊断需要 recovery_time 时显式传 120。
    """
    cands = list(candidates if candidates is not None else CANDIDATES)
    res = env["predictor"].evaluate_actions(
        env["sch"], state, history, foreground, cands,
        horizon=float(horizon), init_cap=init_cap, gear_w=env["gear_w"],
        resid_model=env["resid_model"], risk_model=None, tps_map=None,
        power_elapsed_s=power_elapsed_s, recovery_horizon=recovery_horizon)
    if diag_horizons:
        res["diagnostics"] = {}
        for h in diag_horizons:
            d = env["predictor"].evaluate_actions(
                env["sch"], state, history, foreground, cands,
                horizon=float(h), init_cap=init_cap, gear_w=env["gear_w"],
                resid_model=env["resid_model"], risk_model=None, tps_map=None,
                power_elapsed_s=power_elapsed_s,
                recovery_horizon=recovery_horizon)
            res["diagnostics"][int(h)] = {
                g: {"min_cap": d["per_candidate"][g]["min_cap"],
                    "cap_path": d["per_candidate"][g]["cap_path"]}
                for g in d["per_candidate"]}
    return res


# 实测 cap 为频率比 (如 51.744) 与名义档位 51.74 的舍入容差 (百分点)。
CAP_TOL = 0.01


def _demand_F(demand, g, current_cap=None):
    """headroom 臂门槛 F = R + B。demand[g] = {"R","B"[,"B_low"]} 或 (R,B)。
    状态条件 B (§2.2.4 细化): current_cap≤R+CAP_TOL (已处低档) 时:
      - 表显式给 B_low=None → 低档转场未验证, 逐挡排除 (§2.2.4 缺样);
      - B_low≥0 → 用低档状态预留;
      - 无 B_low 键 (手写/旧表) → 退化保守 B。
    高 cap 状态用全轨迹 B。缺标定或 B<0 时 ok=False。"""
    d = demand.get(g) if demand else None
    if d is None:
        return None, False
    has_low_key = False
    if isinstance(d, dict):
        R, B = d.get("R"), d.get("B")
        B_low = d.get("B_low")
        has_low_key = "B_low" in d
    else:
        R, B = d[0], d[1]
        B_low = None
    if R is None or B is None or float(B) < 0:
        return None, False
    if current_cap is not None and float(current_cap) <= float(R) + CAP_TOL:
        if has_low_key:
            if B_low is None or float(B_low) < 0:
                return None, False  # 低档状态未验证
            B = B_low
    return float(R) + float(B), True


def gear_metrics(preds, arm, current_cap, demand, *,
                 horizon=HORIZON_S, quiet=0.0):
    """逐运行挡计算 F/H 与可行性 (不含转移规则, 供 decide 与测试调用)。

    可行条件: H>=0 且 路径完整 且 非 uncertain 且 非 ood 且
    预测温度未触红线 且 当前 quiet 未触红线 且 (headroom) 已标定。
    m3 臂 F=当前实测档, 不需需求表; headroom 臂 F=R+B, 缺标定排除。
    """
    if arm not in DYNAMIC_ARMS:
        raise ValueError(f"gear_metrics 仅用于动态臂 {DYNAMIC_ARMS}, 收到 {arm}")
    per = preds["per_candidate"]
    out = {}
    for g in ONLINE_GEARS:
        e = per.get(g)
        if e is None:
            out[g] = {"F": None, "H": None, "min_cap": None,
                      "feasible": False, "reason": "no_prediction",
                      "uncertain": True, "ood": False}
            continue
        if arm == "m3":
            F = float(current_cap)
        else:
            F, ok = _demand_F(demand, g, current_cap=current_cap)
            if not ok:
                out[g] = {"F": None, "H": None,
                          "min_cap": float(e["min_cap"]),
                          "feasible": False, "reason": "uncalibrated",
                          "uncertain": bool(e.get("uncertain")),
                          "ood": bool(e.get("ood"))}
                continue
        cap_path = np.asarray(e["cap_path"], dtype=float)
        temp_path = np.asarray(e["temperature_path"], dtype=float)
        min_cap = float(np.min(cap_path))
        H = min_cap - F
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
        # 容差 CAP_TOL: 实测 cap 为频率比 (51.744) vs 模型名义档 (51.74),
        # m3 F=实测档时 H=-0.004 属舍入伪差, 不得判不可行 (公平性)。
        if H < -CAP_TOL:
            reasons.append("min_cap_below_F")
        out[g] = {"F": float(F), "H": float(H), "min_cap": min_cap,
                  "feasible": not reasons,
                  "reason": ",".join(reasons) if reasons else "ok",
                  "uncertain": bool(e.get("uncertain")),
                  "ood": bool(e.get("ood"))}
    return out


def _guard_pause(guards):
    """守卫检查: 返回暂停原因 (无则 None)。顺序即优先级。"""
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


def decide(arm, preds, current_gear, current_cap, demand, guards, *,
           horizon=HORIZON_S):
    """单周期选挡 + 转移规则 (§2.3)。返回动作与逐挡诊断。

    arm: "m3"/"headroom"。current_gear: 当前运行挡 (int) 或 -1 (暂停)。
    current_cap: 当前实测 C(t) (百分点)。demand: headroom 需求表。
    guards: {quiet, foreground_known, switch_confirmed, frame_ok, quality_ok}。
    返回 {action, reason, feasible, per_gear, fallback, accelerated,
          ood, pause_reason}。action=-1 表示暂停。
    """
    if arm not in DYNAMIC_ARMS:
        raise ValueError(f"decide 仅用于动态臂 {DYNAMIC_ARMS}, 收到 {arm}")
    quiet = float(guards.get("quiet", 0.0))
    metrics = gear_metrics(preds, arm, current_cap, demand,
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

    fallback = accelerated = False
    if current_gear == -1 or current_gear not in GEAR_INDEX:
        # 恢复: 从最慢可行挡开始 (索引最大)。
        target = max(feasible, key=lambda g: GEAR_INDEX[g])
        reason = "recover_slowest_feasible"
    else:
        ci = GEAR_INDEX[current_gear]
        if metrics[current_gear]["feasible"]:
            # 稳定运行: 每拍最多加速一级, 仅到紧邻更快挡, 不跨越不可行挡。
            if ci > 0 and ONLINE_GEARS[ci - 1] in feasible:
                target = ONLINE_GEARS[ci - 1]
                reason = "accelerate_one_level"
                accelerated = True
            else:
                target = current_gear
                reason = "hold"
        else:
            # 当前挡失效: 退至最快可行的更慢挡 (索引 > ci 中最小)。
            slower = [g for g in feasible if GEAR_INDEX[g] > ci]
            if slower:
                target = min(slower, key=lambda g: GEAR_INDEX[g])
                reason = "fallback_slower"
                fallback = True
            else:
                target = -1
                reason = "no_slower_feasible_pause"
                fallback = True
    return {**base, "action": int(target), "reason": reason,
            "fallback": fallback, "accelerated": accelerated,
            "pause_reason": None if target != -1 else reason}


def fixed_arm_action(arm):
    """固定臂请求挡位 (§3.1): fixed10->10, fixed20->20。
    fg_only/current 不由本函数决定 (fg_only 无后台, current 走原调度器)。
    固定挡是请求值, 实际生效分布另报; 共用独立热保护与故障停载。"""
    return {"fixed10": 10, "fixed20": 20}.get(arm)