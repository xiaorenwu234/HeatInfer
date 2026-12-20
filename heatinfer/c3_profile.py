#!/usr/bin/env python3
"""C3 统一需求/授权解析器 (最终收尾计划 §2.1)。

运行 (run_c3)、回放 (c3_horizon_study)、冻结 (freeze_c3) **只使用这一份**解析器,
不再各自透传 null 键。修复旧 c3_policy._demand_F 的低态误判: 旧版以
"当前 cap <= R + 容差" 判低态, 对 R=58.72 的 40/80 ms 在高 cap 58.72 时误判为
低态 → 取 B_low=None → 错误排除。本版按**实测 cap 档** (51.74 低 / 58.72 高)
判态, 与挡位 R 无关。

键控授权 (§2.1.1): 以设备/应用版本与页面/刷新率/可观测交互阶段/挡位/实测 cap 档
为键, 存 verified/R/B/证据编号/有效范围。通过标定 cap 档归一化, 误差 <=0.01 个
百分点才匹配。缺键/null/非有限值/超范围/未验证分别记录原因, 均不可放行。
**明确数值 0 才等于零预留** (B=0 合法, B=None 不是 0)。

路径 cap 证据 (§2.1.2): 额外检查预测路径经过的 cap 档是否有该挡位证据。
未验证 20 ms 低档时, 即使当前在高档, 也不能让 20 ms 的预测路径进入低档。
F = R + B, H = min(cap_path) - F, H=0 仍可行 (H 由 c3_policy.gear_metrics 算)。

保守迁移表 (§2.1.3, 标定前默认; 标定后只修改有新证据的单元格):
  当前 cap   5ms    10ms   20ms                 40/80ms
  58.72%     禁用   允许   仅在路径支持范围内允许  允许, 需求线 58.72%
  51.74%     禁用   允许   新标定合格前禁用       禁用
  其他/未知  暂停   暂停   暂停                  暂停

在线阶段采用已发生帧活动/前台负载/焦点, 不读取未来脚本; 静态无帧不能推断零需求。
阶段不可可靠识别时采用经过验证的共同需求, 结论限于该页面。
"""
import json
import math
import os

# 实测 CPU7 cap 档 (百分点)。高=58.72, 低=51.74 (41.11°C 转档阈值进入)。
HIGH_CAP_TIER = 58.72
LOW_CAP_TIER = 51.74
CAP_TOL = 0.01                  # 频率比 51.744 vs 名义 51.74 的舍入容差
ONLINE_GEARS = [5, 10, 20, 40, 80]

# 保守迁移授权矩阵 (§2.1.3)。"path_conditional" = 仅当预测路径不进入未验证低档。
# 2026-12-20 P2 前: 低 cap 20ms 按预注册规则开放 (P1 probe20 质量配对 3/3×2 场景
# 通过, low_cap_tick_fraction=1.0; 证据 results/c3_final/low20_opening_decision.json,
# 需求表 c3_demand_table_final.json B_low=0/low_verified=true)。其余单元格不变。
MIGRATION = {
    "high": {5: "disabled", 10: "allowed", 20: "path_conditional",
             40: "allowed", 80: "allowed"},
    "low": {5: "disabled", 10: "allowed", 20: "path_conditional",
            40: "disabled", 80: "disabled"},
}


def cap_tier(cap):
    """实测 cap → 档 ("high"/"low"/None)。误差 <=CAP_TOL 才匹配, 否则未知。"""
    if cap is None:
        return None
    try:
        c = float(cap)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(c):
        return None
    if abs(c - HIGH_CAP_TIER) <= CAP_TOL:
        return "high"
    if abs(c - LOW_CAP_TIER) <= CAP_TOL:
        return "low"
    return None


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _cell(demand, g):
    """从 dict 或 DemandProfile 取挡位需求单元格 (原始, 含 null)。"""
    if isinstance(demand, DemandProfile):
        return demand.cells.get(g)
    if not demand:
        return None
    return demand.get(g)


def _norm_cell(raw):
    """归一化单元格为 {R,B,B_low,verified,low_verified,evidence}。"""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return {"R": raw.get("R"), "B": raw.get("B"),
                "B_low": raw.get("B_low"),
                "verified": raw.get("verified", True),
                "low_verified": raw.get("low_transition_verified",
                                        raw.get("B_low") is not None),
                "evidence": raw.get("transition_data") or raw.get("evidence")}
    # (R, B) 元组旧表
    return {"R": raw[0], "B": raw[1], "B_low": None,
            "verified": True, "low_verified": False, "evidence": None}


def _tier_F(demand, g, current_cap):
    """纯 cap 档判态的需求线 F (不含授权矩阵/路径证据)。返回 (F, ok, reason)。

    修复旧 _demand_F 的低态误判: 按实测 cap 档 (非 cap<=R) 判高/低态。
    高态用 B, 低态用 B_low (明确数值 0 才等于零预留)。向后兼容旧 gear_metrics。
    """
    tier = cap_tier(current_cap)
    if tier is None:
        return None, False, "unknown_cap_tier"
    cell = _norm_cell(_cell(demand, g))
    if cell is None:
        return None, False, "missing_key"
    if cell["verified"] is False:
        return None, False, "unverified"
    R, B = cell["R"], cell["B"]
    if R is None or B is None:
        return None, False, "null_demand"
    if not _finite(R) or not _finite(B):
        return None, False, "non_finite_demand"
    if float(B) < 0:
        return None, False, "negative_B"
    if tier == "low":
        B_low = cell["B_low"]
        if B_low is None or not _finite(B_low) or float(B_low) < 0:
            return None, False, "low_unverified"
        B = B_low
    return float(R) + float(B), True, "ok"


def resolve(demand, g, current_cap, cap_path=None):
    """完整授权 + 需求线解析 (final runner 用)。返回 (F, ok, reason)。

    = 保守迁移矩阵 (§2.1.3) + 纯 cap 档 F (_tier_F) + 路径 cap 证据 (§2.1.2)。
    F = R + B; ok=False 时 F=None, reason 为互斥主因。H 由调用方算 (min_cap - F)。
    """
    tier = cap_tier(current_cap)
    if tier is None:
        return None, False, "unknown_cap_tier"
    mig = MIGRATION[tier].get(g, "disabled")
    if mig == "disabled":
        return None, False, "migration_disabled"
    F, ok, reason = _tier_F(demand, g, current_cap)
    if not ok:
        return F, ok, reason
    # 路径 cap 证据: 预测路径进入低档时, 该挡低档必须已验证。
    if cap_path is not None:
        path_tiers = {cap_tier(c) for c in cap_path}
        cell = _norm_cell(_cell(demand, g))
        if "low" in path_tiers:
            low_ok = (cell["B_low"] is not None and _finite(cell["B_low"])
                      and float(cell["B_low"]) >= 0 and cell["low_verified"])
            if not low_ok:
                return None, False, "path_enters_unverified_low"
        if None in path_tiers:
            return None, False, "path_unknown_cap_tier"
    return F, True, "ok"


def demand_F(demand, g, current_cap=None, cap_path=None):
    """c3_policy.gear_metrics 兼容入口: 纯 cap 档 F (修复 40/80 低态误判)。

    返回 (F, ok)。不含授权矩阵 (旧原型/旧测试假设 5ms 可行); final 授权用 resolve。
    cap_path 给定时附加路径 cap 证据检查 (默认 None → 旧行为)。
    """
    F, ok, reason = _tier_F(demand, g, current_cap)
    if not ok:
        return F, ok
    if cap_path is not None:
        path_tiers = {cap_tier(c) for c in cap_path}
        cell = _norm_cell(_cell(demand, g))
        if "low" in path_tiers:
            low_ok = (cell["B_low"] is not None and _finite(cell["B_low"])
                      and float(cell["B_low"]) >= 0 and cell["low_verified"])
            if not low_ok:
                return None, False
        if None in path_tiers:
            return None, False
    return F, ok


class DemandProfile:
    """键控需求剖面 (§2.1.1)。解析 demand_per_gear, 逐挡记录验证状态与原因。

    context: {device, app, page, refresh_hz, phase} — 在线用已发生帧活动/焦点,
    不读未来脚本。阶段不可识别时用经过验证的共同需求, 结论限于该页面。
    """

    def __init__(self, table, context=None, source=None):
        self.context = context or {}
        self.source = source
        self.cells = {}
        self.reasons = {}
        for g in ONLINE_GEARS:
            raw = table.get(g, table.get(str(g)))
            cell = _norm_cell(raw)
            self.cells[g] = cell
            self.reasons[g] = self._validate(g, cell)
        self.usable = [g for g in ONLINE_GEARS
                       if self.reasons[g] == "ok"]

    @staticmethod
    def _validate(g, cell):
        if cell is None:
            return "missing_key"
        if cell["verified"] is False:
            return "unverified"
        if cell["R"] is None or cell["B"] is None:
            return "null_demand"
        if not _finite(cell["R"]) or not _finite(cell["B"]):
            return "non_finite_demand"
        if float(cell["B"]) < 0:
            return "negative_B"
        return "ok"

    def F(self, g, current_cap, cap_path=None):
        return resolve(self, g, current_cap, cap_path)

    def summary(self):
        return {"source": self.source, "context": self.context,
                "usable_gears": self.usable,
                "per_gear_reason": dict(self.reasons)}


def load_profile(path, context=None):
    """加载需求表 → DemandProfile。替代 run_c3/horizon_study/freeze 各自 load_demand。

    §2.2.5 前提未满足 (无允许降档且转场达标组合) 时抛 RuntimeError, 不直接跑正式轮。
    """
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))
    if d.get("premise_met") is False:
        raise RuntimeError("需求表 §2.2.5 前提未满足 (无允许降档且转场达标组合), "
                           "先报告可用性瓶颈")
    table = d.get("demand_per_gear", d)
    return DemandProfile(table, context=context, source=os.path.basename(path))


def load_demand_dict(path):
    """向后兼容: 返回 {g: {R,B[,B_low]}} 纯 dict (旧 gear_metrics/测试用)。

    与 load_profile 同源, 但只导出 verified 且 R/B 非 null 的挡 (旧口径)。
    新代码应优先用 load_profile + resolve (含授权矩阵与路径证据)。
    """
    prof = load_profile(path)
    if prof is None:
        return None
    out = {}
    for g, cell in prof.cells.items():
        if cell is None or cell["verified"] is False:
            continue
        if cell["R"] is None or cell["B"] is None:
            continue
        e = {"R": cell["R"], "B": cell["B"]}
        if cell["B_low"] is not None:
            e["B_low"] = cell["B_low"]
        out[g] = e
    return out