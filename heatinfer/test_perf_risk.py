#!/usr/bin/env python3
"""perf_risk 条件概率 P0-P3 + 双约束决策回归 (第六轮评审 §三)。

覆盖: 分支分类; 概率 F(h) 时间单调; P1 冷却分支偏置校正方向;
双约束决策 (绝对不可行 infeasible / 增量超预算降级暂停 / 正常选最快);
P0 与 perf_headroom 瞬时温度口径一致。
用法: python3 test_perf_risk.py [dir]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
sys.path.insert(0, TARGET)
import perf_risk as pr  # noqa: E402

FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


def approx(name, got, want, tol=1e-6):
    ok = got is not None and abs(got - want) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


print("== 分支分类 ==")
check("升温分支", pr.branch_of([40.0, 40.5, 41.0, 41.5]), "heating")
check("冷却分支", pr.branch_of([41.0, 40.5, 40.0, 39.5]), "cooling")
check("稳态分支", pr.branch_of([40.0, 40.001, 40.0, 40.002]), "steady")

print("== P0 概率时间单调 + 瞬时口径 ==")
sigma = {"5": 0.0433, "15": 0.1368, "30": 0.2647, "60": 0.7002}
p0 = pr.P0GlobalGaussian(sigma)
entry = 41.11
heat = list(np.linspace(40.0, 42.0, 61))
ps = [p0.predict(heat, entry, h) for h in (5, 15, 30, 45, 46, 60)]
check("P0 F(h) 单调 (含 45->46)", all(ps[i] <= ps[i + 1] + 1e-9
                                     for i in range(len(ps) - 1)), True)
# 冷却分支: 瞬时温度下降, P0 风险随 h 衰减 (无前缀峰值下界)。
cool = list(np.linspace(40.7, 39.5, 61))
pc60 = p0.predict(cool, entry, 60)
check("P0 冷却分支 P60 < 0.10 (动作无关下界已消除)", pc60 < 0.10, True)

print("== P1 分支条件偏置校正方向 ==")
# 构造冷却分支样本: 模型高估 (meas < sensor), 残差负偏置。
samples = []
for i in range(20):
    sensor = list(np.linspace(40.7, 39.5, 61))
    meas = list(np.array(sensor) - 0.3)  # 实测比预测低 0.3 (高估)
    samples.append({"branch": "cooling", "gear": -1, "entry": entry,
                    "sensor": sensor, "meas": meas, "y": 0, "h": 60})
p1 = pr.P1BranchGaussian(sigma).fit(samples)
# 冷却分支 mu 应为负 (校正高估)。
check("P1 冷却分支 mu<0 (高估校正)", p1.mu["cooling"][60] < 0, True)
approx("P1 冷却 mu≈-0.3", p1.mu["cooling"][60], -0.3, tol=1e-6)
# 临界初态: P0 给出较高风险, P1 负偏置降低风险。
crit = list(np.linspace(40.9, 40.0, 61))
p0c = p0.predict(crit, entry, 60)
p1c = p1.predict(crit, entry, 60, branch="cooling")
check("P1 冷却风险 <= P0 (负偏置校正)", p1c <= p0c + 1e-9, True)

print("== 双约束决策 ==")
tps = {-1: 0.0, 20: 23.9, 10: 31.87, 5: 35.85, 0: 59.75}
# 正常: 20ms 绝对+增量均可行, 选最快可行。
pm_ok = {-1: 0.02, 20: 0.06, 10: 0.12, 5: 0.30, 0: 0.99}
d = pr.dual_constraint_decision(pm_ok, tps, eps_abs=0.10, eps_inc=0.05)
check("正常选最快可行 (20ms)", d["pick"], 20)
check("正常非 infeasible", d["infeasible"], False)
# 绝对不可行: 含暂停均超 eps_abs → infeasible。
pm_inf = {-1: 0.25, 20: 0.30, 10: 0.50, 5: 0.80, 0: 0.99}
d = pr.dual_constraint_decision(pm_inf, tps, eps_abs=0.10, eps_inc=0.05)
check("绝对不可行 pick=None", d["pick"], None)
check("绝对不可行 infeasible=True", d["infeasible"], True)
# 增量超预算: 20ms 绝对可行 (0.06<=0.10) 但增量 0.06-0.0=0.06>0.05;
# 暂停 dP=0 恒可行 → 选暂停 (reason=ok, 非 infeasible)。
pm_inc = {-1: 0.0, 20: 0.06, 10: 0.08, 5: 0.09, 0: 0.99}
d = pr.dual_constraint_decision(pm_inc, tps, eps_abs=0.10, eps_inc=0.05)
check("增量超预算降级暂停", d["pick"], -1)
check("增量超预算非 infeasible (绝对仍可行)", d["infeasible"], False)
check("增量超预算 reason=ok (暂停可行)", d["reason"], "ok")
# 增量预算放宽: 20ms 唯一非暂停可行 (10ms 绝对超) → 选 20ms。
pm_inc2 = {-1: 0.0, 20: 0.06, 10: 0.12, 5: 0.30, 0: 0.99}
d = pr.dual_constraint_decision(pm_inc2, tps, eps_abs=0.10, eps_inc=0.10)
check("增量预算放宽选 20ms", d["pick"], 20)
# 真正的 incremental_budget_exceeded 分支: pmap 不含暂停, 绝对可行
# 但全部增量超预算 → 降级暂停 + 显式 reason。
pm_nopause = {20: 0.06, 10: 0.08}
d = pr.dual_constraint_decision(pm_nopause, tps, eps_abs=0.10, eps_inc=0.05)
check("无暂停且增量超预算降级暂停", d["pick"], -1)
check("无暂停增量超预算 reason", d["reason"].startswith("incremental_budget"), True)

print("== P2/P3 接口 smoke ==")
p2 = pr.P2EmpiricalConditional().fit(samples)
p2v = p2.predict(cool, entry, 60, branch="cooling", gear=-1)
check("P2 概率在 [0,1]", 0.0 <= p2v <= 1.0, True)
p3 = pr.P3FirstCrossing().fit(samples)
p3v = p3.predict(cool, entry, 60, branch="cooling")
check("P3 概率在 [0,1]", 0.0 <= p3v <= 1.0, True)

if FAILS:
    print(f"\n回归 FAIL: {FAILS}")
    sys.exit(1)
print("\nperf_risk 回归全部 PASS")