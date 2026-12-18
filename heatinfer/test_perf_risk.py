#!/usr/bin/env python3
"""perf_risk 条件概率 P0-P2 + 双约束决策回归 (C2 最终攻关 Phase 0)。

覆盖: 分支分类; 概率 F(h) 时间单调; P1 冷却分支偏置校正方向;
双约束决策 (绝对不可行 infeasible / 增量超预算降级暂停 / 正常选最快);
P0 与 perf_headroom 瞬时温度口径一致。
Phase 0.2 第七轮复审两反例: 10ms 执行 16s 后暂停 44s→45s;
80ms 持续 64s→65s — 前缀因果分支 + mu/sigma 线性插值。
Phase 0.3: 缺失暂停风险标 unknown 禁默认零; 阈值用原始概率。
用法: python3 test_perf_risk.py [dir]
"""
import json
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
# 缺失暂停风险 (Phase 0.3): 标 unknown 禁默认零, 增量不可评估,
# 仅按绝对约束选最快可行 (10ms TPS 31.87 > 20ms 23.9)。
pm_nopause = {20: 0.06, 10: 0.08}
d = pr.dual_constraint_decision(pm_nopause, tps, eps_abs=0.10, eps_inc=0.05)
check("缺失暂停风险选最快绝对可行 (10ms)", d["pick"], 10)
check("缺失暂停风险 pause_risk=unknown", d["pause_risk"], "unknown")
check("缺失暂停风险增量记 None", d["incremental"][20], None)
check("缺失暂停风险 reason=ok", d["reason"], "ok")
# 暂停风险显式 None 同样 unknown。
d = pr.dual_constraint_decision({-1: None, 20: 0.06}, tps,
                                eps_abs=0.10, eps_inc=0.05)
check("暂停 None 同样 unknown", d["pause_risk"], "unknown")
# 阈值判断用未四舍五入原始概率 (Phase 0.3): 0.1000001 > 0.10 不可行,
# 尽管 round(0.1000001,4)=0.1 展示值看似达标。
pm_raw = {-1: 0.0, 20: 0.1000001}
d = pr.dual_constraint_decision(pm_raw, tps, eps_abs=0.10, eps_inc=0.05)
check("原始概率超阈降级暂停 (非四舍五入值)", d["pick"], -1)
pm_raw2 = {-1: 0.0, 20: 0.10}
d = pr.dual_constraint_decision(pm_raw2, tps, eps_abs=0.10, eps_inc=0.10)
check("原始概率恰达标选 20ms", d["pick"], 20)

print("== P2/P3 接口 smoke ==")
p2 = pr.P2EmpiricalConditional().fit(samples)
p2v = p2.predict(cool, entry, 60, branch="cooling", gear=-1)
check("P2 概率在 [0,1]", 0.0 <= p2v <= 1.0, True)
p3 = pr.P3FirstCrossing().fit(samples)  # 已退出候选, 仅保留兼容
p3v = p3.predict(cool, entry, 60, branch="cooling")
check("P3 概率在 [0,1]", 0.0 <= p3v <= 1.0, True)

print("== Phase 0.2 第七轮复审两反例 (前缀因果 + 插值) ==")
# 拟合统计: 各分支 mu/sigma 随 h 变化 (heating mu 随 h 递减但仍高于
# steady), σ≈0.2 使临界风险敏感 — 旧整窗分类+最近邻会违反单调。
sigma_g = {"5": 0.0433, "15": 0.1368, "30": 0.2647, "60": 0.7002}
fit_samples = []
for b, off_fn in (("heating", lambda h: 0.3 - 0.01 * h),
                  ("cooling", lambda h: 0.1),
                  ("steady", lambda h: -0.2)):
    for h in (15, 30, 60):
        base = list(np.linspace(40.0, 40.5, h + 1))
        for i in range(6):
            jit = (i - 2.5) * 0.12  # 零均值抖动, sigma≈0.205
            fit_samples.append({"branch": b, "gear": -1, "entry": 41.11,
                                "sensor": base,
                                "meas": list(np.array(base) + off_fn(h) + jit),
                                "y": 0, "h": h})
p1x = pr.P1BranchGaussian(sigma_g).fit(fit_samples)
p2x = pr.P2EmpiricalConditional().fit(fit_samples)
# mu/sigma 线性插值: heating mu(45) = (mu30+mu60)/2 = -0.15
# (旧最近邻 tie 取 30 → 0.0, k=46 突跳到 60 侧 → -0.16)。
approx("P1 mu(45) 插值=-0.15 (旧最近邻跳变)",
       p1x._mu_sigma("heating", 45)[0], -0.15, tol=1e-6)
check("P1 mu(45->46) 连续 (跳变<0.05)",
      abs(p1x._mu_sigma("heating", 46)[0] - p1x._mu_sigma("heating", 45)[0]) < 0.05,
      True)

# 反例场景用正式预测器生成 sensor 路径 (与第七轮复审同口径)。
RESULTS = os.path.join(TARGET, "..", "results")
DP_PATH = os.path.join(RESULTS, "dual_params.json")
GEARS_PATH = os.path.join(RESULTS, "pace_v3_gears_npu_gears.json")
if os.path.exists(DP_PATH) and os.path.exists(GEARS_PATH):
    import perf_headroom as ph  # noqa: E402
    from scheduler import Scheduler  # noqa: E402
    FULL = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
    DP = json.load(open(DP_PATH))
    GW = {g["sleep_ms"]: float(g["equivalent_W"])
          for g in json.load(open(GEARS_PATH))["gears"]}
    SCH = Scheduler(DP, 41.5)
    EF = ph.CpuPerformanceCeilingPredictor(FULL)
    # 反例 A: 10ms 执行 16s 后暂停, 初态 (50.6,45.6,40.6) fg=(1,0.5):
    # 净斜率 44s=+0.00505 (heating) → 45s=+0.00492 (steady), 旧版窗口
    # 延伸重分类使 F(45)<F(44)。
    mA = EF.estimate_sequence(SCH, (50.6, 45.6, 40.6), 1., 0.5, SCH.theta,
                              [(10, 16), (-1, 120)], horizon=70.,
                              init_cap=58.72, gear_w=GW)
    sA = np.asarray(mA["sensor_path"])
    check("反例 A 分支翻转 44heating->45steady (旧版触发条件)",
          (pr.branch_of(sA[:45]), pr.branch_of(sA[:46])),
          ("heating", "steady"))
    fA = {h: p1x.predict(sA[:h + 1], 41.11, h) for h in range(1, 71)}
    check("反例 A F(44)<=F(45) (10ms 16s 后暂停)",
          fA[44] <= fA[45] + 1e-9, True)
    check("反例 A 风险非退化 (旧版会回落)", fA[44] > 1e-4, True)
    check("反例 A 全窗口 F(h) 单调", all(fA[h] <= fA[h + 1] + 1e-9
                                          for h in range(1, 70)), True)
    # 前缀一致: 截断窗口逐时刻风险 = 全窗口前缀 (窗口延伸不重算历史)。
    ps_full = p1x.per_step(sA, 41.11, 70)
    ps_trunc = p1x.per_step(sA[:45], 41.11, 44)
    check("反例 A P1 前缀逐位一致", np.allclose(ps_full[:44], ps_trunc,
                                                atol=1e-12), True)
    ps2_full = p2x.per_step(sA, 41.11, 70, gear=10)
    ps2_trunc = p2x.per_step(sA[:45], 41.11, 44, gear=10)
    check("反例 A P2 前缀逐位一致", np.allclose(ps2_full[:44], ps2_trunc,
                                                atol=1e-12), True)
    fA2 = {h: p2x.predict(sA[:h + 1], 41.11, h, gear=10) for h in range(1, 71)}
    check("反例 A P2 F(h) 单调", all(fA2[h] <= fA2[h + 1] + 1e-9
                                      for h in range(1, 70)), True)
    # 反例 B: 80ms 持续, 初态 (40,35,38) 无前台: 净斜率 64s=-0.00506
    # (cooling) → 65s=-0.00496 (steady); entry 取 37.7 使风险敏感。
    mB = EF.estimate_sequence(SCH, (40.0, 35.0, 38.0), 0., 0., SCH.theta,
                              [(80, 120)], horizon=70.,
                              init_cap=58.72, gear_w=GW)
    sB = np.asarray(mB["sensor_path"])
    check("反例 B 分支翻转 64cooling->65steady (旧版触发条件)",
          (pr.branch_of(sB[:65]), pr.branch_of(sB[:66])),
          ("cooling", "steady"))
    fB = {h: p1x.predict(sB[:h + 1], 37.7, h) for h in range(1, 71)}
    check("反例 B F(64)<=F(65) (80ms 持续)",
          fB[64] <= fB[65] + 1e-9, True)
    check("反例 B 全窗口 F(h) 单调", all(fB[h] <= fB[h + 1] + 1e-9
                                          for h in range(1, 70)), True)
    check("反例 B 风险非退化 (旧版会回落)", fB[64] > 0.05, True)
    # 暂停对暂停增量为零 (Phase 0 验收): 同路径同 entry 同模型。
    d_pp = pr.dual_constraint_decision({-1: fB[60]}, tps,
                                       eps_abs=0.10, eps_inc=0.05)
    check("暂停对暂停增量=0", d_pp["incremental"][-1], 0.0)
else:
    print("  [SKIP] 缺 dual_params/gears, 反例场景未执行")

if FAILS:
    print(f"\n回归 FAIL: {FAILS}")
    sys.exit(1)
print("\nperf_risk 回归全部 PASS")