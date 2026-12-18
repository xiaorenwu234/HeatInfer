#!/usr/bin/env python3
"""C2 风险模型验收测试 (最终攻关计划 §七 概率模型验收 + Phase 0)。

在 test_perf_risk.py 单元回归之上追加随机化压力不变量:
  R1 任意路径 (升温/冷却/先升后冷/阶跃切换) × P0/P1/P2:
     概率 ∈ [0,1]; F(h) 单调违反次数为零; 前缀逐位一致。
  R2 P1 小样本分支回退全局 (mu=0, sigma=全局插值)。
  R3 双约束: 暂停缺失标 unknown; 绝对不可行 infeasible;
     阈值用原始概率 (0.1000001 > 0.10)。
  R4 P2 经验分布节点线性混合连续 (无最近邻跳变)。
用法: python3 test_c2_risk.py [dir]   (退出码 0=全过)
"""
import os
import subprocess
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


print("== 继承 test_perf_risk.py 单元回归 ==")
r = subprocess.run([sys.executable, os.path.join(TARGET, "test_perf_risk.py"),
                    TARGET], capture_output=True, text=True)
tail = r.stdout.strip().splitlines()[-1] if r.stdout else ""
check("test_perf_risk 全 PASS", r.returncode, 0)
print(f"  ({tail})")

print("== R1 随机路径压力 (单调/范围/前缀) ==")
rng = np.random.default_rng(20261218)
sigma = {"5": 0.0433, "15": 0.1368, "30": 0.2647, "60": 0.7002}
# 拟合样本: 三分支 × 三 horizon, 偏置/方差各异。
fs = []
for b, mu, sd in (("heating", -0.4, 0.35), ("cooling", -0.05, 0.06),
                  ("steady", -0.15, 0.15)):
    for h in (15, 30, 60):
        base = np.linspace(40.0, 40.4, h + 1)
        for i in range(8):
            fs.append({"branch": b, "gear": int(rng.choice([0, 10, -1])),
                       "entry": 41.11, "sensor": base.tolist(),
                       "meas": (base + mu + rng.normal(0, sd, h + 1)).tolist(),
                       "y": 0, "h": h})
p0 = pr.P0GlobalGaussian(sigma)
p1 = pr.P1BranchGaussian(sigma).fit(fs)
p2 = pr.P2EmpiricalConditional().fit(fs)
n_viol = n_range = n_prefix = 0
H = 70
for trial in range(60):
    kind = trial % 4
    t = np.arange(H + 1, dtype=float)
    if kind == 0:      # 升温
        s = 40.0 + 0.03 * t + rng.normal(0, 0.01, H + 1)
    elif kind == 1:    # 冷却
        s = 41.0 - 0.02 * t + rng.normal(0, 0.01, H + 1)
    elif kind == 2:    # 先升后冷 (16s 切换)
        s = 40.5 + 0.04 * np.minimum(t, 16) - 0.02 * np.maximum(t - 16, 0) \
            + rng.normal(0, 0.01, H + 1)
    else:              # 阶跃切换 (30s 功率变化)
        s = 40.3 + 0.01 * t + 0.3 * (t > 30) + rng.normal(0, 0.01, H + 1)
    entry = float(rng.uniform(40.0, 41.5))
    gear = int(rng.choice([0, 10, 80, -1]))
    for model in (p0, p1, p2):
        kw = {"gear": gear} if model is not p0 else {}
        ps = [model.predict(s[:h + 1], entry, h, **kw) for h in range(1, H + 1)]
        n_range += int(any((p < -1e-12) or (p > 1 + 1e-12) for p in ps))
        n_viol += int(any(ps[i] > ps[i + 1] + 1e-9 for i in range(len(ps) - 1)))
        if hasattr(model, "per_step"):
            full = model.per_step(s, entry, H, **kw)
            trunc = model.per_step(s[:45], entry, 44, **kw)
            n_prefix += int(not np.allclose(full[:44], trunc, atol=1e-12))
check("R1 概率范围违反=0 (180 路径×模型)", n_range, 0)
check("R1 单调违反=0", n_viol, 0)
check("R1 前缀不一致=0 (P1/P2)", n_prefix, 0)

print("== R2 小样本回退全局 ==")
p1s = pr.P1BranchGaussian(sigma, min_n=5).fit(
    [s for s in fs if s["branch"] == "heating"])
mu, sig = p1s._mu_sigma("cooling", 30)
check("R2 无样本分支 mu=0", mu, 0.0)
check("R2 无样本分支 sigma=全局插值", abs(sig - 0.2647) < 1e-9, True)

print("== R3 双约束边界 ==")
tps = {-1: 0.0, 20: 23.9, 10: 31.87, 0: 59.75}
d = pr.dual_constraint_decision({20: 0.05}, tps)
check("R3 缺暂停 pause_risk=unknown", d["pause_risk"], "unknown")
check("R3 缺暂停增量 None", d["incremental"][20], None)
d = pr.dual_constraint_decision({-1: 0.2, 20: 0.3}, tps)
check("R3 绝对不可行 infeasible", d["infeasible"], True)
d = pr.dual_constraint_decision({-1: 0.0, 20: 0.1000001}, tps, eps_abs=0.10)
check("R3 原始概率超阈 (非 round 值)", d["pick"], -1)

print("== R4 P2 分布节点混合连续 ==")
# exceedance 概率随 k 在节点间线性变化 (无最近邻平台跳变)。
s = np.linspace(40.0, 40.5, 71)
thr = 41.11 - s[45]
e44 = p2._exceedance("heating", 1, 44, thr)
e45 = p2._exceedance("heating", 1, 45, thr)
e46 = p2._exceedance("heating", 1, 46, thr)
check("R4 P2 节点中点连续 (45 在 44/46 间)",
      e45 is not None and abs(e45 - (e44 + e46) / 2) < 1e-9, True)

print("== R5 P2 轨迹采样向量化等价 (Phase 6 延迟优化回归) ==")
_lv = [{"cap_pct": 100.0, "entry_C": None, "exit_C": None},
       {"cap_pct": 98.26, "entry_C": 34.17, "exit_C": None},
       {"cap_pct": 69.77, "entry_C": 34.46, "exit_C": None},
       {"cap_pct": 63.95, "entry_C": 36.13, "exit_C": None},
       {"cap_pct": 58.72, "entry_C": 38.14, "exit_C": 37.99},
       {"cap_pct": 51.74, "entry_C": 41.11, "exit_C": 41.0},
       {"cap_pct": 44.77, "entry_C": 46.07, "exit_C": 45.98}]
_p2t = pr.P2TrajectorySampling(_lv, n_samples=64, seed=7)
_rng = np.random.default_rng(3)
_fsamples = []
for b in ("heating", "cooling"):
    for g in (0, 10, -1):
        for j in range(12):
            H = 60 if j % 3 else 45  # 混合长度 (hist 短窗)
            r = np.concatenate([[0.0], np.cumsum(_rng.normal(0, 0.02, H))])
            _fsamples.append({"traj": f"t{j}", "branch": b, "gear": g,
                              "tq": 40.5 + 0.1 * (j % 5), "r": r.tolist()})
_p2t.fit(_fsamples)
_paths = {"heat": np.linspace(40.0, 42.5, 61),
         "cool": np.linspace(41.5, 39.0, 61),
         "flat": np.full(61, 40.8),
         "step": np.concatenate([np.full(30, 40.5), np.linspace(40.5, 43.0, 31)])}
_neq = 0
for pname, sp in _paths.items():
    for cap in (100.0, 58.72, 51.74, None):
        for g in (0, 10, -1):
            for b in ("heating", "cooling", None):
                ta = _p2t.sample_tau(sp, cap, branch=b, gear=g, tq=40.7)
                tb = _p2t.sample_tau_fast(sp, cap, branch=b, gear=g, tq=40.7)
                if ta is None or tb is None:
                    _neq += int(ta is not tb)
                elif not np.array_equal(ta, tb):
                    _neq += 1
check("R5 fast 与逐条循环 τ 逐位等价 (48 组合)", _neq, 0)

if FAILS:
    print(f"\nC2 风险验收 FAIL: {FAILS}")
    sys.exit(1)
print("\nC2 风险模型验收全部 PASS")