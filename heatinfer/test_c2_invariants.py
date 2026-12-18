#!/usr/bin/env python3
"""C2 Phase 0 统一验收门控 (最终攻关计划 §四 Phase 0 验收)。

不变量:
  I1 接口一致: estimate(a,H)=estimate_sequence([(a,H)],H), 硬+连续门控,
     多挡位/多 horizon/多 dt (compare_actions/暂停反事实/恢复同底层演化)。
  I2 前缀因果: 相同动作前缀在分叉前预测逐位一致 (未来动作不泄漏)。
  I3 概率单调: F(h) 任意 h 不减 (含第七轮反例 44->45 / 64->65)。
  I4 暂停对暂停增量损失为零 (incremental_debt=0, dP=0)。
  I5 无未来观测泄漏: 因果梯度 grad[0]=0; 热状态 ZOH 只用历史;
     P1/P2 逐时刻风险前缀一致。
  I6 数据有效性: incomplete/执行失败硬排除; 无执行记录标探索性。
用法: python3 test_c2_invariants.py [dir]   (退出码 0=全过)
"""
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
sys.path.insert(0, TARGET)
import perf_headroom as ph  # noqa: E402
import perf_risk as pr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402

FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


RESULTS = os.path.join(TARGET, "..", "results")
FULL = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
DP = json.load(open(os.path.join(RESULTS, "dual_params.json")))
GW = {g["sleep_ms"]: float(g["equivalent_W"])
      for g in json.load(open(os.path.join(RESULTS, "pace_v3_gears_npu_gears.json")))["gears"]}
from scheduler import Scheduler  # noqa: E402
SCH = Scheduler(DP, 41.5)
THETA = SCH.theta
S0 = (60.0, 55.0, 40.8)

print("== I1 接口一致 (硬+连续门控) ==")
for mode, tau in (("hard", 0.0), ("continuous", 60.0)):
    p = copy.deepcopy(FULL)
    p["models"]["quiet"]["sensor_dyn"]["state_tau_s"] = tau
    e = ph.CpuPerformanceCeilingPredictor(p)
    n_ok = 0
    for ms in (0, 5, 10, 20, 40, 80, -1):
        w = GW.get(ms, 0.0) if ms != -1 else 0.0
        for H in (15.0, 45.0, 60.0):
            for dt in (1.0, 2.0):
                m1 = e.estimate(SCH, S0, 2., 1., w, THETA, horizon=H,
                                dt=dt, init_cap=58.72)
                m2 = e.estimate_sequence(SCH, S0, 2., 1., THETA, [(ms, H)],
                                         horizon=H, dt=dt, init_cap=58.72,
                                         gear_w=GW)
                same = (np.allclose(m1["cap_path"], m2["cap_path"], atol=1e-9)
                        and np.allclose(m1["sensor_path"], m2["sensor_path"],
                                        atol=1e-9)
                        and abs(m1["throttle_probability"]
                                - m2["throttle_probability"]) <= 1e-9
                        and m1["time_to_throttle"] == m2["time_to_throttle"]
                        and abs(m1["incremental_debt"]
                                - m2["incremental_debt"]) <= 1e-9)
                n_ok += int(same)
    check(f"I1 {mode} 7挡×3H×2dt 全一致 (42 组)", n_ok, 42)
# power_elapsed_s/dyn_state_init 透传一致。
ec = ph.CpuPerformanceCeilingPredictor(
    dict(FULL, models=dict(FULL["models"], quiet=dict(
        FULL["models"]["quiet"], sensor_dyn=dict(
            FULL["models"]["quiet"]["sensor_dyn"], state_tau_s=60.0)))))
m1 = ec.estimate(SCH, S0, 2., 1., GW[0], THETA, horizon=60., init_cap=58.72,
                 power_elapsed_s=30.0, dyn_state_init=0.4)
m2 = ec.estimate_sequence(SCH, S0, 2., 1., THETA, [(0, 60)], horizon=60.,
                          init_cap=58.72, gear_w=GW, power_elapsed_s=30.0,
                          dyn_state_init=0.4)
check("I1 连续模式 elapsed/z0 透传一致",
      np.allclose(m1["sensor_path"], m2["sensor_path"], atol=1e-9), True)

print("== I2 前缀因果 (分叉前预测一致) ==")
e = ph.CpuPerformanceCeilingPredictor(FULL)
ma = e.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 20), (-1, 40)],
                         horizon=60., init_cap=58.72, gear_w=GW)
mb = e.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 20), (0, 40)],
                         horizon=60., init_cap=58.72, gear_w=GW)
check("I2 分叉前 cap 前缀一致 (20s)",
      np.allclose(ma["cap_path"][:21], mb["cap_path"][:21], atol=1e-9), True)
check("I2 分叉前 sensor 前缀一致 (20s)",
      np.allclose(ma["sensor_path"][:21], mb["sensor_path"][:21], atol=1e-9),
      True)
check("I2 分叉前功率轨迹一致",
      np.allclose(ma["power_timeline_W"][:20], mb["power_timeline_W"][:20]),
      True)

print("== I3 概率单调 (含第七轮反例窗口) ==")
for ms in (0, 10, 80):
    acts = [(ms, 16), (-1, 120)] if ms == 10 else [(ms, 120)]
    m = e.estimate_sequence(SCH, S0, 1., 0.5, THETA, acts, horizon=70.,
                            init_cap=58.72, gear_w=GW)
    s = np.asarray(m["sensor_path"])
    entry = 41.11
    p0 = pr.P0GlobalGaussian(FULL.get("peak_residual_std_C") or {})
    ps = [p0.predict(s[:h + 1], entry, h) for h in range(1, 71)]
    check(f"I3 P0 F(h) 单调 gear={ms}",
          all(ps[i] <= ps[i + 1] + 1e-9 for i in range(len(ps) - 1)), True)
# 反例 A/B 场景 (test_perf_risk 同口径): 分支翻转处 F 不回落。
mA = e.estimate_sequence(SCH, (50.6, 45.6, 40.6), 1., 0.5, THETA,
                         [(10, 16), (-1, 120)], horizon=70.,
                         init_cap=58.72, gear_w=GW)
sA = np.asarray(mA["sensor_path"])
check("I3 反例 A 分支翻转存在 (44heating/45steady)",
      (pr.branch_of(sA[:45]), pr.branch_of(sA[:46])), ("heating", "steady"))
mB = e.estimate_sequence(SCH, (40.0, 35.0, 38.0), 0., 0., THETA,
                         [(80, 120)], horizon=70., init_cap=58.72, gear_w=GW)
sB = np.asarray(mB["sensor_path"])
check("I3 反例 B 分支翻转存在 (64cooling/65steady)",
      (pr.branch_of(sB[:65]), pr.branch_of(sB[:66])), ("cooling", "steady"))

print("== I4 暂停对暂停增量为零 ==")
mp = e.estimate_sequence(SCH, S0, 2., 1., THETA, [(-1, 60)], horizon=60.,
                         init_cap=58.72, gear_w=GW)
check("I4 暂停 incremental_debt=0", abs(mp["incremental_debt"]) <= 1e-12, True)
d = pr.dual_constraint_decision({-1: 0.07}, {-1: 0.0}, eps_abs=0.10,
                                eps_inc=0.05)
check("I4 暂停 dP=0", d["incremental"][-1], 0.0)
check("I4 暂停可行 (reason=ok)", d["reason"], "ok")

print("== I5 无未来观测泄漏 ==")
t2 = np.linspace(40.0, 41.0, 11)
g = e._causal_gradient(t2, 1.0)
check("I5 因果梯度 grad[0]=0", float(g[0]), 0.0)
check("I5 因果梯度后向差分", abs(float(g[5]) - 0.1) < 1e-9, True)
# 热状态 ZOH: 未来温度改变不影响当前初态。
d_fake = {"uptime": np.arange(100.0),
          "quiet_zoh": np.concatenate([np.full(50, 40.5), np.full(50, 42.0)]),
          "quiet": np.concatenate([np.full(50, 40.5), np.full(50, 42.0)]),
          "cpuss_max_zoh": np.full(100, 50.0),
          "skin_zoh": np.full(100, 41.0),
          "cap_pct": np.full(100, 58.72)}
mask = np.ones(100, dtype=bool)
st1 = vpm.thermal_state_at(d_fake, mask, 40)
d_fake["quiet_zoh"][60:] = 99.0  # 篡改未来
st2 = vpm.thermal_state_at(d_fake, mask, 40)
check("I5 热状态不受未来观测影响", st1, st2)
# P1 逐时刻风险前缀一致 (窗口延伸不重算历史)。
sigma = FULL.get("peak_residual_std_C") or {"5": 0.04, "15": 0.14,
                                            "30": 0.26, "60": 0.70}
fs = []
for b in pr.BRANCHES:
    for h in (15, 30, 60):
        base = list(np.linspace(40.0, 40.5, h + 1))
        for i in range(6):
            fs.append({"branch": b, "gear": -1, "entry": 41.11,
                       "sensor": base,
                       "meas": list(np.array(base) - 0.2 + (i - 2.5) * 0.1),
                       "y": 0, "h": h})
p1 = pr.P1BranchGaussian(sigma).fit(fs)
pf = p1.per_step(sA, 41.11, 70)
pt = p1.per_step(sA[:45], 41.11, 44)
check("I5 P1 前缀逐位一致", np.allclose(pf[:44], pt, atol=1e-12), True)

print("== I6 数据有效性 ==")
base_meta = {"name": "synthetic", "params": {"act_s": 60},
             "phases": [{"name": "act_10", "start": 0.0, "end": 60.0}]}
q = vpm.trial_quality(dict(base_meta, trial_status="incomplete"))
check("I6 incomplete 硬排除", q["valid"], False)
q = vpm.trial_quality(dict(base_meta, execution={"exited_early": True}))
check("I6 exited_early 硬排除", q["valid"], False)
q = vpm.trial_quality(dict(base_meta, execution={"completed_decode_tokens": 0}))
check("I6 zero_tokens 硬排除", q["valid"], False)
q = vpm.trial_quality(dict(base_meta, execution={"rpc_errors": 2}))
check("I6 rpc_errors 硬排除", q["valid"], False)
q = vpm.trial_quality(dict(base_meta, execution={
    "completed_decode_tokens": 100, "returncode": 0, "exited_early": False,
    "rpc_errors": 0, "signed_htp_runs": 3}))
check("I6 完整执行记录有效", q["valid"], True)
check("I6 有执行记录非探索性", q["exploratory_only"], False)
q = vpm.trial_quality(dict(base_meta, execution={
    "completed_decode_tokens": 1912, "returncode": 75, "exited_early": False,
    "rpc_errors": 0, "signed_htp_runs": 9}))
check("I6 合作停载 rc75 有效 (h2 回归)", q["valid"], True)
check("I6 rc75 软标注审计", "cooperative_stop_rc75" in q["flags"], True)
q = vpm.trial_quality(dict(base_meta, execution={
    "completed_decode_tokens": 100, "returncode": 1, "exited_early": False,
    "rpc_errors": 0, "signed_htp_runs": 3}))
check("I6 非预期退出码硬排除", q["valid"], False)
q = vpm.trial_quality(base_meta)
check("I6 无执行记录标探索性", q["exploratory_only"], True)
check("I6 无执行记录仍可用 (开发)", q["valid"], True)
short = dict(base_meta, phases=[{"name": "act_10", "start": 0.0, "end": 30.0}])
q = vpm.trial_quality(short)
check("I6 时长<80%标称硬排除", q["valid"], False)

print("== I7 开发集白名单 (h2 泄漏回归) ==")
import fnmatch  # noqa: E402
check("I7 白名单不匹配 h2 轨迹",
      any(fnmatch.fnmatch("perf_traj_T1_h2_phases.json", p)
          for p in vpm.DEV_TRAJ_PATTERNS), False)
check("I7 白名单匹配 h1/v2",
      all(any(fnmatch.fnmatch(f, p) for p in vpm.DEV_TRAJ_PATTERNS)
          for f in ("perf_traj_T1_h1_phases.json",
                    "perf_traj_T3_v2_phases.json")), True)

print("== I8 轨迹执行记录搜索语义 (h2-A 回归) ==")
# paced 轨迹执行记录在 heat 段 (加热即推理), 不得误标探索性。
q = vpm.trial_quality(dict(base_meta, kind="paced", phases=[
    {"name": "heat", "start": 0.0, "end": 600.0, "execution": {
        "completed_decode_tokens": 18881, "returncode": 75,
        "exited_early": False, "rpc_errors": 0, "signed_htp_runs": 80}},
    {"name": "cool", "start": 600.0, "end": 900.0}]))
check("I8 heat 段执行记录被识别", q["exploratory_only"], False)
check("I8 heat 段 rc75 软标注", "cooperative_stop_rc75" in q["flags"], True)
# gear_switch 多段: 首段 g0 无记录, 后续段有 → 不得误标探索性。
q = vpm.trial_quality(dict(base_meta, kind="gear_switch", phases=[
    {"name": "act_0_g0", "start": 0.0, "end": 60.0},
    {"name": "act_1_g10", "start": 60.0, "end": 120.0, "execution": {
        "completed_decode_tokens": 1912, "returncode": 75,
        "exited_early": False, "rpc_errors": 0, "signed_htp_runs": 9}}]))
check("I8 多段后续执行记录被识别", q["exploratory_only"], False)
# 任一段执行失败 → 整体无效。
q = vpm.trial_quality(dict(base_meta, kind="gear_switch", phases=[
    {"name": "act_0_g10", "start": 0.0, "end": 60.0, "execution": {
        "completed_decode_tokens": 100, "returncode": 75,
        "exited_early": False, "rpc_errors": 0, "signed_htp_runs": 3}},
    {"name": "act_1_g20", "start": 60.0, "end": 120.0, "execution": {
        "completed_decode_tokens": 100, "returncode": 1,
        "exited_early": False, "rpc_errors": 0, "signed_htp_runs": 3}}]))
check("I8 任一段执行失败整体无效", q["valid"], False)
# 非推理轨迹 (npu_max/alternating/cpu_load) 无记录属采集设计。
for kind in ("npu_max", "alternating", "cpu_load"):
    q = vpm.trial_quality(dict(base_meta, kind=kind))
    check(f"I8 {kind} 非推理轨迹不标探索性", q["exploratory_only"], False)
    check(f"I8 {kind} 设计性标注", "non_inference_trajectory" in q["flags"], True)

print("== I9 evaluate_actions debt/recovery 同源口径 (C2 收尾 P1) ==")
import perf_residual as pres  # noqa: E402
PRED = ph.CpuPerformanceCeilingPredictor(FULL)
RP = json.load(open(os.path.join(RESULTS, "perf_residual_params.json")))
RM = pres.load_model(RP["model"])
ST = (44.0, 42.0, 41.0)
HIST0 = {k: 0.0 for k in ("slope10", "slope30", "slope60",
                          "pmean10", "pmean30", "pmean60", "heat60",
                          "t_since_stop", "z30", "z60", "z120")}
KW = dict(horizon=60, init_cap=58.72, gear_w=GW, power_elapsed_s=0.0)
r_no = PRED.evaluate_actions(SCH, ST, None, (1.0, 0.5), [10, 20, -1],
                             resid_model=None, **KW)
r_m3 = PRED.evaluate_actions(SCH, ST, HIST0, (1.0, 0.5), [10, 20, -1],
                             resid_model=RM, **KW)
m20 = PRED.estimate_sequence(SCH, ST, 1.0, 0.5, THETA, [(20, 60.0)],
                             horizon=60, dt=1.0, init_cap=58.72, gear_w=GW,
                             power_elapsed_s=0.0)
check("I9 无校正 debt 与 estimate_sequence 逐位一致",
      r_no["per_candidate"][20]["incremental_debt"], m20["incremental_debt"])
check("I9 无校正 recovery 逐位一致",
      r_no["per_candidate"][20]["recovery_time"], m20["recovery_time"])
# M3 debt 与返回 cap_path 同源: 用校正暂停 cap 路径独立重算。
cap_pause = np.asarray(r_m3["per_candidate"][-1]["cap_path"])
cap20 = np.asarray(r_m3["per_candidate"][20]["cap_path"])
inc = np.where(cap_pause > 0, np.maximum(cap_pause - cap20, 0.0) / cap_pause, 0.0)
debt_expect = float(np.trapezoid(inc, x=np.arange(61.0)))
check("I9 M3 debt 与 cap_path 同源",
      abs(r_m3["per_candidate"][20]["incremental_debt"] - debt_expect) < 1e-9,
      True)
check("I9 M3 暂停对暂停增量恒零",
      abs(r_m3["per_candidate"][-1]["incremental_debt"]) < 1e-12, True)
check("I9 M3 顶层 debt 与选挡候选一致",
      r_m3["incremental_debt"],
      r_m3["per_candidate"][r_m3["action"]]["incremental_debt"]
      if r_m3["action"] is not None else r_m3["per_candidate"][-1]["incremental_debt"])

if FAILS:
    print(f"\nC2 不变量 FAIL: {FAILS}")
    sys.exit(1)
print("\nC2 Phase 0 不变量全部 PASS")