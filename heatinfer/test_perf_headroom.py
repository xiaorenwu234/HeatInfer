#!/usr/bin/env python3
"""perf_headroom 状态机回归测试 (计划 §B)。

复现评审表 (skin 域): 44.74→63.95, 44.76→58.72, 45.0→58.72, 48.47→51.74;
冷却不跳档: cap 44.77→51.74→58.72→63.95 逐级恢复; 未辨识 exit 对称 fallback
不用全局均值; exit<=entry 不变量; 方向门控防同拍振荡; reset(cap_pct) 在线 re-sync。

第二轮评审 (b963471) bug 复现项: 限频概率用初始档 (§4); init_cap 首点不被
覆盖 (§10); dt 网格 floor 不外溢 (§10); selected_model=Step 接通 (§10);
按 horizon 取峰值残差 sigma (§5); estimate_sequence 叠加与评审 §8 表吻合;
R(a) 动作后暂停恢复 (§9)。

用法: python3 test_perf_headroom.py            # 测主仓 heatinfer/perf_headroom.py
      python3 test_perf_headroom.py <dir>      # 测指定目录 (如 HeatInferCore/heatinfer)
退出码 0 = 全部通过。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
sys.path.insert(0, TARGET)
import perf_headroom as ph  # noqa: E402

# 参数随被测目录 (主仓或 Core 各自的 results/), 同步后应逐位一致。
PARAMS = ph.load_params(os.path.join(TARGET, "..", "results", "perf_headroom_params.json"))
# 评审锚点固定在评审时 4 档结构: 后续标定可能发现新 OPP 档 (如低挡冷启动
# 69.77%, entry/exit 未辨识), 档位结构漂移不应破坏历史复现锚点;
# 新档行为由真机独立轨迹验证覆盖。剔除未辨识 entry 的顶档作锚点口径。
def _anchor_levels(lv):
    top = lv[0]
    return lv[1:] if top.get("entry_C") is None and top["cap_pct"] > 66 else lv
PARAMS = dict(PARAMS)
PARAMS["levels"] = _anchor_levels(PARAMS["levels"])
PARAMS["models"] = {s: dict(m, levels=_anchor_levels(m["levels"]))
                    for s, m in PARAMS["models"].items()}
SKIN = PARAMS["models"]["skin"]["levels"]
QUIET = PARAMS["models"]["quiet"]["levels"]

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


print("== 评审表 (skin 域, 升温) ==")
h = ph.ThermalHysteresis(SKIN).reset(sensor_T=30.0)
check("skin 44.74 → 63.95", h.step(44.74), 63.95)
check("skin 44.76 → 58.72 (进入 L1)", h.step(44.76), 58.72)
check("skin 45.0 → 58.72 (不立即退出)", h.step(45.0), 58.72)
check("skin 48.47 → 51.74 (进入 L2)", h.step(48.47), 51.74)

print("== 冷却不跳档 (skin 域, 逐级恢复) ==")
h = ph.ThermalHysteresis(SKIN).reset(sensor_T=30.0)
h.step(54.0)
check("skin 54 → 44.77 (最深档)", h.current_cap(), 44.77)
check("cool 47.7 → 51.74 (单步)", h.step(47.7), 51.74)
check("cool 42.9 → 58.72 (单步)", h.step(42.9), 58.72)
check("cool 40.0 → 63.95 (单步)", h.step(40.0), 63.95)
h2 = ph.ThermalHysteresis(SKIN).reset(sensor_T=30.0)
h2.step(54.0)
check("大温差单拍只升一档 (54→30)", h2.step(30.0), 51.74)

print("== 冷却不跳档 (quiet 域) ==")
q = ph.ThermalHysteresis(QUIET).reset(sensor_T=30.0)
q.step(47.0)
check("quiet 47 → 44.77", q.current_cap(), 44.77)
check("quiet cool 45.9 → 51.74", q.step(45.9), 51.74)
check("quiet cool 40.9 → 58.72", q.step(40.9), 58.72)
check("quiet cool 38.0 → 63.95", q.step(38.0), 63.95)

print("== 未辨识 exit / 不变量 / 方向门控 ==")
h = ph.ThermalHysteresis(SKIN)
check("uncertainty 列出 null exit 档", h.uncertainty(), [1])
for k in range(1, h.n):
    e, x = h._entry[k], h._exit_of(k)
    check(f"exit<=entry 档{k}", x <= e, True)
h.reset(sensor_T=30.0)
h.step(44.76)
check("进入 L1 后同拍保持 (无振荡)", h.step(44.76), 58.72)
check("uncertain 标记 (null exit 已触发)", h.uncertain, True)

print("== reset(cap_pct) 在线 re-sync ==")
h = ph.ThermalHysteresis(SKIN).reset(cap_pct=51.74)
check("re-sync 到 51.74 档", h.current_cap(), 51.74)
h.step(43.0)  # reset 后首拍方向未知按升温处理, 先建立方向基准
check("re-sync 后降温升一档", h.step(42.0), 58.72)

print("== StepCeiling 无迟滞基线 ==")
s = ph.StepCeiling(SKIN)
check("step 44.74 → 63.95", s.cap(44.74), 63.95)
check("step 44.76 → 58.72", s.cap(44.76), 58.72)
check("step 48.47 → 51.74", s.cap(48.47), 51.74)
check("step 53.92 → 44.77", s.cap(53.92), 44.77)

print("== 别名兼容 ==")
check("PerformanceLossEstimator 别名", ph.PerformanceLossEstimator is ph.CpuPerformanceCeilingPredictor, True)

# ---- 第二轮评审 bug 复现项 (需 scheduler + 双热容标定参数) ----
RESULTS = os.path.join(TARGET, "..", "results")
DP_PATH = os.path.join(RESULTS, "dual_params.json")
GEARS_PATH = os.path.join(RESULTS, "pace_v3_gears_npu_gears.json")
if os.path.exists(DP_PATH) and os.path.exists(GEARS_PATH):
    from scheduler import Scheduler  # noqa: E402
    with open(DP_PATH) as f:
        DP = json.load(f)
    with open(GEARS_PATH) as f:
        GW = {g["sleep_ms"]: g["equivalent_W"] for g in json.load(f)["gears"]}
    SCH = Scheduler(DP, 41.5)
    THETA = SCH.theta
    STATE = (60.0, 55.0, 40.8)
    EST = ph.CpuPerformanceCeilingPredictor(PARAMS)
    # 评审复现锚点基于无 lead 校正口径 (b963471 时的预测器), 固定 lead=0
    # 与 dyn 关闭, 保证锚点不随后续标定漂移; lead/dyn 行为另列专项断言。
    EST.sensor_lead_s = 0.0
    EST.dyn_gain = 0.0

    print("== §10 init_cap 首点不被覆盖 (quiet 41.2 > L2 entry 41.10) ==")
    h = ph.ThermalHysteresis(QUIET).reset(cap_pct=58.72, sensor_T=41.2)
    check("reset(cap,sensor) 首点保持实测档", h.current_cap(), 58.72)
    cap, meta = EST._evolve(np.array([41.2, 41.15]), init_cap=58.72)
    check("_evolve 首点保持 58.72", float(cap[0]), 58.72)
    m = EST.estimate(SCH, (60., 55., 41.2), 2., 1., 0.0, THETA,
                     horizon=15., init_cap=58.72)
    check("estimate 首点保持 58.72", m["cap_path"][0], 58.72)

    print("== §10 dt 网格 floor 对齐 (horizon=15, dt=2) ==")
    _, tg = EST._t2_path(SCH, STATE, 2., 1., 5.0, THETA, 15.0, 2.0)
    check("网格末点 <= horizon", float(tg[-1]) <= 15.0, True)
    check("网格末点 = 14", float(tg[-1]), 14.0)

    print("== §10 selected_model=Quiet-Step 接通 ==")
    p2 = dict(PARAMS)
    p2["selected_model"] = "Quiet-Step"
    e2 = ph.CpuPerformanceCeilingPredictor(p2)
    check("model_kind=step", e2.model_kind, "step")
    check("model_sensor=quiet", e2.model_sensor, "quiet")
    cap, _ = e2._evolve(np.array([40.0, 41.2, 41.0]), init_cap=58.72)
    check("step 无迟滞回落 (41.0→58.72)", float(cap[-1]), 58.72)

    print("== §4 限频概率用初始档 (评审复现场景) ==")
    # 固定 sigma=0.8961 (评审复现口径), 不受后续峰值残差标定影响。
    EST4 = ph.CpuPerformanceCeilingPredictor(PARAMS, residual_std=0.8961)
    EST4.peak_residual_std = {}
    EST4.sensor_lead_s = 0.0
    EST4.dyn_gain = 0.0
    probs, ttts = {}, {}
    for ms in (0, 5, 10, 80):
        mm = EST4.estimate(SCH, STATE, 2., 1., GW[ms], THETA,
                           horizon=15., init_cap=58.72)
        probs[ms] = mm["throttle_probability"]
        ttts[ms] = mm["time_to_throttle"]
    mp = EST4.estimate(SCH, STATE, 2., 1., 0.0, THETA, horizon=15., init_cap=58.72)
    probs["pause"] = mp["throttle_probability"]
    check("概率单调: 0ms>5ms>10ms>80ms>pause",
          probs[0] > probs[5] > probs[10] > probs[80] > probs["pause"], True)
    approx("0ms 概率≈64.2% (旧版≈0%)", probs[0] * 100, 64.2, tol=0.5)
    approx("5ms 概率≈54.7%", probs[5] * 100, 54.7, tol=0.5)
    approx("pause 概率≈38.8%", probs["pause"] * 100, 38.8, tol=0.5)
    check("0ms TTT=11s", ttts[0], 11.0)
    check("5ms TTT=13s", ttts[5], 13.0)
    check("10ms 无降频", ttts[10], None)

    print("== §5 按 horizon 取峰值残差 sigma ==")
    e3 = ph.CpuPerformanceCeilingPredictor(PARAMS)
    e3.set_peak_residual_std({"4": 0.3, "15": 0.5, "60": 0.9})
    check("sigma(15)=0.5", e3._sigma_for(15), 0.5)
    check("sigma(20) 就近=0.5", e3._sigma_for(20), 0.5)
    check("sigma(60)=0.9", e3._sigma_for(60), 0.9)
    e4 = ph.CpuPerformanceCeilingPredictor(PARAMS)
    e4.peak_residual_std = {}
    check("无峰值表回退全局 residual_std", e4._sigma_for(15), PARAMS["residual_std_C"])

    print("== §8 estimate_sequence 叠加 (4s 执行后暂停, 15s 峰温) ==")
    for ms, want in ((0, 41.102), (5, 41.004), (10, 40.944)):
        ms_seq = EST.estimate_sequence(SCH, STATE, 2., 1., THETA,
                                       [(ms, 4), (-1, 11)], horizon=15.,
                                       init_cap=58.72, gear_w=GW)
        approx(f"{ms}ms 4s后暂停峰温", max(ms_seq["sensor_path"]), want, tol=0.01)
    m5 = EST.estimate_sequence(SCH, STATE, 2., 1., THETA, [(5, 4), (-1, 11)],
                               horizon=15., init_cap=58.72, gear_w=GW)
    check("5ms 短突发不降频 (持续执行会)", m5["time_to_throttle"], None)
    check("action_end_s=15", m5["action_end_s"], 15.0)

    print("== §9 R(a) 动作后暂停恢复 ==")
    check("pause 动作 R(a)=0 (未离开初始档)", mp["recovery_time"], 0.0)
    check("recovery_target_cap=初始档", mp["recovery_target_cap"], 58.72)
    check("recovery_horizon_s 输出", mp["recovery_horizon_s"], 120.0)

    print("== quiet 超前 lead 校正 (端到端滞后修复) ==")
    el = ph.CpuPerformanceCeilingPredictor(PARAMS)
    el.sensor_lead_s = 4.0
    el.dyn_gain = 0.0
    t2 = np.linspace(40.0, 41.0, 11)  # 斜率 0.1°C/s
    s = el.sensor_from_t2(t2)
    approx("lead 校正中点 = T2 + 4*0.1", float(s[5]), 40.5 + 0.4, tol=1e-6)
    check("首点不越界 (梯度单边)", float(s[0]) >= 40.0, True)
    el0 = ph.CpuPerformanceCeilingPredictor(PARAMS)
    el0.sensor_lead_s = 0.0
    el0.dyn_gain = 0.0
    check("lead=0 恒等", float(el0.sensor_from_t2(t2)[5]), 40.5)
    # skin 模型不受 lead 影响 (映射已含静态斜率)
    ps = dict(PARAMS)
    ps["selected_model"] = "Skin-Hysteresis"
    es = ph.CpuPerformanceCeilingPredictor(ps)
    es.sensor_lead_s = 4.0
    es.dyn_gain = 0.0
    check("skin 域不施加 lead", float(es.sensor_from_t2(t2)[5]),
          float(es.t2_slope * 40.5 + es.t2_intercept))
    # lead 使升温预测提前越线 (端到端滞后修复方向)
    m0 = EST.estimate(SCH, STATE, 2., 1., GW[0], THETA, horizon=15., init_cap=58.72)
    ml = el.estimate(SCH, STATE, 2., 1., GW[0], THETA, horizon=15., init_cap=58.72)
    check("lead 后 TTT 不晚于无校正",
          (ml["time_to_throttle"] or 99) <= (m0["time_to_throttle"] or 99), True)

    print("== 快节点 sensor_dyn (长窗饱和修正 + 门控) ==")
    ed = ph.CpuPerformanceCeilingPredictor(PARAMS)
    if ed.dyn_gain > 0:
        t2r = np.linspace(40.0, 43.0, 61)  # 0.05°C/s 升温 60s
        cap_deep = np.full(61, 51.74)
        s_lead = ed.sensor_from_t2(t2r)
        s_dyn = ed._sensor_with_dyn(t2r, cap_deep)
        check("短窗 (k<=15) 保持 lead-only", np.allclose(s_dyn[:16], s_lead[:16]), True)
        check("长窗深档增益抑制升温 (k=60)", float(s_dyn[60]) < float(s_lead[60]), True)
        cap_full = np.full(61, 63.95)
        s_full = ed._sensor_with_dyn(t2r, cap_full)
        check("满速档抑制弱于深档", float(s_full[60]) > float(s_dyn[60]), True)
        # power_frac 缩放: 低功率入热下 quiet/T2 斜率比更小 (饱和更深),
        # g=b*cap*pf 更小 → 累积升温更少, 读数低于满功率 dyn 路径;
        # 两者都低于 lead-only (lead 外推过冲)。
        s_pf = ed._sensor_with_dyn(t2r, cap_deep, power_frac=0.5)
        check("power_frac=0.5 饱和抑制强于满功率", float(s_pf[60]) < float(s_dyn[60]), True)
        check("power_frac=0.5 仍低于 lead-only", float(s_pf[60]) < float(s_lead[60]), True)
        check("power_frac=1.0 与缺省一致",
              np.allclose(ed._sensor_with_dyn(t2r, cap_deep, power_frac=1.0), s_dyn), True)
        # 功率/时长门控: 低挡/短 on 段关闭, 缺省按持续满功率
        check("功率门控: 低挡关闭", ed._dyn_enabled(npu_w=2.0), False)
        if ed.dyn_calibrated_w > 0:
            w_gate = ed.dyn_power_frac * ed.dyn_calibrated_w
            check("功率门控阈值下沿关闭", ed._dyn_enabled(npu_w=w_gate * 0.99), False)
            check("功率门控阈值上沿启用", ed._dyn_enabled(npu_w=w_gate * 1.01), True)
        check("时长门控: 短 on 段关闭",
              ed._dyn_enabled(npu_w=12.58, power_elapsed_s=10.0), False)
        check("满功率+长时长启用",
              ed._dyn_enabled(npu_w=12.58, power_elapsed_s=120.0), True)
        check("缺省功率上下文按持续满功率", ed._dyn_enabled(), True)
        # 耦合演化初档锚定: 首点不被修正覆盖
        _, capc, _ = ed._sensor_cap_path(t2r, 58.72, npu_w=12.58,
                                         power_elapsed_s=120.0)
        check("耦合演化首点保持实测档", float(capc[0]), 58.72)
    else:
        print("  [SKIP] params 无 sensor_dyn (未标定)")
else:
    print("== 跳过 scheduler 相关复现项 (缺 dual_params/gears) ==")

if FAILS:
    print(f"\n回归 FAIL: {FAILS}")
    sys.exit(1)
print("\n回归表全部 PASS")