#!/usr/bin/env python3
"""perf_headroom 状态机回归测试 (计划 §B)。

复现评审表 (skin 域): 44.74→63.95, 44.76→58.72, 45.0→58.72, 48.47→51.74;
冷却不跳档: cap 44.77→51.74→58.72→63.95 逐级恢复; 未辨识 exit 对称 fallback
不用全局均值; exit<=entry 不变量; 方向门控防同拍振荡; reset(cap_pct) 在线 re-sync。

第二轮评审 (b963471) bug 复现项: 限频概率用初始档 (§4); init_cap 首点不被
覆盖 (§10); dt 网格含末端点 (§10); selected_model=Step 接通 (§10);
按 horizon 取峰值残差 sigma (§5); estimate_sequence 叠加与评审 §8 表吻合;
R(a) 动作后暂停恢复 (§9)。

第三轮评审 (423b1de) bug 复现项 (完整正式参数, 不排除未辨识顶档):
未知 entry 不锁死状态机 (§4); 未知阈值≠零风险 (§4); estimate 与
estimate_sequence 恒定单动作逐位一致 (§5); 暂停序列不施加满功率
dyn (§5); lead 梯度 dt 不变性 (§6.1); 概率时间单调性 (§7)。

第四轮评审 (b4fe10f) P0 复现项:
C1 序列因果性: 等价动作序列 (默认补齐暂停 vs 显式暂停) 预测逐位一致;
   相同动作前缀在分叉前预测一致 (未来暂停不得改变此前时刻, §二);
C2 概率单调性: 任意 horizon (含非标定 22/23s) 与 dt 下 F(h) 不减 (§三);
C3 门控逐时间步: 交替序列 on 段按时长门控启用 dyn, 短 on/暂停后
   重新运行不启用 (取代旧窗级 w_min 全窗 lead-only 断言)。

第五轮评审 (db8fedf) P0/P1 复现项:
R1 单侧 timeline 不遗漏另一侧基础功率 (只传 pc_timeline 时 GPU 恒 pg);
R2 动作切换概率 dt 不变 + 单调 (原始 1s canonical 路径, 不再从 dt
   网格插值重建); R3 因果后向差分前缀一致 (grad[0]=0, 分叉边界点
   含入严格前缀, estimate 路径随 horizon 嵌套)。

用法: python3 test_perf_headroom.py            # 测主仓 heatinfer/perf_headroom.py
      python3 test_perf_headroom.py <dir>      # 测指定目录 (如 HeatInferCore/heatinfer)
退出码 0 = 全部通过。
"""
import json
import math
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
# 历史评审复现锚点冻结到评审时阈值快照 (与 _anchor_levels 同纪律):
# 后续重标定阈值会漂移 (如 skin entry 44.76→44.93), 评审表温度锚点
# (44.74/44.76/48.47/53.92) 与概率锚点 (64.2%/54.7%/38.8%) 须固定输入
# 才可复现; 当前参数行为由 C1-C4 与正式参数专项 (EF/FULL) 覆盖。
REVIEW_SKIN = [
    {"cap_pct": 63.95, "entry_C": None, "exit_C": None},
    {"cap_pct": 58.72, "entry_C": 44.76, "exit_C": None},
    {"cap_pct": 51.74, "entry_C": 48.47, "exit_C": 42.98},
    {"cap_pct": 44.77, "entry_C": 53.92, "exit_C": 47.77},
]
REVIEW_QUIET = [
    {"cap_pct": 63.95, "entry_C": None, "exit_C": None},
    {"cap_pct": 58.72, "entry_C": 38.13, "exit_C": None},
    {"cap_pct": 51.74, "entry_C": 41.10, "exit_C": 41.02},
    {"cap_pct": 44.77, "entry_C": 46.05, "exit_C": 46.01},
]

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


print("== 评审表 (skin 域, 升温; 冻结评审时阈值) ==")
h = ph.ThermalHysteresis(REVIEW_SKIN).reset(sensor_T=30.0)
check("skin 44.74 → 63.95", h.step(44.74), 63.95)
check("skin 44.76 → 58.72 (进入 L1)", h.step(44.76), 58.72)
check("skin 45.0 → 58.72 (不立即退出)", h.step(45.0), 58.72)
check("skin 48.47 → 51.74 (进入 L2)", h.step(48.47), 51.74)

print("== 冷却不跳档 (skin 域, 逐级恢复) ==")
h = ph.ThermalHysteresis(REVIEW_SKIN).reset(sensor_T=30.0)
h.step(54.0)
check("skin 54 → 44.77 (最深档)", h.current_cap(), 44.77)
check("cool 47.7 → 51.74 (单步)", h.step(47.7), 51.74)
check("cool 42.9 → 58.72 (单步)", h.step(42.9), 58.72)
check("cool 40.0 → 63.95 (单步)", h.step(40.0), 63.95)
h2 = ph.ThermalHysteresis(REVIEW_SKIN).reset(sensor_T=30.0)
h2.step(54.0)
check("大温差单拍只升一档 (54→30)", h2.step(30.0), 51.74)

print("== 冷却不跳档 (quiet 域) ==")
q = ph.ThermalHysteresis(REVIEW_QUIET).reset(sensor_T=30.0)
q.step(47.0)
check("quiet 47 → 44.77", q.current_cap(), 44.77)
check("quiet cool 45.9 → 51.74", q.step(45.9), 51.74)
check("quiet cool 40.9 → 58.72", q.step(40.9), 58.72)
check("quiet cool 38.0 → 63.95", q.step(38.0), 63.95)

print("== 未辨识 exit / 不变量 / 方向门控 ==")
h = ph.ThermalHysteresis(REVIEW_SKIN)
check("uncertainty 列出 null exit 档", h.uncertainty(), [1])
for k in range(1, h.n):
    e, x = h._entry[k], h._exit_of(k)
    check(f"exit<=entry 档{k}", x <= e, True)
h.reset(sensor_T=30.0)
h.step(44.76)
check("进入 L1 后同拍保持 (无振荡)", h.step(44.76), 58.72)
check("uncertain 标记 (null exit 已触发)", h.uncertain, True)

print("== reset(cap_pct) 在线 re-sync ==")
h = ph.ThermalHysteresis(REVIEW_SKIN).reset(cap_pct=51.74)
check("re-sync 到 51.74 档", h.current_cap(), 51.74)
h.step(43.0)  # reset 后首拍方向未知按升温处理, 先建立方向基准
check("re-sync 后降温升一档", h.step(42.0), 58.72)

print("== StepCeiling 无迟滞基线 ==")
s = ph.StepCeiling(REVIEW_SKIN)
check("step 44.74 → 63.95", s.cap(44.74), 63.95)
check("step 44.76 → 58.72", s.cap(44.76), 58.72)
check("step 48.47 → 51.74", s.cap(48.47), 51.74)
check("step 53.92 → 44.77", s.cap(53.92), 44.77)

print("== 别名兼容 ==")
check("PerformanceLossEstimator 别名", ph.PerformanceLossEstimator is ph.CpuPerformanceCeilingPredictor, True)

print("== 第四轮 C3 时间对齐字段语义 (评审 §四 反例) ==")
# 反例: 9.3s cap58.72 / 10.3s cap51.74, 旧版线性插值 10.0s 得 53.834%
# (假档位) 且用了 10.3s 未来观测。零阶保持后 10.0s=58.72 (最近已观测),
# 因果温度 quiet_zoh=41.0 (不用未来), 离线真值 quiet 插值=41.14。
from fit_perf_model import resample_traj  # noqa: E402
_ds = {"uptime": np.array([9.3, 10.3]),
       "cpu7_cap": np.array([58.72, 51.74]),
       "cpu7_hw": np.array([100.0, 100.0]),
       "cap_pct": np.array([58.72, 51.74]),
       "quiet": np.array([41.0, 41.2])}
_dr = resample_traj(_ds)
check("C3 网格 10.0s", float(_dr["uptime"][0]), 10.0)
check("C3 cap 零阶保持=58.72 (非假档 53.834)", float(_dr["cap_pct"][0]), 58.72)
check("C3 cpu7_cap 零阶保持", float(_dr["cpu7_cap"][0]), 58.72)
approx("C3 因果温度 quiet_zoh=41.0 (不泄漏未来)", float(_dr["quiet_zoh"][0]), 41.0)
approx("C3 离线真值 quiet 插值=41.14", float(_dr["quiet"][0]), 41.14, tol=1e-6)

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

    print("== §10 dt 网格含末端点 (horizon=15, dt=2) ==")
    _, tg = EST._t2_path(SCH, STATE, 2., 1., 5.0, THETA, 15.0, 2.0)
    check("网格末点 <= horizon", float(tg[-1]) <= 15.0, True)
    check("网格末点 = 15 (非整除保留真实末端)", float(tg[-1]), 15.0)
    check("网格不外溢 (16 不在网格)", 16.0 in tg.tolist(), False)

    print("== §10 selected_model=Quiet-Step 接通 ==")
    p2 = dict(PARAMS)
    p2["selected_model"] = "Quiet-Step"
    e2 = ph.CpuPerformanceCeilingPredictor(p2)
    check("model_kind=step", e2.model_kind, "step")
    check("model_sensor=quiet", e2.model_sensor, "quiet")
    cap, _ = e2._evolve(np.array([40.0, 41.2, 41.0]), init_cap=58.72)
    check("step 无迟滞回落 (41.0→58.72)", float(cap[-1]), 58.72)

    print("== §4 限频概率用初始档 (评审复现场景) ==")
    # 固定 sigma=0.8961 + 评审时 quiet 阈值快照 (复现口径), 不受后续
    # 峰值残差/阈值重标定影响。
    PARAMS4 = dict(PARAMS)
    PARAMS4["levels"] = REVIEW_QUIET
    PARAMS4["models"] = dict(PARAMS["models"])
    PARAMS4["models"]["quiet"] = dict(PARAMS["models"]["quiet"], levels=REVIEW_QUIET)
    EST4 = ph.CpuPerformanceCeilingPredictor(PARAMS4, residual_std=0.8961)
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
    # 第六轮: 最近邻改线性插值 (消除 45->46s 可行边界突变)。
    approx("sigma(20) 插值=0.5+0.4*5/45", e3._sigma_for(20),
           0.5 + 0.4 * 5.0 / 45.0, tol=1e-12)
    check("sigma(60)=0.9", e3._sigma_for(60), 0.9)
    check("sigma(2) 端点夹持=0.3", e3._sigma_for(2), 0.3)
    check("sigma(100) 端点夹持=0.9", e3._sigma_for(100), 0.9)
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

    # ---- 第三轮评审复现项: 完整正式参数 (含未辨识 entry/exit 顶档) ----
    FULL = ph.load_params(os.path.join(RESULTS, "perf_headroom_params.json"))
    FQUIET = FULL["models"]["quiet"]["levels"]
    EF = ph.CpuPerformanceCeilingPredictor(FULL)

    print("== §4 完整参数: 未知 entry 不锁死状态机 ==")
    hf = ph.ThermalHysteresis(FQUIET).reset(sensor_T=30.0)
    caps_f = [hf.step(x) for x in (37.0, 38.2, 41.5, 46.5, 49.0)]
    check("38.2°C 越过未知 entry 档到 58.72", caps_f[1], 58.72)
    check("41.5°C 降到 51.74", caps_f[2], 51.74)
    check("46.5°C 降到 44.77", caps_f[3], 44.77)
    check("49°C 保持最深档", caps_f[4], 44.77)
    check("被越过未知档记入不确定集", 1 in hf.uncertainty(), True)
    mf = EF.estimate(SCH, (60., 55., 40.8), 2., 1., GW[0], THETA,
                     horizon=15., init_cap=None)
    check("无 init_cap 全速 15s 会降档 (旧版锁死 69.77)",
          mf["min_cap"] < 69.0, True)
    check("无 init_cap 标记初始不确定", mf["init_uncertain"], True)
    mf2 = EF.estimate(SCH, (60., 55., 40.8), 2., 1., GW[0], THETA,
                      horizon=15., init_cap=69.77)
    check("init_cap=顶档 同样会降档", mf2["min_cap"] < 69.0, True)

    print("== §4 未知阈值≠零风险 ==")
    # cold1 冷启动标定后顶档 entry 已辨识 (100→98.26→69.77 全已知),
    # 本语义回归用合成未知档复现: 次高档 entry 置 None (模拟未辨识 OPP),
    # 验证越过未知档仍找更深已知阈值 + 风险非零 + 不确定标记。
    lv_unk = [dict(r) for r in FQUIET]
    lv_unk[1]["entry_C"] = None
    p_unk = dict(FULL)
    p_unk["levels"] = lv_unk
    p_unk["models"] = {s: dict(m, levels=lv_unk) if s == "quiet" else m
                       for s, m in FULL["models"].items()}
    EU = ph.CpuPerformanceCeilingPredictor(p_unk)
    top_idx = 0
    nxt, skipped = EU._next_entry(top_idx)
    check("顶档之下找到更深已知阈值", nxt is not None, True)
    check("标记越过未辨识档", skipped, True)
    mtop = EU.estimate(SCH, (60., 55., 40.8), 2., 1., GW[0], THETA,
                       horizon=15., init_cap=EU.levels[top_idx]["cap_pct"])
    check("顶档起步风险非零 (旧版 0%)", mtop["throttle_probability"] > 0.0, True)
    check("风险不确定标记输出", mtop["throttle_risk_uncertain"], True)

    print("== §5 estimate 与 estimate_sequence 恒定单动作一致 ==")
    for ms in (0, 10, 40, 80):
        ma = EF.estimate(SCH, STATE, 2., 1., GW[ms], THETA,
                         horizon=60., init_cap=58.72)
        mb = EF.estimate_sequence(SCH, STATE, 2., 1., THETA, [(ms, 60)],
                                  horizon=60., init_cap=58.72, gear_w=GW)
        approx(f"{ms}ms 末温一致", mb["t2_path"][-1], ma["t2_path"][-1], tol=1e-6)
        check(f"{ms}ms min_cap 一致", mb["min_cap"], ma["min_cap"])
        check(f"{ms}ms TTT 一致", mb["time_to_throttle"], ma["time_to_throttle"])
        approx(f"{ms}ms 概率一致", mb["throttle_probability"],
               ma["throttle_probability"], tol=1e-6)

    print("== §5 暂停序列不施加满功率 dyn / 交替逐时间步门控 ==")
    mp_seq = EF.estimate_sequence(SCH, STATE, 2., 1., THETA, [(-1, 60)],
                                  horizon=60., init_cap=58.72, gear_w=GW)
    mp_single = EF.estimate(SCH, STATE, 2., 1., 0.0, THETA,
                            horizon=60., init_cap=58.72)
    check("全程暂停序列 = 暂停单动作", mp_seq["min_cap"], mp_single["min_cap"])
    approx("全程暂停末温一致", mp_seq["t2_path"][-1], mp_single["t2_path"][-1], tol=1e-6)
    if EF.dyn_gain > 0 and EF.dyn_calibrated_w > 0:
        # 第四轮评审 C3: 门控逐时间步演化 (取代旧窗级 w_min 语义)。
        # 长 on 段 (elapsed>=45s) 启用 dyn → 与 lead-only 不同;
        # 短 on/暂停后重新运行 (tau 清零) 不启用 → 与 lead-only 逐位一致。
        EF_leadonly = ph.CpuPerformanceCeilingPredictor(FULL)
        EF_leadonly.dyn_gain = 0.0
        acts = [(0, 30), (-1, 30)]
        m_alt = EF.estimate_sequence(SCH, STATE, 2., 1., THETA, acts,
                                     horizon=60., init_cap=58.72, gear_w=GW,
                                     power_elapsed_s=90.)
        m_lo = EF_leadonly.estimate_sequence(SCH, STATE, 2., 1., THETA, acts,
                                             horizon=60., init_cap=58.72, gear_w=GW,
                                             power_elapsed_s=90.)
        check("长 on 交替序列 dyn 启用 (sensor 不同于 lead-only)",
              not np.allclose(m_alt["sensor_path"], m_lo["sensor_path"]), True)
        m_alt0 = EF.estimate_sequence(SCH, STATE, 2., 1., THETA, acts,
                                      horizon=60., init_cap=58.72, gear_w=GW,
                                      power_elapsed_s=0.)
        m_lo0 = EF_leadonly.estimate_sequence(SCH, STATE, 2., 1., THETA, acts,
                                              horizon=60., init_cap=58.72, gear_w=GW,
                                              power_elapsed_s=0.)
        check("短 on 交替序列 dyn 关闭 (= lead-only)",
              np.allclose(m_alt0["sensor_path"], m_lo0["sensor_path"]), True)
        m_re = EF.estimate_sequence(SCH, STATE, 2., 1., THETA,
                                    [(-1, 20), (0, 40)], horizon=60.,
                                    init_cap=58.72, gear_w=GW, power_elapsed_s=90.)
        m_re_lo = EF_leadonly.estimate_sequence(SCH, STATE, 2., 1., THETA,
                                                [(-1, 20), (0, 40)], horizon=60.,
                                                init_cap=58.72, gear_w=GW,
                                                power_elapsed_s=90.)
        check("暂停后重新运行 tau 清零 (40s<45s 不启用)",
              np.allclose(m_re["sensor_path"], m_re_lo["sensor_path"]), True)
        check("零功率门控关闭", EF._dyn_enabled(npu_w=0.0), False)

    print("== 第四轮 C1 序列因果性 (评审 §二 反例) ==")
    # 反例锚点: state=(60,55,40), cap58.72, pc2/pg1, 10ms, elapsed90, h60。
    # 旧版显式暂停 1s 把 w_min 拉到 0 → 29s 提前降档 51.74/97.36%;
    # 逐时间步门控后三者前缀一致, 均不降档。
    S0 = (60.0, 55.0, 40.0)
    seq_kw = dict(horizon=60., init_cap=58.72, gear_w=GW, power_elapsed_s=90.)
    m60 = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 60)], **seq_kw)
    m59d = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 59)], **seq_kw)
    m59e = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 59), (-1, 1)], **seq_kw)
    check("C1 默认补齐暂停 = 显式暂停 (功率轨迹相同)",
          m59d["power_timeline_W"], m59e["power_timeline_W"])
    for k in ("cap_path", "sensor_path", "t2_path", "min_cap",
              "time_to_throttle", "throttle_probability", "incremental_debt"):
        check(f"C1 等价序列 {k} 逐位一致", m59d[k], m59e[k])
    check("C1 反例消除: 显式暂停不再 29s 降档", m59e["time_to_throttle"], None)
    check("C1 反例消除: min_cap 保持 58.72", m59e["min_cap"], 58.72)
    # 回归 2: 相同动作前缀在分叉之前预测一致 (MPC/DP 基础)。
    # 第五轮后因果后向差分: 分叉边界点本身也仅依赖 [0,branch],
    # 严格前缀含边界点 [:31] 逐位一致 (旧中心差分 peek 一步已废)。
    mA = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(0, 60)], **seq_kw)
    mB = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(0, 30), (-1, 30)], **seq_kw)
    for k in ("cap_path", "sensor_path", "t2_path"):
        check(f"C1 前缀一致 {k}[:31] (30s 分叉含边界)", mB[k][:31], mA[k][:31])
    mC = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(0, 20), (10, 40)], **seq_kw)
    for k in ("cap_path", "sensor_path", "t2_path"):
        check(f"C1 前缀一致(20s 分叉) {k}[:20]", mC[k][:20], mA[k][:20])
    # 拆分等价: 同一恒定动作拆成多段不改变预测。
    mS = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 30), (10, 30)], **seq_kw)
    mF = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 60)], **seq_kw)
    check("C1 拆分等价 min_cap", mS["min_cap"], mF["min_cap"])
    check("C1 拆分等价 TTT", mS["time_to_throttle"], mF["time_to_throttle"])
    approx("C1 拆分等价概率", mS["throttle_probability"],
           mF["throttle_probability"], tol=1e-9)

    print("== §6.1 lead 梯度 dt 不变性 ==")
    el2 = ph.CpuPerformanceCeilingPredictor(FULL)
    el2.dyn_gain = 0.0
    peaks = {}
    for dt in (0.5, 1.0, 2.0):
        mm = el2.estimate(SCH, STATE, 2., 1., GW[10], THETA,
                          horizon=15., dt=dt, init_cap=58.72)
        peaks[dt] = max(mm["sensor_path"])
    approx("peak(dt=0.5)≈peak(dt=1)", peaks[0.5], peaks[1.0], tol=0.02)
    approx("peak(dt=2)≈peak(dt=1)", peaks[2.0], peaks[1.0], tol=0.02)
    _, tg2 = el2._t2_path(SCH, STATE, 2., 1., GW[10], THETA, 15.0, 2.0)
    check("非整除网格含末端 15", float(tg2[-1]), 15.0)

    print("== §7 限频概率时间单调性 ==")
    em = ph.CpuPerformanceCeilingPredictor(FULL)
    em.set_peak_residual_std({"5": 0.0558, "15": 0.2368, "30": 0.5377, "60": 1.4849})
    ps = [em.estimate(SCH, STATE, 2., 1., GW[0], THETA,
                      horizon=float(hh), init_cap=58.72)["throttle_probability"]
          for hh in (5, 15, 30, 60)]
    check("P(τ≤5)≤P(τ≤15)≤P(τ≤30)≤P(τ≤60)",
          all(ps[i] <= ps[i + 1] + 1e-9 for i in range(3)), True)
    ps10 = [em.estimate(SCH, STATE, 2., 1., GW[10], THETA,
                        horizon=float(hh), init_cap=58.72)["throttle_probability"]
            for hh in (5, 15, 30, 60)]
    check("10ms 挡同样单调", all(ps10[i] <= ps10[i + 1] + 1e-9 for i in range(3)), True)

    print("== 第四轮 C2 概率单调性: 非标定 horizon + dt (评审 §三 反例) ==")
    # 反例锚点: 初温 40.1, cap58.72, 满速; 旧版 22s 93.68% → 23s 71.21%
    # (最近邻 sigma 15→30 跳变且未保留 22s 前缀风险)。
    S401 = (60.0, 55.0, 40.1)
    eF = ph.CpuPerformanceCeilingPredictor(FULL)  # 正式 peak_residual_std_C
    scan = [1, 2, 3, 4, 5, 7, 10, 14, 15, 16, 21, 22, 23, 24, 29, 30, 31,
            45, 59, 60]
    pf = [eF.estimate(SCH, S401, 2., 1., GW[0], THETA,
                      horizon=float(hh), init_cap=58.72)["throttle_probability"]
          for hh in scan]
    check("C2 全 horizon 扫描单调 (含 22→23s)",
          all(pf[i] <= pf[i + 1] + 1e-9 for i in range(len(pf) - 1)), True)
    check("C2 反例消除: P(23s)>=P(22s)", pf[scan.index(23)] >= pf[scan.index(22)] - 1e-9,
          True)
    for dt in (0.5, 2.0, 3.0):
        pd = [eF.estimate(SCH, S401, 2., 1., GW[0], THETA,
                          horizon=float(hh), dt=dt,
                          init_cap=58.72)["throttle_probability"]
              for hh in (5, 15, 22, 23, 30, 60)]
        check(f"C2 dt={dt} 单调 (含非整除末端)",
              all(pd[i] <= pd[i + 1] + 1e-9 for i in range(len(pd) - 1)), True)
    # 序列接口同口径单调 (estimate_sequence 与 estimate 共用 _metrics)。
    pseq = [eF.estimate_sequence(SCH, S401, 2., 1., THETA, [(0, hh)],
                                 horizon=float(hh), init_cap=58.72,
                                 gear_w=GW)["throttle_probability"]
            for hh in (5, 15, 22, 23, 30, 60)]
    check("C2 序列接口单调", all(pseq[i] <= pseq[i + 1] + 1e-9
                                 for i in range(len(pseq) - 1)), True)

    print("== 第四轮 C4 前台时变功率 (评审 P1 §6.2: T4 cool 停载) ==")
    # 恒定前台 timeline 与标量口径等价 (叠加线性性自检)。
    mL = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 60)], **seq_kw)
    mT = EF.estimate_sequence(SCH, S0, 2., 1., THETA, [(10, 60)],
                              pc_timeline=np.full(61, 2.0),
                              pg_timeline=np.full(61, 1.0), **seq_kw)
    for k in ("t2_path", "cap_path", "sensor_path"):
        check(f"C4 恒定前台 timeline = 标量口径 {k}",
              np.allclose(mT[k], mL[k], atol=1e-9, rtol=0), True)
    # 前台因果性: 30s 后停载不影响此前预测 (与动作前缀一致同口径)。
    tlA = np.full(61, 6.0)
    tlB = np.concatenate([np.full(31, 6.0), np.full(30, 1.0)])
    mA4 = EF.estimate_sequence(SCH, S0, 1., 0.5, THETA, [(-1, 60)],
                               horizon=60., init_cap=58.72, gear_w=GW,
                               pc_timeline=tlA)
    mB4 = EF.estimate_sequence(SCH, S0, 1., 0.5, THETA, [(-1, 60)],
                               horizon=60., init_cap=58.72, gear_w=GW,
                               pc_timeline=tlB)
    for k in ("t2_path", "cap_path", "sensor_path"):
        check(f"C4 前台前缀一致 {k}[:30]", mB4[k][:30], mA4[k][:30])
    check("C4 停载后末温更低", mB4["t2_path"][-1] < mA4["t2_path"][-1], True)
    # validate 助手语义: cpu_load heat 段=load_pc, cool 段回落基线。
    from validate_perf_models import fg_timeline_in_window
    meta4 = {"kind": "cpu_load",
             "phases": [{"name": "heat", "start": 100.0, "end": 160.0},
                        {"name": "cool", "start": 160.0, "end": 220.0}]}
    tlw = fg_timeline_in_window(meta4, 140.0, 60.0, 1.0, 6.0)
    check("C4 T4 窗口 heat 段 6W", tlw[:20].tolist(), [6.0] * 20)
    check("C4 T4 窗口 cool 段回落基线 1W", tlw[20:].tolist(), [1.0] * 41)
    tlw2 = fg_timeline_in_window({"kind": "npu_max", "phases": []},
                                 0.0, 60.0, 1.0, None)
    check("C4 非 cpu_load 前台恒定", tlw2.tolist(), [1.0] * 61)

    print("== 第四轮 C5 OOD 初态 (超出已知最高档须标记不确定) ==")
    # v2 T1 冷启动 33°C 实测 cap=100% 曾超出当时已知最高档 69.77;
    # cold1 标定后 100% 已入档位集 (不再 OOD)。判据自适应: 超出当前
    # 已知最高档的初态须显式标记不确定, 不静默 snap。
    top_cap = EF.levels[0]["cap_pct"]
    mO = EF.estimate(SCH, (50.2, 40.7, 33.1), 1., 0.5, GW[0], THETA,
                     horizon=5., init_cap=top_cap + 5.0)
    check("C5 OOD 超出已知最高档标记不确定", mO["init_uncertain"], True)
    mK = EF.estimate(SCH, (50.2, 40.7, 33.1), 1., 0.5, GW[0], THETA,
                     horizon=5., init_cap=top_cap)
    check("C5 已知最高档不再标记 (cold1 后 100% 已辨识)",
          mK["init_uncertain"], False)
    mN = EF.estimate(SCH, S0, 2., 1., GW[0], THETA, horizon=5., init_cap=58.72)
    check("C5 正常初态不标记", mN["init_uncertain"], False)

    print("== 第五轮 R1 单侧 timeline 不遗漏另一侧基础功率 (评审 P0) ==")
    # 反例锚点: 60s 暂停, pc6/pg0.5; 旧版只传 pc_timeline 丢 GPU 0.5W,
    # T2(60) 42.932→42.825, TTT 29→30 (偏差达迟滞宽度量级)。
    S6 = (60.0, 55.0, 40.0)
    kw6 = dict(horizon=60., init_cap=58.72, gear_w=GW)
    mSc = EF.estimate_sequence(SCH, S6, 6.0, 0.5, THETA, [(-1, 60)], **kw6)
    mPc = EF.estimate_sequence(SCH, S6, 6.0, 0.5, THETA, [(-1, 60)],
                               pc_timeline=np.full(61, 6.0), **kw6)
    mPg = EF.estimate_sequence(SCH, S6, 6.0, 0.5, THETA, [(-1, 60)],
                             pg_timeline=np.full(61, 0.5), **kw6)
    mBo = EF.estimate_sequence(SCH, S6, 6.0, 0.5, THETA, [(-1, 60)],
                             pc_timeline=np.full(61, 6.0),
                             pg_timeline=np.full(61, 0.5), **kw6)
    for tag, mm in (("只传 pc_timeline", mPc), ("只传 pg_timeline", mPg),
                    ("双侧 timeline", mBo)):
        for k in ("t2_path", "cap_path", "sensor_path"):
            check(f"R1 {tag} = 标量口径 {k}",
                  np.allclose(mm[k], mSc[k], atol=1e-9, rtol=0), True)
        check(f"R1 {tag} TTT 一致", mm["time_to_throttle"],
              mSc["time_to_throttle"])

    print("== 第五轮 R2 动作切换概率 dt 不变 + 单调 (评审 P1 反例) ==")
    # 反例锚点: MAX 21s 后暂停, 旧版 dt=2 时 P(24s)=47.31% > P(25s)=46.40%,
    # 且固定 h24 随 dt 变 (57.15/47.31/53.42%); 根因: dt 降采样抹平
    # 动作切换 + 末端差分随窗口变。修复后原始 1s canonical + 后向差分。
    S2 = (60.0, 55.0, 40.119)
    acts2 = [(0, 21), (-1, 40)]
    p24 = EF.estimate_sequence(SCH, S2, 2., 1., THETA, acts2, horizon=24.,
                               dt=2.0, init_cap=58.72, gear_w=GW)["throttle_probability"]
    p25 = EF.estimate_sequence(SCH, S2, 2., 1., THETA, acts2, horizon=25.,
                               dt=2.0, init_cap=58.72, gear_w=GW)["throttle_probability"]
    check("R2 反例消除: P(25s)>=P(24s) (dt=2 动作切换)", p25 >= p24 - 1e-9, True)
    pdt = [EF.estimate_sequence(SCH, S2, 2., 1., THETA, acts2, horizon=24.,
                                dt=dt, init_cap=58.72,
                                gear_w=GW)["throttle_probability"]
           for dt in (1.0, 2.0, 3.0)]
    check("R2 概率 dt 不变 (h24, dt=1/2/3)",
          all(abs(p - pdt[0]) <= 1e-9 for p in pdt), True)
    # 概率用原始 1s 路径: 与同条件 dt=1 输出逐位一致 (含非整除 h)。
    for hh in (21.5, 24.0, 30.0):
        pa = EF.estimate_sequence(SCH, S2, 2., 1., THETA, acts2, horizon=hh,
                                  dt=1.0, init_cap=58.72,
                                  gear_w=GW)["throttle_probability"]
        pb = EF.estimate_sequence(SCH, S2, 2., 1., THETA, acts2, horizon=hh,
                                  dt=2.5, init_cap=58.72,
                                  gear_w=GW)["throttle_probability"]
        approx(f"R2 h={hh} dt=2.5 概率 = dt=1", pb, pa, tol=1e-9)

    print("== 第五轮 R3 因果后向差分前缀一致 (评审 P1) ==")
    y = np.array([40.0, 40.1, 40.3, 40.6, 41.0, 41.5])
    g_full = EF._causal_gradient(y, 1.0)
    check("R3 grad[0]=0 (首点不 peek 未来)", float(g_full[0]), 0.0)
    for k in range(2, len(y) + 1):
        check(f"R3 前缀一致 grad[:{k}]",
              EF._causal_gradient(y[:k], 1.0).tolist(), g_full[:k].tolist())
    # 非均匀时间网格: 后向差分用真实间隔。
    tk = np.array([0.0, 1.0, 3.0])
    gn = EF._causal_gradient(np.array([40.0, 40.2, 40.8]), tk)
    approx("R3 非均匀网格 grad[2]=(0.6/2)", float(gn[2]), 0.3, tol=1e-12)
    # estimate 路径前缀随 horizon 嵌套 (后向差分 + 逐点演化)。
    e30 = EF.estimate(SCH, S0, 2., 1., GW[0], THETA, horizon=30., init_cap=58.72)
    e60 = EF.estimate(SCH, S0, 2., 1., GW[0], THETA, horizon=60., init_cap=58.72)
    for k in ("sensor_path", "cap_path", "t2_path"):
        check(f"R3 estimate horizon 嵌套 {k}[:31]", e60[k][:31], e30[k][:31])

    print("== 第六轮 R4 概率动作无关下界消除 (评审 P0) ==")
    # 反例锚点: T0=40.7 (entry 41.11 下方 0.41), 旧版前缀峰值含 T0
    # → 全程暂停 P60 >= Phi((40.7-41.11)/0.7002) = 27.9% > eps=10%,
    # 可行边界 entry-1.2816*sigma60 = 40.213°C, 9/9 排序初态全不可行。
    # 修复: 瞬时温度 (k>=1) + 观测初值零残差 → 冷却分支风险正确衰减。
    S407 = (47.0, 42.2, 40.7)
    kw4 = dict(horizon=60., init_cap=58.72, gear_w=GW, power_elapsed_s=0.0)
    mPause = EF.estimate_sequence(SCH, S407, 1., 0.5, THETA, [(-1, 60)], **kw4)
    check("R4 冷却分支暂停 P60 < eps=0.10 (旧版>=27.9%)",
          mPause["throttle_probability"] < 0.10, True)
    mMax = EF.estimate_sequence(SCH, S407, 1., 0.5, THETA, [(0, 60)], **kw4)
    check("R4 风险动作依赖: P(MAX) > P(暂停)",
          mMax["throttle_probability"] > mPause["throttle_probability"] + 0.1,
          True)
    check("R4 同初态 MAX 不可行而暂停可行 (决策区分度)",
          mMax["throttle_probability"] > 0.10
          and mPause["throttle_probability"] <= 0.10, True)
    # 升温分支行为不变: sensor 单调时瞬时=前缀峰值, 新旧公式逐位一致。
    mH = EF.estimate(SCH, S0, 2., 1., GW[0], THETA, horizon=60., dt=1.0,
                     init_cap=58.72)
    spH = np.asarray(mH["sensor_path"])
    nxtH, _ = EF._next_entry(mH["initial_level"])
    old_peaks = np.maximum.accumulate(spH)
    p_old = max(float(ph._norm_cdf((old_peaks[k] - nxtH) / eF._sigma_for(k)))
                for k in range(len(spH)))
    p_new_sem = max(float(ph._norm_cdf((spH[k] - nxtH) / eF._sigma_for(k)))
                    for k in range(1, len(spH)))
    approx("R4 升温分支新口径 = 瞬时温度公式", mH["throttle_probability"],
           p_new_sem, tol=1e-9)
    approx("R4 升温分支新口径 = 旧前缀峰值 (行为不变)",
           mH["throttle_probability"], p_old, tol=1e-9)
    # sigma 插值连续: 正式参数 45->46s 跳变 < 0.05°C (旧版 0.4355)。
    check("R4 sigma(45->46) 连续 (旧最近邻跳变 0.4355)",
          abs(eF._sigma_for(46) - eF._sigma_for(45)) < 0.05, True)
    sig_scan = [eF._sigma_for(h) for h in (1, 5, 15, 22, 30, 45, 46, 60, 90)]
    check("R4 sigma 随 h 不减", all(sig_scan[i] <= sig_scan[i + 1] + 1e-12
                                   for i in range(len(sig_scan) - 1)), True)
    # 下界消除后概率仍单调 (前缀 max) 且 dt 不变 (canonical 1s)。
    p4h = [EF.estimate_sequence(SCH, S407, 1., 0.5, THETA, [(10, 60)],
                                horizon=float(hh), init_cap=58.72, gear_w=GW,
                                power_elapsed_s=0.0)["throttle_probability"]
           for hh in (15, 30, 45, 46, 60)]
    check("R4 修复后 F(h) 仍单调 (含 45->46)",
          all(p4h[i] <= p4h[i + 1] + 1e-9 for i in range(len(p4h) - 1)), True)
    p4d = [EF.estimate_sequence(SCH, S407, 1., 0.5, THETA, [(10, 60)],
                                horizon=60., dt=dt, init_cap=58.72, gear_w=GW,
                                power_elapsed_s=0.0)["throttle_probability"]
           for dt in (1.0, 2.0, 3.0)]
    check("R4 修复后概率 dt 不变", all(abs(p - p4d[0]) <= 1e-9 for p in p4d),
          True)

    print("== 第六轮 R5 连续热状态 (M1.2/M1.4, 缺省 off 不变) ==")
    # 连续模式: z_k=α z_(k-1)+(1-α)·clip(P_(k-1)/P_cal,0,1), α=exp(-Δt/τ);
    # 低功率自然衰减不清零, 再启动继承剩余状态 (替代 45s 硬时长清零)。
    import copy
    FULLc = copy.deepcopy(FULL)
    FULLc["models"]["quiet"]["sensor_dyn"]["state_tau_s"] = 60.0
    EFc = ph.CpuPerformanceCeilingPredictor(FULLc)
    check("R5 缺省 state_tau_s=0 (硬门控旧行为)", EF.dyn_state_tau_s, 0.0)
    check("R5 连续模式 tau 接通", EFc.dyn_state_tau_s, 60.0)
    # z 演化: 满功率保持 → z≈1; 全暂停 → z 单调衰减趋 0。
    pg_full = np.full(61, 12.578)
    z_full, _ = EFc._step_power_state(pg_full, 1.0, z0=1.0)
    approx("R5 满功率 z 保持 1", float(z_full[-1]), 1.0, tol=1e-9)
    pg_zero = np.zeros(61)
    z_dec, _ = EFc._step_power_state(pg_zero, 1.0, z0=1.0)
    check("R5 暂停 z 单调衰减", all(z_dec[i] >= z_dec[i + 1] - 1e-12
                                   for i in range(len(z_dec) - 1)), True)
    approx("R5 暂停 60s z=exp(-60/60)", float(z_dec[-1]),
           math.exp(-1.0), tol=1e-9)
    check("R5 暂停 z 不清零 (硬门控会清零)", float(z_dec[-1]) > 0.1, True)
    # 再启动继承: 满功率 30s → 暂停 15s → 满功率; 暂停段 z 衰减但 >0,
    # 重启首步 z 继承剩余 (不归零)。
    pg_re = np.concatenate([np.full(31, 12.578), np.zeros(15),
                            np.full(15, 12.578)])
    z_re, _ = EFc._step_power_state(pg_re, 1.0, z0=1.0)
    check("R5 暂停段末 z>0 (继承剩余)", float(z_re[45]) > 0.5, True)
    check("R5 重启后 z 回升", float(z_re[-1]) > float(z_re[45]), True)
    # 因果前缀一致: z[:k] 仅依赖 power_grid[:k] (左端点功率)。
    z_a, _ = EFc._step_power_state(pg_re, 1.0, z0=1.0)
    z_b, _ = EFc._step_power_state(pg_re[:40], 1.0, z0=1.0)
    check("R5 z 前缀一致 (因果左端点)", z_b.tolist(), z_a[:40].tolist())
    # z0=1 (预热设备) vs z0=0 (冷机): 满功率 dyn 从 t=0 生效,
    # z0=1 预测温升更低 (饱和增益抑制 quiet 斜率)。
    kw5 = dict(horizon=60., init_cap=58.72, gear_w=GW, power_elapsed_s=0.0)
    m_c1 = EFc.estimate_sequence(SCH, S0, 2., 1., THETA, [(0, 60)],
                                 dyn_state_init=1.0, **kw5)
    m_c0 = EFc.estimate_sequence(SCH, S0, 2., 1., THETA, [(0, 60)],
                                 dyn_state_init=0.0, **kw5)
    check("R5 z0=1 预测峰值 < z0=0 (预热 dyn 即时生效)",
          max(m_c1["sensor_path"]) < max(m_c0["sensor_path"]), True)
    # 连续模式概率 dt 不变 (canonical 1s + 连续 z 演化)。
    p5d = [EFc.estimate_sequence(SCH, S407, 1., 0.5, THETA, [(10, 60)],
                                 horizon=60., dt=dt, init_cap=58.72, gear_w=GW,
                                 power_elapsed_s=0.0,
                                 dyn_state_init=1.0)["throttle_probability"]
           for dt in (1.0, 2.0, 3.0)]
    check("R5 连续模式概率 dt 不变", all(abs(p - p5d[0]) <= 1e-9 for p in p5d),
          True)
    # 连续模式 F(h) 单调 (前缀 max)。
    p5h = [EFc.estimate_sequence(SCH, S407, 1., 0.5, THETA, [(10, 60)],
                                 horizon=float(hh), init_cap=58.72, gear_w=GW,
                                 power_elapsed_s=0.0,
                                 dyn_state_init=1.0)["throttle_probability"]
           for hh in (15, 30, 45, 46, 60)]
    check("R5 连续模式 F(h) 单调", all(p5h[i] <= p5h[i + 1] + 1e-9
                                       for i in range(len(p5h) - 1)), True)
else:
    print("== 跳过 scheduler 相关复现项 (缺 dual_params/gears) ==")

if FAILS:
    print(f"\n回归 FAIL: {FAILS}")
    sys.exit(1)
print("\n回归表全部 PASS")