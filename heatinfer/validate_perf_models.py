#!/usr/bin/env python3
"""实验 1.7: 性能上限模型动物园 + 独立轨迹事件级泛化验证。

回应评审: 传感器/模型选择由独立测试轨迹上的预测能力决定, 允许无迟滞模型竞争。
训练/测试按完整轨迹划分 (标定轨迹 perf_sweep 作训练, perf_traj_* 作独立测试),
杜绝相邻采样点泄漏。事件级指标以"cap 降档转移"为单位, 而非采样点。

模型动物园:
  Persistence       cap(t+h)=cap(t)
  Quiet-Step        无迟滞阶梯 (quiet 阈值)
  Skin-Step         无迟滞阶梯 (skin 阈值)
  Quiet-Hysteresis  quiet 进入/退出状态机
  Skin-Hysteresis   skin 进入/退出状态机
  HeatInfer-Full    RC 预测 T2 → sensor → 状态机 (完整管线)

两种评测口径 (对应评审 §6 的两类验证任务):
  (a) 给定实测温度轨迹, 隔离 cap 模型质量 (sensor_T 直接实测) —— 只证明
      "温度→性能映射" 准确, 不等价于提前预测能力;
  (b) 端到端 (已知动作序列口径): 仅用 i 时刻状态 + 按 phases 重放的真实
      未来动作序列 (启停/冷却段功率切换, estimate_sequence) 经 RC 预测
      温度 → 状态机。旧版整条轨迹恒定功率假设会把交替 off/冷却段当满速
      推理, 系统性高估降频事件 (评审 §3)。每 horizon 报告温度 RMSE /
      cap RMSE / 限频事件 P/R/F1; 并按 horizon 标定峰值残差
      e_H = max_[0,H] 实测 - max_[0,H] 预测 (写回 peak_residual_std_C)。
      在线规划口径 (C, 当前状态+在线决策) 需接入调度器后另验。

时间对齐: 采样实际间隔非严格 1s (探针每轮多次文件访问后才 sleep),
load_traj 按设备 uptime 插值到均匀 1s 网格, i+h 即真实 h 秒 (评审 §9.1)。
热状态初始化: GPU 热点优先用实测 gpuss (新探针采集), 旧轨迹缺列时回退
skin 并在报告标注; 前台功率 pc/pg 为固定近似 (旧轨迹无功率采集), 同样标注。

指标: 未来 5/15/30/60s cap RMSE; 限频事件 Precision/Recall/F1; 限频/恢复时刻误差;
      动作排序 (反事实增量)。
验收: 若 Quiet-Step/Quiet-Hysteresis 不劣于 Skin 模型则接受 quiet 主路径;
      完整模型相对 Persistence/Step 基线在事件预测上有可量化增益才保留迟滞复杂度。
注意: 当前测试轨迹同时承担模型选择与残差校准, 严格意义上已是验证集;
      论文最终指标需另采未参与选择的 held-out 轨迹。
输出: results/perf_model_comparison.json
"""
import argparse
import glob
import json
import os

import numpy as np

import perf_headroom as ph
from fit_perf_model import load_sweep, assign_level, resample_traj

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
HORIZONS = [5, 15, 30, 60]
EVENT_TOL_S = 5.0
# 热传播滞后容差 (τ_q≈20s): MAX 动作的限频效应可滞后到 off 段初才显现,
# 动作排序实测窗口须允许滞后归属, 否则把传播滞后误判为排序错误。
ACTION_LAG_S = 15.0


# ---------------- 数据加载 ----------------
def load_traj(csv_path, phases_path):
    """加载轨迹并按设备 uptime 重采样到均匀 1s 网格 (与 fit 共用
    resample_traj, 评审 P0-3/P1)。字段语义: cap/频率零阶保持 (不产生
    假档位/不泄漏未来降频); 温度真值离线插值; *_zoh 因果温度供
    预测初态 (仅历史样本, 不用未来观测)。"""
    with open(phases_path) as f:
        meta = json.load(f)
    phases = meta["phases"]
    d = load_sweep(csv_path)
    start = min(p["start"] for p in phases)
    end = max(p["end"] for p in phases)
    dr = resample_traj(d, start, end)
    return dr, np.ones(len(dr["uptime"]), dtype=bool), meta


def thermal_state_at(d, mask, i0):
    """统一热状态构造 (第六轮评审 §9.2): (cpuss, GPU热点, quiet) 因果
    ZOH 初态。GPU 热点优先实测 gpuss, 旧轨迹缺列回退 skin。排序/
    安全动作/历史分析共用, 消除各处 skin/gpuss 口径不一致致
    p_throttle 漂移。"""
    has_g = "gpuss" in d and np.all(np.isfinite(d["gpuss"][mask]))
    gp = d["gpuss_zoh"][mask] if has_g else d["skin_zoh"][mask]
    return (float(d["cpuss_max_zoh"][mask][i0]), float(gp[i0]),
            float(d["quiet_zoh"][mask][i0]))


def discover_test_trajs(pattern):
    """按完整轨迹发现独立测试集 (perf_traj_*), 每条 csv+phases 配对。"""
    out = []
    for ph_path in sorted(glob.glob(pattern)):
        csv_path = ph_path.replace("_phases.json", ".csv")
        if os.path.exists(csv_path):
            out.append((csv_path, ph_path))
    return out


# 开发集轨迹白名单: 仅 h1+v2。禁用 perf_traj_* 泛 glob 做开发拟合/评价,
# 否则 h2 held-out 轨迹会泄漏进拟合 (冻结前提: 所有拟合在开发数据完成)。
DEV_TRAJ_PATTERNS = ("perf_traj_*_h1_phases.json", "perf_traj_*_v2_phases.json")


def discover_dev_trajs(data_dir):
    """开发集轨迹发现 (h1+v2 白名单; 合并后按 phases 路径排序,
    与原 sorted(glob(perf_traj_*)) 字母序一致, 保证拟合确定性)。"""
    out = []
    for pat in DEV_TRAJ_PATTERNS:
        out += discover_test_trajs(os.path.join(data_dir, pat))
    out.sort(key=lambda cp: cp[1])
    return out


# ---------------- 数据有效性 (C2 最终攻关 Phase 0.3) ----------------
def trial_quality(meta, d=None, mask=None, levels=None, duration_tol_s=2.0):
    """试验数据质量检查 (统一入口, 评价前调用)。

    硬排除 (valid=False): trial_status=incomplete / 执行失败
    (exited_early / returncode!=0 / stop_error / tokens<=0 / rpc_errors>0 /
    signed_htp_runs==0) / 动作实际时长<80% 标称 (异常提前退出) /
    温度缺失>5% / 时间戳非单调。
    软标注 (flags, 不排除): 初态失配 / cap 未恢复 / 时长偏差 /
    采样大间隙 / GPU 回退 skin (因果 ZOH) / 无执行记录。
    历史数据缺少执行记录 (旧 rank_r1/hist23/h1/v2): exploratory_only=True,
    可继续用于探索性开发但报告必须单独标注 (最终计划 §0.3)。
    返回 {valid, exploratory_only, flags, execution, act_s_actual}。"""
    flags = []
    valid = True
    status = meta.get("trial_status")
    if status is not None and status != "ok":
        valid = False
        flags.append(f"trial_status={status}")
    if meta.get("error"):
        flags.append(f"error={meta['error']}")
    # 执行摘要: 逐 phase 内嵌 (新采集) 或 meta 顶层。轨迹的执行记录
    # 可能在 heat 段 (paced 加热即推理) 或任意 act 段 (gear_switch 多段),
    # 不能只看首个 act_*; 任一段执行失败即整体无效。
    exs = [p["execution"] for p in meta.get("phases", [])
           if p.get("execution")]
    if meta.get("execution"):
        exs.append(meta["execution"])
    ex = exs[0] if exs else None
    if ex is None:
        # npu_max/alternating/cpu_load 轨迹非 paced 推理, 无执行记录属
        # 采集设计而非数据缺失; 其余无记录情形才标探索性。
        if meta.get("kind") in ("npu_max", "alternating", "cpu_load"):
            flags.append("non_inference_trajectory")
        else:
            flags.append("no_execution_record")
    for ex in exs:
        if ex.get("stop_error"):
            valid = False
            flags.append("stop_error")
        if ex.get("exited_early"):
            valid = False
            flags.append("exited_early")
        rc = ex.get("returncode")
        # 75 = PowerServe 合作停载预期退出码 (run.cpp: "HEATINFER stop:" → 75),
        # 动作窗结束由采集侧主动停载触发, 非执行失败; 软标注供审计。
        if rc is not None and rc not in (0, 75):
            valid = False
            flags.append(f"returncode={rc}")
        elif rc == 75:
            flags.append("cooperative_stop_rc75")
        tok = ex.get("completed_decode_tokens")
        if tok is not None and tok <= 0:
            valid = False
            flags.append("zero_tokens")
        if ex.get("rpc_errors", 0) > 0:
            valid = False
            flags.append(f"rpc_errors={ex['rpc_errors']}")
        if ex.get("signed_htp_runs", 1) == 0:
            valid = False
            flags.append("no_signed_htp_runs")
    # 动作实际持续时间 vs 标称。
    act = next((p for p in meta.get("phases", [])
                if p["name"].startswith("act_")), None)
    act_s_actual = None
    nominal = (meta.get("params") or {}).get("act_s")
    if act is not None:
        act_s_actual = float(act["end"] - act["start"])
        if nominal:
            if act_s_actual < 0.8 * float(nominal):
                valid = False
                flags.append("early_termination")
            elif abs(act_s_actual - float(nominal)) > duration_tol_s:
                flags.append("duration_mismatch")
    # 初态匹配 / cap 恢复 (hist/rank 采集记录)。
    if meta.get("start_mismatch"):
        flags.append("init_temp_mismatch")
    tgt = meta.get("t_start_target_C")
    a0 = meta.get("act_start_temp_C")
    if tgt is not None and a0 is not None and abs(a0 - tgt) > 0.25 \
            and "init_temp_mismatch" not in flags:
        flags.append("init_temp_mismatch")
    if meta.get("cap_recovery_ok") is False:
        flags.append("cap_not_recovered")
    cap0 = meta.get("act_start_cap")
    if levels is not None and cap0 is not None:
        lv = [r["cap_pct"] for r in levels]
        if min(abs(cap0 - v) for v in lv) > 0.5:
            flags.append("init_cap_ood")
    # 温度缺失 / 时间戳异常 / GPU 回退 (因果 ZOH 口径)。
    if d is not None and mask is not None:
        q = np.asarray(d["quiet"])[mask]
        if np.mean(~np.isfinite(q)) > 0.05:
            valid = False
            flags.append("temp_missing_gt5pct")
        t = np.asarray(d["uptime"])[mask]
        dt = np.diff(t)
        if len(dt) and np.any(dt <= 0):
            valid = False
            flags.append("timestamp_non_monotonic")
        if len(dt) and float(np.max(dt)) > 3.0:
            flags.append("sampling_gap_gt3s")
        has_g = "gpuss" in d and np.all(np.isfinite(d["gpuss"][mask]))
        if not has_g:
            flags.append("gpu_fallback_skin")
    return {"valid": valid,
            "exploratory_only": ex is None and "non_inference_trajectory" not in flags,
            "flags": flags, "execution": ex,
            "act_s_actual": act_s_actual}


# ---------------- 事件级指标 ----------------
def detect_events(idx_path, t):
    down, up = [], []
    for i in range(1, len(idx_path)):
        if idx_path[i] > idx_path[i - 1]:
            down.append((float(t[i]), int(idx_path[i])))
        elif idx_path[i] < idx_path[i - 1]:
            up.append((float(t[i]), int(idx_path[i])))
    return down, up


def match_events(pred_ev, meas_ev, tol=EVENT_TOL_S):
    """贪心按时间邻近 + 同目标档匹配; 返回 (匹配数, 匹配时刻误差列表, 用掉的 meas 索引)。"""
    used, errs = set(), []
    for tp, lp in pred_ev:
        best, bd = None, tol + 1.0
        for j, (tm, lm) in enumerate(meas_ev):
            if j in used or lm != lp:
                continue
            dd = abs(tp - tm)
            if dd <= tol and dd < bd:
                bd, best = dd, j
        if best is not None:
            used.add(best)
            errs.append(bd)
    return len(used), errs, used


def event_prf(pred_ev, meas_ev, tol=EVENT_TOL_S):
    m, errs, _ = match_events(pred_ev, meas_ev, tol)
    prec = m / len(pred_ev) if pred_ev else (1.0 if not meas_ev else 0.0)
    rec = m / len(meas_ev) if meas_ev else (1.0 if not pred_ev else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "n_pred": len(pred_ev), "n_meas": len(meas_ev), "n_matched": m,
            "timing_err_s": round(float(np.mean(errs)), 3) if errs else None}


def brier_stats(samples):
    """概率校准诊断 (评审 P0-2): samples=[(p, y), ...], y=窗口内是否实测
    降档。Brier Score + 10  bin 可靠性曲线 (mean_pred vs obs_freq)。
    注意: 当前测试轨迹已参与 sigma 标定, 诊断偏乐观; 论文最终校准
    证据需 held-out 轨迹。"""
    if not samples:
        return None
    p = np.array([s[0] for s in samples])
    y = np.array([s[1] for s in samples])
    bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if sel.any():
            bins.append({"bin": [round(float(lo), 1), round(float(hi), 1)],
                         "n": int(sel.sum()),
                         "mean_pred": round(float(p[sel].mean()), 4),
                         "obs_freq": round(float(y[sel].mean()), 4)})
    return {"brier": round(float(np.mean((p - y) ** 2)), 4), "n": len(samples),
            "base_rate": round(float(y.mean()), 4), "reliability": bins}


# ---------------- cap 模型 (口径 a: 实测温度) ----------------
def step_path(model_levels, sensor_T):
    return ph.StepCeiling(model_levels).cap(np.asarray(sensor_T))


def hyst_path(model_levels, sensor_T, init_cap):
    h = ph.ThermalHysteresis(model_levels)
    h.reset(cap_pct=init_cap)
    return np.array([h.step(x) for x in sensor_T])


def future_h_rmse(cap_model, sensor_T, meas_cap, levels, h, stride=5):
    """cap_model: 'persistence'|'step'|'hyst'。从每个 i 用实测 cap[i] 起步预测 i+h。"""
    lv = [r["cap_pct"] for r in levels]
    meas_idx = assign_level(meas_cap, lv)
    N = len(sensor_T)
    errs = []
    step = ph.StepCeiling(levels) if cap_model == "step" else None
    for i in range(0, N - h, stride):
        if cap_model == "persistence":
            pred = meas_cap[i]
        elif cap_model == "step":
            pred = float(step.cap(sensor_T[i + h]))
        else:  # hyst
            hh = ph.ThermalHysteresis(levels)
            hh.reset(cap_pct=meas_cap[i])
            for j in range(i + 1, i + h + 1):
                hh.step(sensor_T[j])
            pred = hh.current_cap()
        errs.append((pred - meas_cap[i + h]) ** 2)
    return float(np.sqrt(np.mean(errs))) if errs else None


def eval_model_a(name, cap_model, model_levels, sensor_T, meas_cap, t, levels):
    """口径 a: 全轨迹 cap 路径回放 + 事件级指标 + future-h RMSE。"""
    lv = [r["cap_pct"] for r in levels]
    meas_idx = assign_level(meas_cap, lv)
    if cap_model == "persistence":
        pred_cap = np.full_like(meas_cap, meas_cap[0])
    elif cap_model == "step":
        pred_cap = step_path(model_levels, sensor_T)
    else:
        pred_cap = hyst_path(model_levels, sensor_T, meas_cap[0])
    pred_idx = assign_level(pred_cap, lv)
    rmse = float(np.sqrt(np.mean((pred_cap - meas_cap) ** 2)))
    acc = float(np.mean(pred_idx == meas_idx))
    md, mu = detect_events(meas_idx, t)
    pd, pu = detect_events(pred_idx, t)
    fh = {str(h): future_h_rmse(cap_model, sensor_T, meas_cap, model_levels, h)
          for h in HORIZONS}
    fh = {k: (round(v, 3) if v is not None else None) for k, v in fh.items()}
    return {"level_accuracy": round(acc, 4), "cap_rmse_pp": round(rmse, 3),
            "future_h_rmse_pp": fh,
            "throttle_event": event_prf(pd, md),
            "recovery_event": event_prf(pu, mu)}


# ---------------- 口径 b: RC 预测温度完整管线 (已知动作序列重放) ----------------
def phase_gear(p, meta):
    """phase → 挡位 (sleep_ms 口径, -1=暂停): 加热/on 段按负载类型,
    off/cool 段一律暂停 (NPU 0W)。phase 显式 gear 字段优先 (T5 多挡位
    切换序列逐段标注, h2 实验 A)。"""
    name = p["name"]
    kind = meta.get("kind", "npu_max")
    if "gear" in p:
        return int(p["gear"])
    # 注意: settle/obs/cap_wait/stabilize 等停载段旧口径按 MAX 入热
    # (历史特征近似, M3 残差模型在此口径下拟合并自洽补偿); 改为 -1
    # 须全链重拟合重验收, 冻结阶段不改 (h2 同口径采集保持一致)。
    # observe 仅新 cpu_paced kind 使用 (无 legacy 拟合依赖)。
    if name.startswith("off_") or name in ("cool", "pre_cool", "observe"):
        return -1
    if kind == "paced":
        return int(meta.get("params", {}).get("sleep_ms", 0))
    if kind == "cpu_load":
        return -1  # 非推理负载: NPU 暂停, 入热走前台 pc
    return 0  # npu_max heat / alternating on_r → 满速


def actions_in_window(meta, t0, horizon):
    """按真实 phases 构造 [t0, t0+horizon] 的已知动作序列 [(挡位, 秒), ...]。
    窗口起点在 phase 中间时从中间截断; 超出末 phase 的剩余时间按暂停。"""
    acts = []
    cursor = t0
    for p in sorted(meta.get("phases", []), key=lambda x: x["start"]):
        s, e = max(p["start"], t0), min(p["end"], t0 + horizon)
        if e <= cursor:
            continue
        if s > cursor:
            acts.append((-1, s - cursor))  # phase 间隙按暂停
        acts.append((phase_gear(p, meta), e - max(s, cursor)))
        cursor = e
        if cursor >= t0 + horizon:
            break
    if cursor < t0 + horizon:
        acts.append((-1, t0 + horizon - cursor))
    return acts


def fg_timeline_in_window(meta, t0, horizon, base_pc, load_pc):
    """前台等效入热时变 timeline (1s 网格, 长度 horizon+1, 评审 P1 §6.2):
    cpu_load 轨迹的 load_pc (busy-loop) 仅在 heat 段生效, cool/off/pre_cool
    回落到 base_pc (亮屏基线近似, keep_awake 全程存在)。旧版整轨固定
    6W 把停载冷却段仍当 CPU 满载, 系统性高估 T4 冷却段温度/降频。
    非 cpu_load 轨迹前台恒定 (返回全 base_pc, 与标量口径等价)。
    网格语义与 estimate_sequence 动作 timeline 一致: tl[k] = [k,k+1) 功率。"""
    L = int(round(horizon)) + 1
    tl = np.full(L, float(base_pc))
    if load_pc is None:
        return tl
    # fg_load 显式标记 (h2 实验 C cpu_paced: act+observe 段前台负载);
    # 旧 cpu_load 轨迹仅 heat 段生效 (向后兼容)。
    kind = meta.get("kind")
    for p in meta.get("phases", []):
        active = (p.get("fg_load") if kind == "cpu_paced"
                  else (kind == "cpu_load" and p["name"] == "heat"))
        if not active:
            continue
        s = max(p["start"], t0) - t0
        e = min(p["end"], t0 + horizon) - t0
        i0, i1 = int(round(max(s, 0.0))), min(L, int(round(e)))
        if i1 > i0:
            tl[i0:i1] = float(load_pc)
    return tl


def npu_w_for_kind(meta, gear_w):
    kind = meta.get("kind", "npu_max")
    params = meta.get("params", {})
    if kind == "paced":
        return gear_w.get(params.get("sleep_ms", 0), gear_w.get(0, 12.58))
    if kind == "cpu_load":
        return 0.0
    return gear_w.get(0, 12.58)  # npu_max / alternating on


def power_elapsed_at(meta, ti):
    """ti 时刻前连续高功率时长 (s)。交替轨迹按 on 段链累计 (off 清零);
    持续负荷轨迹 (npu_max/paced/cpu_load) 按 heat 起点累计。"""
    phases = meta.get("phases", [])
    if meta.get("kind") == "alternating":
        cur = 0.0
        for p in sorted(phases, key=lambda x: x["start"]):
            if p["name"].startswith("on_") and p["start"] <= ti:
                cur += min(p["end"], ti) - p["start"]
            elif p["name"].startswith("off_") and p["start"] < ti:
                cur = 0.0
        return cur
    heat = next((p for p in phases if p["name"] == "heat"), None)
    return max(0.0, ti - heat["start"]) if heat else float("inf")


def eval_model_b(predictor, sch, d, mask, meas_cap, levels, meta, gear_w,
                 pc=1.0, pg=0.5, stride=10, dyn_state_init=None):
    """口径 b 端到端 (已知动作序列): 仅用 i 时刻状态 + 按 phases 重放的真实
    未来动作序列 (启停/冷却功率切换) 经 RC 预测温度 → 状态机。
    每 horizon: cap RMSE / 温度 RMSE / 降频事件 P/R/F1 (窗口内匹配);
    峰值残差 e_H = max_[0,H] 实测 quiet - max_[0,H] 预测 quiet (按 horizon
    分别标定, 供 throttle_probability 的 sigma)。raw 残差/事件计数返回供
    跨轨迹池化 (不写入报告)。"""
    t = d["uptime"][mask]
    quiet = d["quiet"][mask]
    skin = d["skin"][mask]
    cpuss = d["cpuss_max"][mask]
    # 预测初态用因果 ZOH 温度 (仅历史样本, 不用未来观测, 评审 P0-3);
    # 未来温度真值 (quiet[i:i+h]) 仍用离线插值。
    quiet_c = d["quiet_zoh"][mask]
    skin_c = d["skin_zoh"][mask]
    cpuss_c = d["cpuss_max_zoh"][mask]
    # GPU 热点: 新探针采集 gpuss 时用实测; 旧轨迹缺列回退 skin (标注)。
    has_gpuss = "gpuss" in d and np.all(np.isfinite(d["gpuss"][mask]))
    gpuss = d["gpuss"][mask] if has_gpuss else skin
    gpuss_c = d["gpuss_zoh"][mask] if has_gpuss else skin_c
    mc = meas_cap
    N = len(t)
    # cpu_load: busy-loop 入热仅 heat 段 (6W), cool 段回落亮屏基线 pc
    # (评审 §6.2: 旧版整轨固定 6W 含停载冷却段)。其余轨迹前台恒定。
    load_pc = 6.0 if meta.get("kind") == "cpu_load" else None
    theta = sch.theta
    lv = [r["cap_pct"] for r in levels]
    meas_idx = assign_level(mc, lv)
    max_h = max(HORIZONS)
    errs = {h: [] for h in HORIZONS}
    temp_sq = {h: [] for h in HORIZONS}
    peak_resid = {h: [] for h in HORIZONS}
    events = {h: {"n_pred": 0, "n_meas": 0, "n_matched": 0, "errs": []}
              for h in HORIZONS}
    temp_resid = []
    calib = {h: [] for h in HORIZONS}  # (p, y) 概率校准样本 (评审 P0-2)
    for i in range(0, N - max_h, stride):
        state = (float(cpuss_c[i]), float(gpuss_c[i]), float(quiet_c[i]))
        for h in HORIZONS:
            # 每 horizon 独立预测 (评审 §二: 旧版先预测 60s 再截取前
            # 5/15/30s; 因果门控下前缀虽逐位一致, 概率仍须按各自
            # horizon 的 canonical 前缀计算)。
            acts = actions_in_window(meta, float(t[i]), float(h))
            pc_tl = fg_timeline_in_window(meta, float(t[i]), float(h),
                                          pc, load_pc) if load_pc is not None else None
            m = predictor.estimate_sequence(
                sch, state, pc, pg, theta, acts, horizon=float(h), dt=1.0,
                init_cap=float(mc[i]), gear_w=gear_w, recovery_horizon=0.0,
                power_elapsed_s=power_elapsed_at(meta, t[i]), pc_timeline=pc_tl,
                dyn_state_init=dyn_state_init)
            caps = np.asarray(m["cap_path"])
            sensor = np.asarray(m["sensor_path"])
            pred_idx = assign_level(caps, lv)
            errs[h].append((caps[h] - mc[i + h]) ** 2)
            # 逐点温度误差 (quiet 域, 预测传感器温度 vs 实测 quiet)
            temp_sq[h].extend(((sensor - quiet[i:i + h + 1]) ** 2).tolist())
            # 峰值残差 e_H: 整段至少越线一次的风险用峰值误差标定,
            # 而非单点残差 (评审 §5)。
            peak_resid[h].append(float(np.max(quiet[i:i + h + 1])
                                       - np.max(sensor)))
            # 端到端事件级: 预测窗口 [i, i+h] 内降档 vs 实测同窗口降档
            pd, _ = detect_events(pred_idx, t[i:i + h + 1])
            md, _ = detect_events(meas_idx[i:i + h + 1], t[i:i + h + 1])
            m_ev, merrs, _ = match_events(pd, md)
            ev = events[h]
            ev["n_pred"] += len(pd)
            ev["n_meas"] += len(md)
            ev["n_matched"] += m_ev
            ev["errs"].extend(merrs)
            calib[h].append((float(m["throttle_probability"]),
                             1.0 if md else 0.0))
            # 兼容旧口径: 60s 端点单点残差 (与峰值残差分开记录, 不混用)
            if h == max_h:
                temp_resid.append(float(m["t2_path"][h]) - float(quiet[i + h]))
    fh = {str(h): (round(float(np.sqrt(np.mean(v))), 3) if v else None)
          for h, v in errs.items()}
    trmse = {str(h): (round(float(np.sqrt(np.mean(v))), 4) if v else None)
             for h, v in temp_sq.items()}
    resid_std = float(np.std(temp_resid)) if temp_resid else None
    ev_sum = {}
    for h in HORIZONS:
        ev = events[h]
        p = ev["n_matched"] / ev["n_pred"] if ev["n_pred"] else (
            1.0 if ev["n_meas"] == 0 else 0.0)
        r = ev["n_matched"] / ev["n_meas"] if ev["n_meas"] else (
            1.0 if ev["n_pred"] == 0 else 0.0)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        ev_sum[str(h)] = {"precision": round(p, 4), "recall": round(r, 4),
                          "f1": round(f1, 4), "n_pred": ev["n_pred"],
                          "n_meas": ev["n_meas"], "n_matched": ev["n_matched"],
                          "timing_err_s": round(float(np.mean(ev["errs"])), 3)
                          if ev["errs"] else None}
    return {"future_h_rmse_pp": fh,
            "temp_rmse_by_horizon_C": trmse,
            "throttle_event_by_horizon": ev_sum,
            "temp_residual_std_C": round(resid_std, 4) if resid_std is not None else None,
            "n_eval": len(temp_resid),
            "protocol": "known_action_sequence",
            "prob_calibration": {str(h): brier_stats(calib[h]) for h in HORIZONS},
            "gpu_hotspot_source": "gpuss" if has_gpuss else "skin_fallback",
            "fg_power": ({"pc_base": pc, "pc_load": load_pc, "pg": pg,
                          "source": "phase_replay+fixed_approx"}
                         if load_pc is not None else
                         {"pc": pc, "pg": pg, "source": "fixed_approx"})}, \
        {"peak_resid": peak_resid, "events": events, "calib": calib}


def eval_action_ranking(predictor, sch, d, mask, meas_cap, meta, gear_w,
                        pc=1.0, pg=0.5):
    """动作排序准确率: 交替启停轨迹 (T3) 每轮 on(MAX)/off(暂停) 构成天然动作对。
    预测排序 (compare_actions 反事实增量) vs 实测排序; 实测用档位化后相对
    自身初始档的最大回撤。MAX 效应窗口 = [on_start, off_start+LAG] (含热传播
    滞后归属), 暂停效应窗口 = [off_start+LAG, off_end+LAG] (排除继承的滞后
    限频); 回撤无差异的轮次不计入。"""
    phases = meta.get("phases", [])
    t = d["uptime"][mask]
    quiet, skin, cpuss = d["quiet"][mask], d["skin"][mask], d["cpuss_max"][mask]
    # 初态用因果 ZOH 温度 (评审 P0-3)。
    quiet_c, skin_c, cpuss_c = (d["quiet_zoh"][mask], d["skin_zoh"][mask],
                                d["cpuss_max_zoh"][mask])
    theta = sch.theta
    w_max = gear_w.get(0, 12.58)
    lv = [r["cap_pct"] for r in predictor.levels]
    mc_lvl = np.array(lv)[assign_level(meas_cap, lv)]
    correct, n = 0, 0
    for p_on in phases:
        if not p_on["name"].startswith("on_"):
            continue
        r = p_on["name"][3:]
        p_off = next((p for p in phases if p["name"] == f"off_{r}"), None)
        if p_off is None:
            continue
        ion = np.where((t >= p_on["start"]) & (t <= p_off["start"] + ACTION_LAG_S))[0]
        ioff = np.where((t >= p_off["start"] + ACTION_LAG_S)
                        & (t <= p_off["end"] + ACTION_LAG_S))[0]
        if len(ion) < 2 or len(ioff) < 2:
            continue
        # 档位化后相对各窗口自身初始档的最大回撤; 消除初态继承与抖动混杂。
        drop_on = float(mc_lvl[ion[0]] - np.min(mc_lvl[ion]))
        drop_off = float(mc_lvl[ioff[0]] - np.min(mc_lvl[ioff]))
        if abs(drop_on - drop_off) < 0.5:
            continue  # 实测回撤无差异, 无排序信息
        i0 = int(np.where(t >= p_on["start"])[0][0])
        state = thermal_state_at(d, mask, i0)  # 统一 gpuss 优先 (评审 §9.2)
        horizon = float(p_on["end"] - p_on["start"]) + ACTION_LAG_S
        ranked = predictor.compare_actions(
            sch, state, pc, pg, theta, [("MAX", w_max), ("pause", 0.0)],
            horizon=horizon, init_cap=float(meas_cap[i0]))
        pos = {r_["name"]: k for k, r_ in enumerate(ranked)}
        pred_max_worse = pos["MAX"] > pos["pause"]
        obs_max_worse = drop_on > drop_off
        correct += int(pred_max_worse == obs_max_worse)
        n += 1
    if not n:
        return None
    return {"action_ranking_accuracy": round(correct / n, 4), "n_pairs": n}


def eval_ranking_trials(predictor, sch, rank_trajs, gear_w, pc=1.0, pg=0.5,
                        match_tol_C=0.15, lag_s=ACTION_LAG_S,
                        tps_map=None, risk_eps=0.10,
                        power_elapsed_s=0.0, dyn_state_init=None):
    """多挡位排序 (评审 §6.3): perf_rank_* 匹配初态+随机化顺序重复试验。
    配对判据: |Δact 起始 quiet|≤match_tol 且同初始档; 实测严重度=
    [act_start, act_end+lag] 内相对初始档最大回撤 (含热传播滞后);
    预测严重度=各 trial 自身初态 estimate 的反事实增量债务 (同
    compare_actions 排序键: debt, -TTT, -margin)。实测回撤差<0.5pp
    或预测键全同 → 无排序信息不计。
    第五轮评审新增: ①简单挡位功率排序 baseline (同 pairs 对照,
    证明排序任务本身区分度有限); ②风险约束最优安全动作选择
    (a*=argmax TPS s.t. P(降档)≤ε, 模型价值在于定安全边界而非排序):
    Unsafe Action Rate / Missed Opportunity / Oracle Throughput Regret,
    oracle=实测安全集中最快挡, 另对照 always-fastest  naive 策略。
    tps_map={sleep_ms: 实测 tok/s} 给定时才计算安全动作指标。"""
    lv = [r["cap_pct"] for r in predictor.levels]

    def sev_key(m):
        ttt, mar = m["time_to_throttle"], m["thermal_margin"]
        return (m["incremental_debt"],
                -(ttt if ttt is not None else float("inf")),
                -(mar if mar is not None else float("inf")))

    trials = []
    quality_excluded = []
    n_exploratory = 0
    for csv_path, ph_path in rank_trajs:
        d, mask, meta = load_traj(csv_path, ph_path)
        # Phase 0.3 数据有效性: 硬排除无效试验, 无执行记录标探索性。
        q = trial_quality(meta, d, mask, predictor.levels)
        if not q["valid"]:
            quality_excluded.append({"name": meta.get("name"),
                                     "flags": q["flags"]})
            continue
        n_exploratory += int(q["exploratory_only"])
        act = next((p for p in meta["phases"]
                    if p["name"].startswith("act_")), None)
        if act is None:
            continue
        t = d["uptime"][mask]
        mc = d["cap_pct"][mask]
        mc_lvl = np.array(lv)[assign_level(mc, lv)]
        iw = np.where((t >= act["start"]) & (t <= act["end"] + lag_s))[0]
        i0 = int(np.where(t >= act["start"])[0][0])
        if len(iw) < 2:
            continue
        drop = float(mc_lvl[iw[0]] - np.min(mc_lvl[iw]))
        state = thermal_state_at(d, mask, i0)
        gear = int(meta["params"]["sleep_ms"])
        # 真实试验语义 (第五轮 P0): act 段持续动作 + 停载观察 lag 段,
        # 非全程持续 75s; act 时长用采集记录的真实相位时长。
        act_s = float(act["end"] - act["start"])
        m = predictor.estimate_sequence(
            sch, state, pc, pg, sch.theta, [(gear, act_s), (-1, lag_s)],
            horizon=act_s + lag_s, init_cap=float(mc[i0]), gear_w=gear_w,
            power_elapsed_s=power_elapsed_s, dyn_state_init=dyn_state_init)
        trials.append({"name": meta["name"], "gear": gear,
                       "t0_C": round(state[2], 3),
                       "cap0": float(mc_lvl[i0]), "drop_pp": drop,
                       "act_s": round(act_s, 2),
                       "quality_flags": q["flags"],
                       "exploratory_only": q["exploratory_only"],
                       "state": [round(state[0], 3), round(state[1], 3),
                                 round(state[2], 3)],
                       "debt_s": round(m["incremental_debt"], 4),
                       "min_cap": m["min_cap"], "ttt": m["time_to_throttle"],
                       "p_throttle": round(m["throttle_probability"], 4),
                       "_key": sev_key(m)})
    # 有效 pair 列表只生成一次 (第六轮评审 §7.4): 所有策略共用同一
    # 分母; 预测键并列单独报告弃权率, 不再静默跳过致分母不一致。
    valid_pairs = []
    for a in range(len(trials)):
        for b in range(a + 1, len(trials)):
            ta, tb = trials[a], trials[b]
            if ta["gear"] == tb["gear"]:
                continue
            if abs(ta["t0_C"] - tb["t0_C"]) > match_tol_C or ta["cap0"] != tb["cap0"]:
                continue
            if abs(ta["drop_pp"] - tb["drop_pp"]) < 0.5:
                continue
            valid_pairs.append((ta, tb))
    correct = n_tie = 0
    pairs = []
    for ta, tb in valid_pairs:
        tied = ta["_key"] == tb["_key"]
        ok = (not tied) and ((ta["_key"] > tb["_key"]) == (ta["drop_pp"] > tb["drop_pp"]))
        correct += int(ok)
        n_tie += int(tied)
        pairs.append({"a": ta["name"], "b": tb["name"],
                      "d_temp_C": round(abs(ta["t0_C"] - tb["t0_C"]), 3),
                      "pred_tie": bool(tied), "pred_correct": bool(ok)})
    n = len(valid_pairs)
    for tr in trials:
        tr.pop("_key", None)
    out = {"n_trials": len(trials), "n_pairs": n, "match_tol_C": match_tol_C,
           "n_pred_ties": n_tie,
           "tie_abstain_rate": round(n_tie / n, 4) if n else 0.0,
           "data_quality": {
               "n_excluded": len(quality_excluded),
               "excluded": quality_excluded,
               "n_exploratory_only": n_exploratory,
               "note": "无执行记录的历史试验仅供探索性开发 (Phase 0.3)"},
           "trials": trials, "pairs": pairs}
    if n:
        out["action_ranking_accuracy"] = round(correct / n, 4)
        # 简单功率排序 baseline: 同一有效 pair 列表, 按标定等效入热
        # 排序 (第六轮: 不用 sleep_ms 数值 — 暂停编码 -1 会排错;
        # 入热越高越严重)。acc 相同则排序任务本身无区分度。
        bc = 0
        for ta, tb in valid_pairs:
            wa = gear_w.get(ta["gear"], 0.0)
            wb = gear_w.get(tb["gear"], 0.0)
            pred_worse = wa > wb
            bc += int(pred_worse == (ta["drop_pp"] > tb["drop_pp"]))
        out["power_sort_baseline"] = {
            "action_ranking_accuracy": round(bc / n, 4), "n_pairs": n,
            "note": "按标定等效入热 W 排序 (高功率=更严重), 无热模型, 同分母"}
    # 风险约束安全动作选择 (第六轮评审 §7 重写):
    # ①统一参考初态: 批内各 trial 初态均值, 全部候选在同一 x_ref 下
    #   预测 (真实调度器同一时刻只有一个当前状态); 初态匹配误差显式
    #   报告, 指标定位为离线近似决策评价。
    # ②暂停显式入候选: 不再 fallback 静默记安全; 全候选不可行时
    #   显式 infeasible (pick=None), 报告 feasible_action_count /
    #   infeasible_state_rate / pause_rate / predicted_pause_risk /
    #   incremental_throttle_risk (P_a - P_pause, 反事实增量)。
    # ③有效吞吐 G(a)=TPS(a)·1[a 实测安全]: 违约策略吞吐记 0,
    #   regret 用 G 计算 (旧版 naive 违约仍记满吞吐致 regret=0 偏差)。
    if tps_map and trials:
        batches = {}
        for tr in trials:
            batches.setdefault(tr["name"].split("_g")[0], []).append(tr)
        eps = float(risk_eps)
        cands = sorted(gear_w.keys()) + [-1]  # 风险表含暂停与全部标定挡位
        # 决策/oracle/baseline 只用有实测安全标签的挡位+暂停: 未测挡位
        # 无法验证有效吞吐 (预测安全≠实测安全), 单独报告不静默计入。
        measured_gears = sorted({tr["gear"] for tr in trials})
        dec_cands = measured_gears + [-1]
        det = []
        unsafe_n = missed_n = infeas_n = pause_n = nb = 0
        regret_sum = raw_regret_sum = 0.0
        naive_unsafe_n = 0
        feas_counts, pause_risks = [], []
        fixed = {g: {"unsafe_n": 0, "regret_sum": 0.0, "eff_tps_sum": 0.0}
                 for g in measured_gears}
        for bname, btrials in sorted(batches.items()):
            ref_state = tuple(float(np.mean([tr["state"][k] for tr in btrials]))
                              for k in range(3))
            ref_act_s = float(np.mean([tr["act_s"] for tr in btrials]))
            match_err = max(abs(tr["state"][2] - ref_state[2]) for tr in btrials)
            cand_meas = {tr["gear"]: tr for tr in btrials}
            tps = {g: float(tps_map.get(g, 0.0)) for g in cands}
            tps[-1] = 0.0
            # 同一参考初态下预测全部候选 (含暂停)。
            pmap = {}
            for g in cands:
                acts = [(g, ref_act_s), (-1, lag_s)]
                mg = predictor.estimate_sequence(
                    sch, ref_state, pc, pg, sch.theta, acts,
                    horizon=ref_act_s + lag_s, init_cap=btrials[0]["cap0"],
                    gear_w=gear_w, power_elapsed_s=power_elapsed_s,
                    dyn_state_init=dyn_state_init)
                pmap[g] = round(mg["throttle_probability"], 4)
            pred_safe = [g for g in dec_cands if pmap[g] <= eps]
            meas_safe = [g for g, tr in cand_meas.items() if tr["drop_pp"] < 0.5]
            model_pick = max(pred_safe, key=lambda g: tps[g]) if pred_safe else None
            oracle_pick = max(meas_safe, key=lambda g: tps[g]) if meas_safe else None
            naive_pick = max(dec_cands, key=lambda g: tps[g])  # always-fastest(实测集)
            # 有效吞吐: 违约 (实测不安全) 记 0; infeasible 记 0。
            eff = (tps[model_pick]
                   if model_pick is not None and model_pick in meas_safe else 0.0)
            orc_tps = tps[oracle_pick] if oracle_pick is not None else 0.0
            regret = (orc_tps - eff) / orc_tps if orc_tps > 0 else 0.0
            raw_regret = ((orc_tps - (tps[model_pick] if model_pick is not None else 0.0))
                          / orc_tps if orc_tps > 0 else 0.0)
            unsafe = model_pick is not None and model_pick != -1 \
                and model_pick not in meas_safe
            missed = orc_tps > eff
            unsafe_n += int(unsafe)
            missed_n += int(missed)
            infeas_n += int(model_pick is None)
            pause_n += int(model_pick == -1)
            regret_sum += regret
            raw_regret_sum += raw_regret
            naive_unsafe_n += int(naive_pick not in meas_safe)
            feas_counts.append(len(pred_safe))
            pause_risks.append(pmap[-1])
            nb += 1
            for g, st in fixed.items():
                g_safe = g in meas_safe
                g_eff = tps[g] if g_safe else 0.0
                st["unsafe_n"] += int(not g_safe)
                st["eff_tps_sum"] += g_eff
                st["regret_sum"] += (orc_tps - g_eff) / orc_tps if orc_tps > 0 else 0.0
            det.append({"batch": bname, "risk_eps": eps,
                        "ref_state": [round(v, 3) for v in ref_state],
                        "ref_act_s": round(ref_act_s, 2),
                        "init_match_err_C": round(match_err, 3),
                        "pause_measured": -1 in cand_meas,
                        "p_throttle": {str(g): pmap[g] for g in cands},
                        "incremental_risk": {str(g): round(pmap[g] - pmap[-1], 4)
                                             for g in cands},
                        "feasible_action_count": len(pred_safe),
                        "predicted_safe_unmeasured": [g for g in cands
                                                      if g not in dec_cands
                                                      and pmap[g] <= eps],
                        "meas_safe_gears": sorted(meas_safe),
                        "model_pick": model_pick, "oracle_pick": oracle_pick,
                        "naive_pick": naive_pick,
                        "infeasible": model_pick is None,
                        "unsafe": bool(unsafe), "missed_opportunity": bool(missed),
                        "effective_tps": round(eff, 3),
                        "throughput_regret": round(regret, 4),
                        "raw_throughput_regret": round(raw_regret, 4)})
        out["safe_action_selection"] = {
            "risk_eps": eps, "n_batches": nb,
            "offline_approx_decision_eval": True,
            "candidates": cands,
            "decision_candidates": dec_cands,
            "unsafe_action_rate": round(unsafe_n / nb, 4),
            "missed_opportunity_rate": round(missed_n / nb, 4),
            "infeasible_state_rate": round(infeas_n / nb, 4),
            "pause_rate": round(pause_n / nb, 4),
            "mean_feasible_action_count": round(float(np.mean(feas_counts)), 3),
            "mean_predicted_pause_risk": round(float(np.mean(pause_risks)), 4),
            "oracle_throughput_regret": round(regret_sum / nb, 4),
            "raw_throughput_regret": round(raw_regret_sum / nb, 4),
            "naive_always_fastest_unsafe_rate": round(naive_unsafe_n / nb, 4),
            "fixed_gear_baselines": {
                str(g): {"unsafe_rate": round(st["unsafe_n"] / nb, 4),
                         "mean_effective_tps": round(st["eff_tps_sum"] / nb, 3),
                         "effective_throughput_regret": round(st["regret_sum"] / nb, 4)}
                for g, st in fixed.items()},
            "tps_map": {str(g): t for g, t in tps_map.items()},
            "batches": det,
            "note": "统一参考初态 (批内均值) 下预测全候选含暂停; "
                    "a*=argmax TPS s.t. P≤ε, 无可行解显式 infeasible; "
                    "G(a)=TPS·1[实测安全], regret 用有效吞吐; "
                    "incremental_risk=P_a-P_pause (反事实增量, C3 接口)"}
    return out


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=os.path.join(RESULTS, "perf_headroom_params.json"))
    ap.add_argument("--test-glob", nargs="+",
                    default=[os.path.join(DATA, p) for p in DEV_TRAJ_PATTERNS],
                    help="测试轨迹 glob (可多个; 默认开发集 h1+v2 白名单)")
    ap.add_argument("--dp", default=os.path.join(RESULTS, "dual_params.json"))
    ap.add_argument("--gears", default=os.path.join(RESULTS, "pace_v3_gears_npu_gears.json"))
    ap.add_argument("--redline", type=float, default=45.0)
    ap.add_argument("--no-rc", action="store_true", help="跳过口径 b (RC 完整管线)")
    ap.add_argument("--rank-glob", default=os.path.join(DATA, "perf_rank_*_phases.json"),
                    help="多挡位排序试验 (run_perf_ranking.py 产出)")
    ap.add_argument("--tps-json", default=os.path.join(RESULTS, "efficiency_sweep_214243.json"),
                    help="实测挡位 TPS 表 (安全动作选择评价用; 缺失则跳过)")
    ap.add_argument("--risk-eps", type=float, default=0.10,
                    help="安全动作选择风险容忍度 P(降档)≤ε")
    ap.add_argument("--freeze", action="store_true",
                    help="冻结模型: 不写回 selected_model/残差标定 (held-out 评估)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "perf_model_comparison.json"))
    args = ap.parse_args()

    params = ph.load_params(args.params)
    levels = params["levels"]
    models = params.get("models", {})
    quiet_levels = models.get("quiet", {}).get("levels", levels)
    skin_levels = models.get("skin", {}).get("levels", levels)
    sel_sensor = params["sensor"]

    test_trajs = []
    for pat in args.test_glob:
        test_trajs += discover_test_trajs(pat)
    if not test_trajs:
        raise SystemExit(f"未找到独立测试轨迹 ({args.test_glob}); 先运行 run_perf_trajectories.py")
    print(f"[validate_models] 独立测试轨迹 {len(test_trajs)} 条; 标定传感器={sel_sensor}", flush=True)

    # 模型动物园定义 (口径 a)
    zoo_a = [
        ("Persistence", "persistence", levels),
        ("Quiet-Step", "step", quiet_levels),
        ("Skin-Step", "step", skin_levels),
        ("Quiet-Hysteresis", "hyst", quiet_levels),
        ("Skin-Hysteresis", "hyst", skin_levels),
    ]

    # RC 管线 (口径 b) 可选
    sch = predictor = gear_w = None
    if not args.no_rc and os.path.exists(args.dp):
        from scheduler import Scheduler
        with open(args.dp) as f:
            dp = json.load(f)
        sch = Scheduler(dp, args.redline, horizon=float(max(HORIZONS)))
        predictor = ph.CpuPerformanceCeilingPredictor(params)
        gear_w = {0: 12.58, 5: 7.78, 10: 4.82, 20: 3.99, 40: 3.46, 80: 1.83}
        if os.path.exists(args.gears):
            with open(args.gears) as f:
                gear_w = {g["sleep_ms"]: float(g["equivalent_W"])
                          for g in json.load(f)["gears"]}

    per_traj = []
    agg_a = {name: [] for name, _, _ in zoo_a}
    agg_b = []
    raw_b = []  # 跨轨迹池化: 峰值残差 raw + 事件计数 (不写入报告)
    for csv_path, ph_path in test_trajs:
        d, mask, meta = load_traj(csv_path, ph_path)
        t = d["uptime"][mask]
        meas_cap = d["cap_pct"][mask]
        name = meta.get("name", os.path.basename(csv_path))
        print(f"\n[validate_models] === {name} (n={int(mask.sum())}, kind={meta.get('kind')}) ===",
              flush=True)
        rec = {"name": name, "kind": meta.get("kind"), "n": int(mask.sum()),
               "start_temp_C": meta.get("start_temp_C"), "models_a": {}}
        for mname, cap_model, mlevels in zoo_a:
            sensor_T = d["quiet"][mask] if mname.startswith("Quiet") or mname == "Persistence" \
                else d["skin"][mask]
            res = eval_model_a(mname, cap_model, mlevels, sensor_T, meas_cap, t, levels)
            rec["models_a"][mname] = res
            agg_a[mname].append(res)
            te = res["throttle_event"]
            print(f"  {mname:18s} acc={res['level_accuracy']:.3f} rmse={res['cap_rmse_pp']:5.2f}pp "
                  f"event P/R/F1={te['precision']:.2f}/{te['recall']:.2f}/{te['f1']:.2f} "
                  f"(n_meas={te['n_meas']})", flush=True)
        if predictor is not None:
            rb, raw = eval_model_b(predictor, sch, d, mask, meas_cap, levels, meta, gear_w)
            rec["model_b"] = rb
            agg_b.append(rb)
            raw_b.append(raw)
            ev15 = rb["throttle_event_by_horizon"].get("15", {})
            print(f"  {'HeatInfer-Full(b)':18s} future-h RMSE={rb['future_h_rmse_pp']} "
                  f"tempRMSE={rb['temp_rmse_by_horizon_C']} "
                  f"event15 P/R/F1={ev15.get('precision')}/{ev15.get('recall')}/{ev15.get('f1')} "
                  f"resid_std(endpoint60)={rb['temp_residual_std_C']}°C", flush=True)
            if meta.get("kind") == "alternating":
                ar = eval_action_ranking(predictor, sch, d, mask, meas_cap, meta, gear_w)
                if ar:
                    rec["action_ranking"] = ar
                    print(f"  {'action-ranking':18s} accuracy={ar['action_ranking_accuracy']:.3f} "
                          f"(n_pairs={ar['n_pairs']})", flush=True)
        per_traj.append(rec)

    # 聚合 (按轨迹平均事件级指标)
    def aggregate(results):
        if not results:
            return {}
        keys = results[0].keys()
        out = {}
        for k in keys:
            vals = [r[k] for r in results if isinstance(r.get(k), (int, float))]
            if vals:
                out[k] = round(float(np.mean(vals)), 4)
            elif isinstance(results[0].get(k), dict):
                # 嵌套数值字典 (如 future_h_rmse_pp) 逐键平均
                sub = {}
                for sk in results[0][k]:
                    sv = [r[k][sk] for r in results
                          if isinstance(r.get(k), dict) and isinstance(r[k].get(sk), (int, float))]
                    if sv:
                        sub[sk] = round(float(np.mean(sv)), 4)
                if sub:
                    out[k] = sub
        # 事件级 micro 汇总 (合并所有轨迹事件; 仅口径 a 有事件键)
        for evk in ("throttle_event", "recovery_event"):
            if evk not in results[0]:
                continue
            np_ = sum(r[evk]["n_pred"] for r in results)
            nm = sum(r[evk]["n_meas"] for r in results)
            nmt = sum(r[evk]["n_matched"] for r in results)
            p = nmt / np_ if np_ else (1.0 if nm == 0 else 0.0)
            rc = nmt / nm if nm else (1.0 if np_ == 0 else 0.0)
            f1 = 2 * p * rc / (p + rc) if (p + rc) > 0 else 0.0
            out[evk + "_micro"] = {"precision": round(p, 4), "recall": round(rc, 4),
                                   "f1": round(f1, 4), "n_pred": np_, "n_meas": nm,
                                   "n_matched": nmt}
        return out

    summary_a = {name: aggregate(agg_a[name]) for name, _, _ in zoo_a}
    summary_b = aggregate(agg_b) if agg_b else {}
    # 口径 b 跨轨迹池化: 峰值残差 e_H 按 horizon 分别求 std (样本池化而非
    # 轨迹平均, 避免小样本轨迹权重失真); 事件计数合并求 micro P/R/F1。
    peak_std_map, pooled_events = {}, {}
    if raw_b:
        for h in HORIZONS:
            pool = [x for r in raw_b for x in r["peak_resid"][h]]
            if pool:
                peak_std_map[str(h)] = round(float(np.std(pool)), 4)
            np_ = sum(r["events"][h]["n_pred"] for r in raw_b)
            nm = sum(r["events"][h]["n_meas"] for r in raw_b)
            nmt = sum(r["events"][h]["n_matched"] for r in raw_b)
            errs = [e for r in raw_b for e in r["events"][h]["errs"]]
            p = nmt / np_ if np_ else (1.0 if nm == 0 else 0.0)
            rc = nmt / nm if nm else (1.0 if np_ == 0 else 0.0)
            f1 = 2 * p * rc / (p + rc) if (p + rc) > 0 else 0.0
            pooled_events[str(h)] = {
                "precision": round(p, 4), "recall": round(rc, 4), "f1": round(f1, 4),
                "n_pred": np_, "n_meas": nm, "n_matched": nmt,
                "timing_err_s": round(float(np.mean(errs)), 3) if errs else None}
        summary_b["peak_residual_std_C"] = peak_std_map
        summary_b["throttle_event_by_horizon_micro"] = pooled_events
        # 概率校准池化诊断 (Brier/可靠性曲线, 评审 P0-2; 测试集已参与
        # sigma 标定, 偏乐观, 最终证据需 held-out)。
        summary_b["prob_calibration_pooled"] = {
            str(h): brier_stats([s for r in raw_b for s in r["calib"][h]])
            for h in HORIZONS}
    ar_vals = [r["action_ranking"]["action_ranking_accuracy"] for r in per_traj
               if "action_ranking" in r]
    summary_action = ({"action_ranking_accuracy": round(float(np.mean(ar_vals)), 4),
                       "n_trajectories": len(ar_vals)} if ar_vals else {})
    # 多挡位排序试验 (评审 §6.3: 匹配初态+随机化+重复, 取代单对证据)。
    summary_rank = None
    rank_trajs = discover_test_trajs(args.rank_glob)
    if predictor is not None and rank_trajs:
        tps_map = None
        if os.path.exists(args.tps_json):
            with open(args.tps_json) as f:
                tps_map = {int(g["sleep_ms"]): float(g["tps"])
                           for g in json.load(f)["gears"] if "tps" in g}
        summary_rank = eval_ranking_trials(predictor, sch, rank_trajs, gear_w,
                                           tps_map=tps_map, risk_eps=args.risk_eps)
        print(f"[validate_models] 多挡位排序: {len(rank_trajs)} trials, "
              f"n_pairs={summary_rank['n_pairs']} "
              f"acc={summary_rank.get('action_ranking_accuracy')}", flush=True)
        if "power_sort_baseline" in summary_rank:
            print(f"[validate_models] 功率排序 baseline acc="
                  f"{summary_rank['power_sort_baseline']['action_ranking_accuracy']}",
                  flush=True)
        if "safe_action_selection" in summary_rank:
            sa = summary_rank["safe_action_selection"]
            print(f"[validate_models] 安全动作选择 (ε={sa['risk_eps']}): "
                  f"unsafe={sa['unsafe_action_rate']} "
                  f"missed={sa['missed_opportunity_rate']} "
                  f"regret={sa['oracle_throughput_regret']} "
                  f"infeasible={sa['infeasible_state_rate']} "
                  f"pause_rate={sa['pause_rate']} "
                  f"P_pause={sa['mean_predicted_pause_risk']} "
                  f"naive_unsafe={sa['naive_always_fastest_unsafe_rate']}", flush=True)

    # 温度残差 std → 校准 throttle_probability (写回 params 供预测器使用)。
    # 峰值残差按 horizon 分别标定 (e_H), 预测器 _sigma_for 就近取用;
    # 全局 residual_std_C 仅作无峰值表时的回退 (旧 60s 端点单点口径)。
    resid_std = summary_b.get("temp_residual_std_C")
    if resid_std:
        params["residual_std_C"] = resid_std
    if peak_std_map:
        params["peak_residual_std_C"] = peak_std_map

    # 验收判定: quiet 是否足够 + 迟滞是否有可量化增益
    def f1_of(name):
        return summary_a[name].get("throttle_event_micro", {}).get("f1", 0.0)

    quiet_best = max(f1_of("Quiet-Step"), f1_of("Quiet-Hysteresis"))
    skin_best = max(f1_of("Skin-Step"), f1_of("Skin-Hysteresis"))
    quiet_sufficient = quiet_best >= skin_best - 0.02
    hyst_gain_quiet = f1_of("Quiet-Hysteresis") - f1_of("Quiet-Step")
    hyst_gain_skin = f1_of("Skin-Hysteresis") - f1_of("Skin-Step")
    persistence_f1 = f1_of("Persistence")
    best_step = max(f1_of("Quiet-Step"), f1_of("Skin-Step"))
    complexity_justified = max(hyst_gain_quiet, hyst_gain_skin) > 0.02 or \
        max(quiet_best, skin_best) > persistence_f1 + 0.02

    verdict = {
        "quiet_sufficient": bool(quiet_sufficient),
        "quiet_best_event_f1": round(quiet_best, 4),
        "skin_best_event_f1": round(skin_best, 4),
        "hysteresis_gain_quiet_f1": round(hyst_gain_quiet, 4),
        "hysteresis_gain_skin_f1": round(hyst_gain_skin, 4),
        "persistence_event_f1": round(persistence_f1, 4),
        "complexity_justified": bool(complexity_justified),
        "recommended_sensor": "quiet" if quiet_sufficient else "skin",
        "residual_std_C": resid_std,
        "peak_residual_std_C": peak_std_map or None,
        "note": "事件级 (cap 降档转移) 独立测试轨迹泛化; quiet 不劣于 skin 则接受 quiet 主路径; "
                "口径 a=实测温度映射验证, 口径 b=端到端提前预测 (含每 horizon 事件级指标); "
                "测试轨迹已参与模型选择/残差校准, 论文需另采 held-out 轨迹",
    }

    # 最终模型选择 (纯预测竞争): 推荐传感器候选中按事件 micro-F1 降序,
    # 并列按平均 cap RMSE 升序; 写回 params 的 selected_model/selection_evidence。
    rec_sensor = verdict["recommended_sensor"]
    cands = [n for n, _, _ in zoo_a if n.lower().startswith(rec_sensor)]

    def rank_key(n):
        return (summary_a[n].get("throttle_event_micro", {}).get("f1", 0.0),
                -summary_a[n].get("cap_rmse_pp", 1e9))
    selected_model = max(cands, key=rank_key)
    evidence = {
        "method": "independent_test_event_level",
        "test_trajectories": [r["name"] for r in per_traj],
        "selected_model": selected_model,
        "recommended_sensor": rec_sensor,
        "event_micro_f1": {n: summary_a[n].get("throttle_event_micro", {}).get("f1")
                           for n, _, _ in zoo_a},
        "mean_cap_rmse_pp": {n: summary_a[n].get("cap_rmse_pp") for n, _, _ in zoo_a},
        "verdict": verdict,
    }
    params["selected_model"] = selected_model
    params["selection_evidence"] = evidence
    if args.freeze:
        # held-out 评估: 测试集不参与模型选择/残差标定 (评审 P1),
        # 不写回 params; 报告仍记录诊断性竞争结果供审计。
        print("[validate_models] --freeze: 跳过写回 (held-out 评估, 模型/残差保持冻结)",
              flush=True)
    else:
        try:
            with open(args.params) as f:
                pf = json.load(f)
            pf["selected_model"] = selected_model
            pf["selection_evidence"] = evidence
            if resid_std:
                pf["residual_std_C"] = resid_std
            if peak_std_map:
                pf["peak_residual_std_C"] = peak_std_map
            with open(args.params, "w") as f:
                json.dump(pf, f, indent=2, ensure_ascii=False)
            print(f"[validate_models] 写回 selected_model={selected_model} "
                  f"residual_std_C={resid_std}°C peak_residual_std_C={peak_std_map} "
                  f"→ {args.params}", flush=True)
        except OSError:
            pass

    report = {"selected_sensor_provisional": sel_sensor,
              "selected_model": selected_model,
              "frozen_model_eval": bool(args.freeze),
              "n_test_trajectories": len(test_trajs),
              "horizons_s": HORIZONS, "event_tol_s": EVENT_TOL_S,
              "per_trajectory": per_traj,
              "summary_a_measured_temp": summary_a,
              "summary_b_rc_pipeline": summary_b,
              "summary_action_ranking": summary_action,
              "summary_ranking_multi": summary_rank,
              "verdict": verdict}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n[validate_models] === 汇总 (独立测试轨迹事件级 micro-F1) ===", flush=True)
    for name, _, _ in zoo_a:
        mi = summary_a[name].get("throttle_event_micro", {})
        print(f"  {name:18s} throttle F1={mi.get('f1', 0):.3f} "
              f"P={mi.get('precision', 0):.3f} R={mi.get('recall', 0):.3f} "
              f"(n_meas={mi.get('n_meas', 0)})", flush=True)
    print(f"[validate_models] verdict={verdict}", flush=True)
    print(f"[validate_models] DONE → {args.out}", flush=True)


if __name__ == "__main__":
    main()