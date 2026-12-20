"""无 Root 温控闭环；默认用三源模型，保留旧版功率模型和关闭热控制的模式。

后台 EGL 工作量是 GPU 代理，不是模型推理；默认前台是系统设置页。
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time

import numpy as np
from scipy.linalg import expm

from calibrate_body_rc import BodyRC
from power_model import (BatteryPower, GPU_PEAK_W, QNN_PACE_MAX_MS, QNN_PACE_MODEL,
                         load_csv, compute_power, load_npu_gears, sliding_slope)
from online_rls import OnlineRLS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_MODE = "npu"
PACED_MODE = "npu-pace"
QNN_ROOT = "/data/local/tmp/proj"
PACED_BINARY = f"{QNN_ROOT}/bin/powerserve-heat-pacing"
PACED_PROMPT = "Write a detailed 1000-word description of a city park, beginning with: The park"
NPU_FORECAST_DECAY_S = 8.
NPU_SOURCE_RETAIN_S = 20.
# 只用 npu_htp_usb_000432 标定；在 npu_full_001335 独立验证。
# CPU 增益经 pace_cact_cpu_192045 在 cact 口径下重标（1.5549→1.4282）。
NPU_SOURCE_GAINS = (0.628823576648484, 1.4282, 0.4972, 10.050316555137744)
# 慢环挡位策略：升挡需额外安全裕度，降挡贴近红线触发，两者之间形成死区防乒乓；
# 单步最多升降 1 挡，仅 T2 越红线时允许紧急直降最慢挡；连续多个周期仍无法
# 降温才进入 -1 暂停，最慢运行挡优先于暂停。
PACE_UP_MARGIN_C = 0.35
PACE_DOWN_MARGIN_C = 0.1
PACE_PAUSE_HOT_TICKS = 3
# 干净慢速 RLS：用前馈 Q_in 驱动 theta2 漂移，吸收握持/屏幕/射频/充电等未建模热偏置。
# λ=0.99 → 有效记忆 ~400s（每 4s 更新一次），theta1 锁定离线先验仅 theta2 自适应。
PACE_RLS_LAMBDA = 0.99
PACE_RLS_SETTLE_S = 15.0  # 挡位切换后 τ_q 瞬态保护期


class TotalPowerEMA:
    def __init__(self, tau=6.0):
        self.tau, self.t, self.value = tau, None, None

    def observe(self, t, power):
        for timestamp, watts in zip(t, power):
            if self.t is None:
                self.value = float(watts)
            elif timestamp > self.t:
                alpha = -np.expm1(-(timestamp - self.t) / self.tau)
                self.value += float(alpha * (watts - self.value))
            else:
                continue
            self.t = float(timestamp)
        return self.value


def npu_activity(t, windows):
    """采样前一间隔的跟踪作业占空比做 6 秒 EMA；并发作业按时间并集计算。"""
    merged = []
    for lo, hi in sorted(windows):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    duty = np.zeros(len(t))
    delta = np.diff(t)
    for lo, hi in merged:
        duty[1:] += np.maximum(0, np.minimum(t[1:], hi) - np.maximum(t[:-1], lo)) / delta
    ema = TotalPowerEMA()
    return np.array([ema.observe([ts], [value]) for ts, value in zip(t, np.clip(duty, 0, 1))])


def qnn_job_windows(text, now):
    """未完成作业只累计到当前设备采样点，丢失结束标记时由设备端超时兜底。"""
    starts, ends = {}, {}
    for row in text.splitlines():
        kind, job, *values = row.split()
        if not re.fullmatch(r"[0-9a-f]{32}", job):
            raise ValueError("无效的 QNN 作业编号")
        if kind == "start" and len(values) == 2 and job not in starts:
            start, timeout = map(float, values)
            if not (np.isfinite(start) and start >= 0 and 0 < timeout <= 60):
                raise ValueError("无效的 QNN 作业起始标记")
            starts[job] = (start, start + timeout)
        elif kind == "end" and len(values) == 1 and job in starts and job not in ends:
            end = float(values[0])
            if not np.isfinite(end) or end < starts[job][0]:
                raise ValueError("无效的 QNN 作业结束标记")
            ends[job] = end
        else:
            raise ValueError("无效的 QNN 作业记录")
    return [(start, min(now, ends.get(job, deadline)))
            for job, (start, deadline) in starts.items() if start < now]


def read_npu_activity(device, t):
    try:
        text = shell(device, device.QNN_JOURNAL + 'if test -e "$journal"; then cat "$journal"; fi', timeout=3)
        return float(npu_activity(t, qnn_job_windows(text, t[-1]))[-1])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def npu_path_bases(c2, theta1, horizon):
    """逐秒计算 1 W 初始入热、持续功率、衰减 NPU 功率的板温响应。"""
    retention = 1 - max(theta1, .001) / c2
    a = np.exp(-1 / NPU_SOURCE_RETAIN_S)
    unit_paths = np.zeros((horizon + 1, 3))
    npu_heat = 0.
    for k in range(horizon):
        hotspot_heat = a ** k
        unit_paths[k + 1] = retention * unit_paths[k] + np.array([hotspot_heat, 1 - hotspot_heat, npu_heat]) / c2
        npu_heat = a * npu_heat + (1 - a) * np.exp(-k / NPU_FORECAST_DECAY_S)
    return unit_paths


def gfx_stats(out):
    total = re.search(r"Total frames rendered:\s*(\d+)", out)
    janky = re.search(r"Janky frames:\s*(\d+)", out)
    return (int(total[1]), int(janky[1])) if total and janky else None


def gfx_delta(previous, current):
    if previous is None or current is None:
        return None
    frames, jank = (c - p for p, c in zip(previous, current))
    return (frames, jank) if 0 <= jank <= frames else None


def apply_budget(total_budget, total_power, last_duty, foreground_floor, background_w):
    # 总功率预测不拆分。只在预算换算时扣除估计的前台份额，避免分配整个整机预算。
    reserved = max(foreground_floor, total_power - last_duty * background_w)
    return float(np.clip((total_budget - reserved) / background_w, 0, 1)), reserved


def read_charge_model(path):
    model = json.loads(Path(path).read_text())
    a, b = model["eta1_W_per_A"], model["eta2_W_per_A2"]
    low, high = model["current_range_A"]
    if (not np.isfinite([a, b, low, high]).all() or min(a, b) < 0
            or not 0 < low <= high <= 15 or (low == high and b > 0)):
        raise ValueError("充电热系数或标定电流范围无效")
    return model


def read_body_rc(path):
    """读 calibrate_body_rc 报告中的 two_capacity 拟合；也接受裸 fit_values JSON。"""
    model = json.loads(Path(path).read_text())
    if "models" in model:
        model = model["models"]["two_capacity"]
    fit = model["fit_values"]
    keys = ("C_total", "R_total", "near_capacity_fraction", "internal_resistance_fraction")
    if not all(k in fit and np.isfinite(fit[k]) and fit[k] > 0 for k in keys):
        raise ValueError("双热容标定参数无效")
    if not 0 < fit["near_capacity_fraction"] < 1 and 0 < fit["internal_resistance_fraction"] < 1:
        raise ValueError("双热容分配比例越界")
    return model


class Scheduler:
    def __init__(self, dp, redline, horizon=15.0, body_rc=None):
        self.C1c, self.R12c = dp["C1c"], dp["R12c"]
        self.C1g, self.R12g = dp["C1g"], dp["R12g"]
        self.Rcg = dp.get("Rcg", np.inf)
        self.f = dp["f_cpu_into_gpu_node"]
        self.C2, self.Tamb = dp["C2"], dp["T_amb"]
        self.redline, self.horizon = redline, horizon
        self.rls = OnlineRLS(self.C2, 1.0, dp["theta_prior"], lam=0.95)
        self.theta = np.array(dp["theta_prior"])
        self.theta_prior = self.theta.copy()
        self.other = dp.get("P_other", 0.0)
        self.calibrated_update_at = -np.inf
        self.pace_hot_ticks = 0
        # Step2: 干净慢速 RLS（Q_in 前馈驱动 theta2 漂移）。
        self.pace_rls = OnlineRLS(self.C2, 1.0, dp["theta_prior"], lam=PACE_RLS_LAMBDA)
        self.pace_rls_update_at = -np.inf
        self.pace_last_gear_change = -np.inf
        self.pace_q_filtered = None  # τ_q 一阶滤波状态
        # 慢环前馈的 CPU 系数默认沿用三源标定；可用联合拟合结果显式覆盖。
        self.paced_cpu_gain = NPU_SOURCE_GAINS[1]
        # 实例级增益副本：历史回放可载入录制时的增益，不受常量更新影响。
        self.source_gains = np.array(NPU_SOURCE_GAINS)
        # P1: 可选双热容机身模型（calibrate_body_rc 的 two_capacity 拟合）。
        # 总热导/偏置仍由 RLS 在线漂移，近远端分配比例用离线标定值；
        # 默认 None 保持单热容数值逐位不变，历史回放不受影响。
        self.body_fractions = None
        self.body_model = None
        self._body_cache_key = None
        self._body_steps = None
        self.body_slow = None
        self.body_last_t = None
        if body_rc is not None:
            fit = body_rc["fit_values"]
            self.body_fractions = (fit["near_capacity_fraction"], fit["internal_resistance_fraction"])
            self.body_model = BodyRC([fit["C_total"], fit["R_total"], *self.body_fractions],
                                     self.Tamb, self.other)

    def _body_model_for_theta(self, theta):
        """把 RLS 漂移后的总热导/偏置映射回双热容结构，比例保持离线标定。"""
        r_total = 1.0 / max(theta[0], 1e-3)
        p_other = theta[1] - self.Tamb * theta[0]
        key = (float(theta[0]), float(theta[1]))
        if self._body_cache_key != key:
            self.body_model = BodyRC([self.body_model.cap.sum(), r_total, *self.body_fractions],
                                     self.Tamb, p_other)
            self._body_steps = expm(np.arange(self.horizon + 1)[:, None, None] * self.body_model.generator)
            self._body_cache_key = key
        return self.body_model

    def observe_body(self, t, temp, power):
        """逐拍推进双热容观测器：慢节点按实测功率积分，近端钉在实测 T2。"""
        if self.body_model is None:
            return
        model = self._body_model_for_theta(self.theta)
        if self.body_slow is None:
            self.body_slow = (temp - self.Tamb) * model.initial_slow_ratio
        else:
            dt = max(0., t - self.body_last_t)
            state = np.array([temp - self.Tamb, self.body_slow,
                              power + model.other, power + model.other])
            self.body_slow = float((expm(dt * model.generator) @ state)[1])
        self.body_last_t = t

    def _body_path(self, t2, power, theta, direct_heat=0.0):
        model = self._body_model_for_theta(theta)
        slow = self.body_slow
        if slow is None:
            slow = (t2 - self.Tamb) * model.initial_slow_ratio
        q = power + direct_heat + model.other
        state = np.array([t2 - self.Tamb, slow, q, q])
        return self._body_steps[:, 0] @ state + self.Tamb

    def observe_pace_row(self, trace, i, pc, pg, npu_w, pace_ms):
        """干净慢速 RLS：Q_in = gain_c*pc + gain_g*pg + P_npu(gear) 前馈驱动。
        仅 theta2（热偏置）漂移，theta1（散热热导）锁定离线先验。
        挡位切换后 PACE_RLS_SETTLE_S 内跳过，避免 τ_q 瞬态污染偏置估计。"""
        t, y = trace["uptime"], trace["T2"]
        if t[i] < t[0] + 20 or t[i] - self.pace_rls_update_at < 4:
            return
        if t[i] - self.pace_last_gear_change < PACE_RLS_SETTLE_S:
            return
        lo = np.searchsorted(t, t[i] - 5)
        slope = sliding_slope(t[lo:i + 1], y[lo:i + 1])[-1]
        if not np.isfinite(slope):
            return
        q_raw = self.paced_cpu_gain * pc + self.source_gains[2] * pg + npu_w
        # τ_q=20s 一阶滤波：与 predict_path 的传热滞后对齐，
        # 避免升温初段把热滞后误当偏置拉偏 theta2。
        dt_rls = t[i] - self.pace_rls_update_at if np.isfinite(self.pace_rls_update_at) else 4.0
        alpha = 1.0 - np.exp(-dt_rls / 20.0)
        if self.pace_q_filtered is None:
            self.pace_q_filtered = q_raw
        else:
            self.pace_q_filtered += alpha * (q_raw - self.pace_q_filtered)
        q_in = self.pace_q_filtered
        # OnlineRLS(R12=1): y = C2*slope - (T1-T2)/1 = C2*slope - Q_in
        rec = self.pace_rls.update(q_in + y[i], y[i], slope, t[i])
        # 单维漂移：锁 theta1 于先验，仅保留 theta2 自适应。
        theta2 = rec["theta2"]
        self.pace_rls.theta = np.array([self.theta_prior[0],
                                        theta2 - self.theta_prior[0] * self.pace_rls.t2_ref])
        self.theta = np.array([self.theta_prior[0], theta2])
        self.pace_rls_update_at = t[i]

    def observe_calibrated_row(self, trace, i):
        t, y = trace["uptime"], trace["T2"]
        if t[i] < t[0] + 20 or t[i] - self.calibrated_update_at < 4:
            return
        lo = np.searchsorted(t, t[i] - 5)
        slope = sliding_slope(t[lo:i + 1], y[lo:i + 1])[-1]
        if np.isfinite(slope):
            q = (trace["T1"][i] - y[i]) / self.R12c + (trace["T1g"][i] - y[i]) / self.R12g
            rec = self.rls.update(q + y[i], y[i], slope, t[i])
            self.theta = np.array([rec["theta1"], rec["theta2"]])
            self.calibrated_update_at = t[i]

    def source_terms(self, state, pc, pg, activity, theta):
        tc, tg, t2 = state
        zero = np.asarray(self.predict_path((t2,) * 3, 0., theta))
        basis = npu_path_bases(self.C2, theta[0], int(self.horizon))
        q0 = (tc - t2) / self.R12c + (tg - t2) / self.R12g
        return zero, basis, basis[:, [0, 1, 1, 2]] * [q0, pc, pg, activity]

    def three_source_path(self, state, pc, pg, activity, theta):
        zero, _, terms = self.source_terms(state, pc, pg, activity, theta)
        return zero + terms @ self.source_gains

    def paced_path(self, state, pc, pg, npu_w, theta):
        if self.body_model is not None:
            # 双热容分支：热点余差与三源前馈都经机身 τ_q 滞后入热；
            # 15s 视界内与单热容的指数衰减基响应近似，长视界由慢热容承接。
            q0 = (state[0] - state[2]) / self.R12c + (state[1] - state[2]) / self.R12g
            gains = self.source_gains.copy()
            gains[1] = self.paced_cpu_gain
            total = q0 + gains[1] * pc + gains[2] * pg + npu_w
            return self._body_path(state[-1], total, theta)
        zero, basis, terms = self.source_terms(state, pc, pg, 0., theta)
        gains = self.source_gains.copy()
        gains[1] = self.paced_cpu_gain
        return zero + terms @ gains + npu_w * basis[:, 1]

    def select_npu_gear_v1(self, state, pc, pg, gears, previous_ms):
        """旧版策略：最快安全挡、最多跨两挡、越线即 -1；仅供历史轨迹回放。"""
        zero = self.paced_path(state, pc, pg, 0., self.theta)
        if state[-1] >= self.redline or max(zero) > self.redline:
            return -1, zero
        idx = next((i for i, (ms, _) in enumerate(gears) if ms == previous_ms), len(gears) - 1)
        for i, (ms, power) in enumerate(gears):
            if abs(idx - i) <= 2:
                path = self.paced_path(state, pc, pg, power, self.theta)
                if max(path) <= self.redline:
                    return ms, path
        return -1, zero

    def select_npu_gear(self, state, pc, pg, gears, previous_ms):
        """迟滞 + 单步限幅：升挡要求 redline-0.35°C 裕度，降挡在 redline-0.1°C
        触发；T2 越线时紧急直降最慢挡，连续 PACE_PAUSE_HOT_TICKS 个周期预测
        仍越线才进 -1；未越线时最慢运行挡优先于暂停。"""
        t2 = state[-1]
        zero = self.paced_path(state, pc, pg, 0., self.theta)
        slow_ms, slow_w = gears[-1]
        slow_path = self.paced_path(state, pc, pg, slow_w, self.theta)
        if t2 >= self.redline:
            self.pace_hot_ticks += 1
            if self.pace_hot_ticks >= PACE_PAUSE_HOT_TICKS and max(zero) > self.redline:
                return -1, zero
            return slow_ms, slow_path
        self.pace_hot_ticks = 0
        idx = next((i for i, (ms, _) in enumerate(gears) if ms == previous_ms), len(gears))
        if idx == len(gears):
            # 从 -1 暂停恢复：按升挡裕度回到最慢运行挡，不直接跳快挡。
            if max(slow_path) <= self.redline - PACE_UP_MARGIN_C:
                return slow_ms, slow_path
            return -1, zero
        cur_ms, cur_w = gears[idx]
        cur_path = self.paced_path(state, pc, pg, cur_w, self.theta)
        if max(cur_path) > self.redline - PACE_DOWN_MARGIN_C:
            if idx + 1 < len(gears):
                next_ms, next_w = gears[idx + 1]
                return next_ms, self.paced_path(state, pc, pg, next_w, self.theta)
            return cur_ms, cur_path  # 已是最慢挡：保持运行，不轻易暂停
        if idx > 0:
            fast_ms, fast_w = gears[idx - 1]
            fast_path = self.paced_path(state, pc, pg, fast_w, self.theta)
            if max(fast_path) <= self.redline - PACE_UP_MARGIN_C:
                return fast_ms, fast_path
        return cur_ms, cur_path

    def three_source_budget(self, state, pc, pg, activity, last_duty, floor, bg_w):
        # 后台只有 EGL：只从 GPU 扣已有后台份额，NPU 作为固定前台入热参与每个候选预算。
        pg_fg = max(0., pg - last_duty * bg_w)
        pc_fg = max(pc, floor - pg_fg)
        reserve = pc_fg + pg_fg
        zero, basis, terms = self.source_terms(state, pc_fg, pg_fg, activity, self.theta)
        headroom = self.redline - (zero + terms @ self.source_gains)
        if state[-1] >= self.redline or np.any(headroom < 0):
            return 0., 0., reserve
        gpu_response = basis[:, 1] * self.source_gains[2]
        extra = min(float(np.min(headroom[gpu_response > 0] / gpu_response[gpu_response > 0])),
                    max(0., 24. - reserve))
        return min(1., extra / bg_w), reserve + extra, reserve

    def predict_path(self, state, power, theta, tau_q=20.0, direct_heat=0.0):
        """守恒灰盒机身预测: Q(t) = P_tot*(1-e^{-t/tau_q}) + Q0*e^{-t/tau_q}.
        局部节点用实测初值, 避免热点传感器≠集总节点导致的全网络仿真发散.
        启用双热容时改走 BodyRC：近端钉实测 T2，慢热容逐拍观测积分。"""
        if self.body_model is not None:
            return self._body_path(state[-1], power + direct_heat, theta)
        R2a = 1.0 / max(theta[0], 1e-3)
        Po = theta[1] - self.Tamb * theta[0]
        T1c, T1g, T2 = state
        Q0 = (T1c - T2) / self.R12c + (T1g - T2) / self.R12g
        y, values = T2, [T2]
        for k in range(int(self.horizon)):
            w = np.exp(-k / tau_q)
            Q = power * (1 - w) + Q0 * w
            y += (Q - (y - self.Tamb) / R2a + Po + direct_heat) / self.C2
            values.append(y)
        return values

    def predict_max(self, state, pc, pg, theta, tau_q=20.0):
        return float(max(self.predict_path(state, pc + pg, theta, tau_q)))

    def battery_forecast(self, state, power, source, value, charge_model=None, baseline=None):
        if source == "discharge":
            # 电池总功率已包含静态负载，避免重复加上 CPU/GPU 模型的固定底功率。
            return "battery_discharge", self.predict_path(state, value - self.other, self.theta)
        if source == "charge" and charge_model is not None:
            low, high = charge_model["current_range_A"]
            if low <= value <= high:
                heat = value * (charge_model["eta1_W_per_A"] + value * charge_model["eta2_W_per_A2"])
                # 用固定参数，避免原版 RLS 吸收充电热之后又重复叠加。
                return "calibrated_charge", self.predict_path(state, power, self.theta_prior, direct_heat=heat)
        if baseline is None:
            baseline = self.predict_path(state, power, self.theta)
        return "cpu_gpu_ema_fallback", baseline

    def budget(self, state, theta, ratio=0.5):
        if state[-1] >= self.redline:
            return 0.0
        lo, hi = 0.0, 24.0
        for _ in range(22):
            mid = (lo + hi) / 2
            if self.predict_max(state, ratio * mid, (1 - ratio) * mid, theta) <= self.redline:
                lo = mid
            else:
                hi = mid
        return lo


def time_above(t, y, limit):
    """按相邻设备实测点线性插值，积分严格超过限值的时间。"""
    elapsed = 0.0
    for dt, a, b in zip(np.diff(t), y[:-1] - limit, y[1:] - limit):
        if a > 0 and b > 0:
            elapsed += dt
        elif max(a, b) > 0:
            elapsed += dt * max(a, b) / abs(b - a)
    return float(elapsed)


def summarize(trace, rows, phase, redline, horizon):
    t, temp = trace["uptime"], trace["T2"]
    start, end = max(phase["start"], t[0]), min(phase["end"], t[-1])
    if end <= start:
        return None
    grid = np.r_[start, t[(start < t) & (t < end)], end]
    y = np.interp(grid, t, temp)
    peaks, predicted, persistent = [], [], []
    for row in rows:
        a, b = row["t"], row["t"] + horizon
        if a < t[0] or b > end:
            continue
        inside = temp[(a <= t) & (t <= b)]
        peaks.append(float(max(inside.max(), np.interp(b, t, temp))))
        predicted.append(row["pred15"])
        persistent.append(row["T2"])
    result = {"start_T2_C": float(y[0]), "max_T2_C": float(y.max()),
              "evaluated_s": end - start, "above_limit_s": time_above(grid, y, redline)}
    result["above_limit_pct"] = 100 * result["above_limit_s"] / result["evaluated_s"]
    if peaks:
        error = np.asarray(peaks) - predicted
        rmse = float(np.sqrt(np.mean(error ** 2)))
        base = float(np.sqrt(np.mean((np.asarray(peaks) - persistent) ** 2)))
        result["peak_forecast"] = {"n": len(error), "rmse_C": rmse, "persistence_rmse_C": base,
                                   "improvement_pct": 100 * (1 - rmse / base) if base > 0 else None,
                                   "p95_underprediction_C": float(np.quantile(error, .95))}
    if rows:
        duty = np.array([r["duty"] for r in rows])
        on = duty > 0
        delta = np.diff(on.astype(int))
        nframes = sum(r["gfx_frames"] or 0 for r in rows)
        janky = sum(r["gfx_janky"] or 0 for r in rows)
        seconds = phase["end"] - phase["start"]
        result.update(mean_commanded_duty=float(duty.mean()), total_variation=float(np.abs(np.diff(duty)).sum()),
                      starts=int((delta == 1).sum()), stops=int((delta == -1).sum()),
                      budget_limited_ticks=sum(r["budget_limited"] for r in rows), ticks=len(rows),
                      gfx_frames=nframes, gfx_janky=janky, gfx_jank_pct=100 * janky / nframes if nframes else None,
                      gpu_frames=sum(r["gpu_frames"] for r in rows),
                      gpu_frames_per_wall_second=sum(r["gpu_frames"] for r in rows) / seconds,
                      gpu_render_s=sum(r["gpu_render_s"] for r in rows))
    return result


def summarize_paced(trace, rows, phase, sch, qnn, gears):
    t, temp = trace["uptime"], trace["T2"]
    start, end = max(phase["start"], t[0]), min(phase["end"], t[-1])
    if end <= start:
        return None
    grid = np.r_[start, t[(start < t) & (t < end)], end]
    temperatures = np.interp(grid, t, temp)
    above = time_above(grid, temperatures, sch.redline)
    values = []
    for row in rows:
        finish = row["t"] + sch.horizon
        if row["pred15"] is None or row["t"] < start or finish > end:
            continue
        i, j = np.searchsorted(t, [row["t"], finish])
        if np.any(np.diff(t[i:j + 1]) > 6):
            continue
        endpoint = np.interp(finish, t, temp)
        peak = max(endpoint, temp[i:j].max())
        values.append((endpoint - row["pred_end15_C"], peak - row["pred15"], endpoint > row["T2"]))
    rmse = p95 = None
    if values:
        data = np.asarray(values)
        rmse = float(np.sqrt(np.mean(data[:, 0] ** 2)))
        rising = data[:, 2] == 1
        if rising.any():
            p95 = float(np.quantile(data[rising, 1], .95))
    order = {ms: i for i, ms in enumerate([ms for ms, _ in gears] + [-1])}
    issued = [order[r["pace_ms"]] for r in rows] if gears else []
    applied = [] if qnn is None else [ms for ts, ms in qnn["events"] if start <= ts <= end]
    frames = sum(r["gfx_frames"] or 0 for r in rows)
    janky = sum(r["gfx_janky"] or 0 for r in rows)
    return {"max_T2_C": float(temperatures.max()), "above_limit_s": above,
            "above_limit_pct": 100 * above / (end - start), "evaluated_s": end - start,
            "effective_completed_tps": qnn["completed_decode_tokens"] / (phase["end"] - phase["start"]) if qnn else None,
            "stage2_predictor_gate": bool(len(values) >= 10 and rmse < .25 and p95 is not None and p95 < .35),
            "endpoint_rmse_C": rmse, "rising_p95_peak_underprediction_C": p95, "forecast_n": len(values),
            "gear_total_variation": sum(abs(b - a) for a, b in zip(issued, issued[1:])),
            "qnn_applied_pace_ms": sorted(set(applied)),
            "qnn_pace_changes": sum(a != b for a, b in zip(applied, applied[1:])),
            "foreground_floor_ticks": sum(r["fg_floor_active"] for r in rows),
            "gfx_frames": frames, "gfx_janky": janky, "gfx_jank_pct": 100 * janky / frames if frames else None}


def shell(device, command, timeout=8):
    run = device.adb("shell", command, timeout=timeout)
    run.check_returncode()
    return run.stdout


class PacedQnn:
    def __init__(self, device, tag, fast_loop=False):
        self.device = device
        self.path = f"{device.REMOTE_DIR}/heatinfer_pace_{tag}.ctl"
        self.thermal_path = f"{device.REMOTE_DIR}/heatinfer_pace_{tag}.thermal"
        self.log = f"{device.REMOTE_DIR}/heatinfer_pace_{tag}.log"
        self.process = None
        self.fast_loop = fast_loop

    def publish(self, sleep_ms):
        target = self.thermal_path if self.fast_loop else self.path
        shell(self.device, f"deadline=$(awk '{{printf \"%.0f\", $1*1000+12000}}' /proc/uptime); "
              f"printf '%d %s\\n' {sleep_ms} \"$deadline\" > {target}.tmp && mv {target}.tmp {target}", timeout=4)

    def start(self, seconds, sleep_ms):
        self.publish(sleep_ms)
        cmd = (f"export HEATINFER_PACE_FILE={self.path} LD_LIBRARY_PATH={QNN_ROOT}/qnn_libs; "
               f"while :; do {PACED_BINARY} -d {QNN_ROOT} --lib-folder {QNN_ROOT}/qnn_libs "
               f"-m {QNN_PACE_MODEL} -n 240 -p {shlex.quote(PACED_PROMPT)} || exit $?; done")
        run = f"timeout -k 3s {seconds + 10}s sh -c {shlex.quote(cmd)} > {self.log} 2>&1"
        self.process = subprocess.Popen([self.device.ADB, "-s", self.device.SERIAL, "shell", run],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self):
        if self.process is None:
            return None
        completed_early = self.process.poll() is not None
        if not completed_early:
            self.publish(-2)
        try:
            self.process.wait(timeout=17)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=5)
            raise RuntimeError("PowerServe 未在合作停载限时内结束")
        pattern = "HEATINFER|on_chip:|decode speed|prefill time|[Ee][Rr][Rr][Oo][Rr].*(FastRPC|fastrpc)|FATAL"
        out = shell(self.device, f"grep -E {shlex.quote(pattern)} {self.log} || true", timeout=6)
        events = [(int(t) / 1000., int(ms)) for t, ms in re.findall(r"HEATINFER_PACE (\d+) (-?\d+)", out)]
        tokens = sum(int(x) for x in re.findall(r"decode speed \((\d+) tokens\)", out))
        ttf = [float(x) for x in re.findall(r"prefill time: ([\d.eE+-]+) s", out)]
        return {"returncode": self.process.returncode, "exited_early": completed_early,
                "events": events, "completed_decode_tokens": tokens, "prefill_s": ttf,
                "signed_htp_runs": out.count("signed_pd=true"),
                "rpc_errors": re.findall(r"(?im)^.*(?:error.*(?:fast\s*rpc|fastrpc)|fatal).*$", out),
                "device_log": self.log}


class FastLoop:
    """设备端百毫秒快环抢占：getevent 触摸 + /proc/stat + gpubusy 高载兖底。
    仲裁 max(thermal, fg) 原子写入 .ctl，租约 5s，死亡后 PowerServe 自动暂停。"""

    def __init__(self, device, ctl_path, thermal_path, max_ms, touch_window_ms=2000, poll_ms=100, gears=None):
        self.device = device
        self.ctl_path = ctl_path
        self.thermal_path = thermal_path
        self.max_ms = max_ms
        self.touch_window_ms = touch_window_ms
        self.poll_ms = poll_ms
        self.gears_csv = ",".join(str(g) for g in (gears or [0, 5, 10, 20, 40, 80]))
        self.process = None
        self.remote_script = f"{device.REMOTE_DIR}/fast_pace.sh"
        self.log_path = f"{ctl_path}.fast.log"

    def start(self):
        self.device.write_file(str(HERE / "fast_pace.sh"), self.remote_script)
        cmd = (f"sh {self.remote_script} {self.ctl_path} {self.thermal_path} "
               f"{self.max_ms} {self.touch_window_ms} {self.poll_ms} {self.gears_csv}")
        self.process = subprocess.Popen([self.device.ADB, "-s", self.device.SERIAL, "shell", cmd],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self):
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
        self.process = None

    def read_log(self):
        try:
            return shell(self.device, f"cat {self.log_path} 2>/dev/null || true", timeout=4)
        except (OSError, subprocess.SubprocessError):
            return ""


def probe(device, seconds, cpu_seconds=0.0):
    gpu = seconds >= .30
    if not gpu and not cpu_seconds:
        return 0, 0.0
    command = (f"timeout {int(np.ceil(seconds)) + 2}s {device.REMOTE_DIR}/egl_probe {seconds:.3f}"
               if gpu else ":")
    if cpu_seconds:
        # 两个固定核的压力与后台 GPU 占空比无关；设备本地定时只回收本次启动的进程。
        command = ("p=''; timer=''; trap 'kill $p $timer 2>/dev/null; wait; exit 143' HUP INT TERM; "
                   "for mask in 10 20; do taskset $mask sh -c 'while :; do :; done' & p=\"$p $!\"; done; "
                   f"(sleep {cpu_seconds:.3f}; kill $p 2>/dev/null) & timer=$!; "
                   f"{command}; result=$?; wait $timer; wait $p 2>/dev/null; exit $result")
    out = shell(device, command, timeout=max(seconds, cpu_seconds) + 7)
    if not gpu:
        return 0, 0.0
    match = re.search(r"frames=(\d+) elapsed=([\d.]+)", out)
    if not match:
        raise RuntimeError(f"EGL 探针未返回统计: {out.strip()}")
    return int(match[1]), float(match[2])


def screen_state(device):
    values = shell(device, "dumpsys power | grep mWakefulness=; "
                   "settings get global stay_on_while_plugged_in; "
                   "settings get system screen_brightness_mode; settings get system screen_brightness").splitlines()
    wake, stay, mode, brightness = [x.strip() for x in values]
    if any(x != "null" and not x.isdecimal() for x in (stay, mode, brightness)):
        raise RuntimeError("未能读到原始屏幕设置")
    return wake, stay, mode, brightness


def restore_screen(device, initial, launched):
    wake, stay, mode, brightness = initial
    commands = []
    for scope, key, value in (("global", "stay_on_while_plugged_in", stay),
                              ("system", "screen_brightness", brightness),
                              ("system", "screen_brightness_mode", mode)):
        commands.append(f"settings delete {scope} {key}" if value == "null"
                        else f"settings put {scope} {key} {value}")
    if launched:
        commands.append("input keyevent KEYCODE_BACK")
    if "Asleep" in wake or "Dozing" in wake:
        commands.append("input keyevent KEYCODE_SLEEP")
    shell(device, "; ".join(commands))


def read_status(device):
    match = re.search(r"Thermal Status:\s*(\d+)", shell(device, "dumpsys thermalservice"))
    return int(match[1]) if match else None


def run_experiment(args):
    import device
    from collector import Collector, RUNFLAG

    tag = args.tag
    stem = ROOT / "results" / tag
    if any(stem.with_name(tag + suffix).exists() for suffix in ("_log.json", "_report.json")) \
            or (ROOT / "data" / f"{tag}.csv").exists():
        raise FileExistsError(f"标签已存在: {tag}")
    if shell(device, f"test ! -e {RUNFLAG} || echo active").strip():
        raise RuntimeError("已存在设备采样任务")
    dp = json.loads((ROOT / "results/dual_params.json").read_text())
    sch = Scheduler(dp, args.redline, body_rc=read_body_rc(args.body_rc) if args.body_rc else None)
    paced = args.mode == PACED_MODE
    if args.pace_cpu_gain is not None:
        sch.paced_cpu_gain = args.pace_cpu_gain
    gear_table = load_npu_gears(args.npu_gears) if paced and args.npu_gears else ()
    paced_job = PacedQnn(device, tag, fast_loop=args.fast_loop) if paced else None
    fast_loop = None
    if paced and args.fast_loop:
        max_ms = gear_table[-1][0] if gear_table else (args.npu_fixed_ms or 80)
        gears_list = [g for g, _ in gear_table] if gear_table else None
        fast_loop = FastLoop(device, paced_job.path, paced_job.thermal_path, max_ms, gears=gears_list)
    if paced:
        shell(device, f"test -x {PACED_BINARY} && test -r {QNN_ROOT}/qnn_libs/libQnnHtp.so")
    ema = TotalPowerEMA()
    cpu_ema, gpu_ema = TotalPowerEMA(), TotalPowerEMA()
    calibrated_cursor = 1
    battery = BatteryPower() if args.battery_shadow else None
    battery_cursor = 0
    battery_reading = ("unavailable", None)
    charge_model = read_charge_model(args.charge_model) if args.charge_model else None
    col = Collector(tag, outdir=str(ROOT / "data"))
    native = f"{device.REMOTE_DIR}/egl_probe"
    initial = screen_state(device)
    state = {"last_checked": -np.inf}
    rows, status_log = [], []
    foreground, swipe = args.fg, None
    launched = False
    error = None
    report = {"config": vars(args), "background": "powerserve_qnn" if paced else "egl_probe_gpu_proxy",
              "thermal_status": status_log}
    if paced:
        report["pace_model"] = QNN_PACE_MODEL
        report["npu_gears"] = gear_table
        # 慢环已有按挡位标定的前馈功率；干净慢速 RLS 用 Q_in 前馈驱动 theta2 漂移，
        # 吸收握持/屏幕/射频/充电等未建模热偏置；--pace-frozen-rls 可回退冻结先验。
        report["rls_policy"] = "frozen_prior" if args.pace_frozen_rls else "q_in_theta2_drift"
        if not args.pace_frozen_rls:
            report["pace_rls_lambda"] = PACE_RLS_LAMBDA
            report["pace_rls_settle_s"] = PACE_RLS_SETTLE_S
        report["paced_cpu_gain"] = sch.paced_cpu_gain
        report["source_gains"] = sch.source_gains.tolist()
        report["body_model"] = "two_capacity" if sch.body_model is not None else "one_capacity"
        report["gear_policy"] = {"up_margin_C": PACE_UP_MARGIN_C, "down_margin_C": PACE_DOWN_MARGIN_C,
                                 "pause_hot_ticks": PACE_PAUSE_HOT_TICKS, "max_step": 1}
        if fast_loop is not None:
            report["fast_loop"] = {"max_ms": fast_loop.max_ms, "touch_window_ms": fast_loop.touch_window_ms,
                                   "poll_ms": fast_loop.poll_ms}
    if args.mode == "npu":
        report["three_source"] = {"gains": sch.source_gains.tolist(), "forecast_decay_s": NPU_FORECAST_DECAY_S,
                                  "activity_source": "tracked_qnn_job_uptime", "legacy_ema_cap_backstop": True}

    def status(label):
        value = read_status(device)
        status_log.append({"phase": label, "uptime": device.device_uptime(), "status": value})
        if value is not None and value >= 3:
            raise RuntimeError(f"Android 报告较高热严重度: {value}")

    try:
        device.write_file(str(HERE / "sampler.sh"), f"{device.REMOTE_DIR}/sampler.sh")
        if not paced and not shell(device, f"test -x {native} && echo yes || true").strip():
            device.push_binary(str(HERE / "native/egl_probe"), native)
        device.keep_awake()
        shell(device, "wm dismiss-keyguard")
        if fast_loop is not None:
            fast_loop.start()
        if args.video:
            intent = f"-a android.intent.action.VIEW -d {shlex.quote(args.video)} -t video/mp4"
            launch = shell(device, f"am start -W {intent}", timeout=15)
            launched = True
            activity = re.search(r"(?:Activity|cmp)[:=]\s*([\w.]+)/", launch)
            foreground = foreground or (activity[1] if activity else None)
        elif foreground is None:
            foreground = "com.android.settings"
            shell(device, "am start -W -a android.settings.SETTINGS", timeout=15)
            launched = True
            size = shell(device, "wm size")
            w, h = map(int, re.findall(r"(\d+)x(\d+)", size)[-1])
            swipe = (f"input swipe {w//2} {int(h*.72)} {w//2} {int(h*.36)} 200; "
                     f"input swipe {w//2} {int(h*.36)} {w//2} {int(h*.72)} 200")
        if not foreground or not re.fullmatch(r"[\w.]+", foreground):
            raise RuntimeError("前台包名无法确认，请显式指定 --fg")
        focus = shell(device, "dumpsys window | grep mCurrentFocus || true")
        if f"{foreground}/" not in focus:
            raise RuntimeError(f"预期前台 {foreground} 未进入焦点")
        report["foreground"] = foreground
        col.start(interval=1, battery=args.battery_shadow)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = str(Path(tmp) / "live.csv")

            def sample(stale_tol=5):
                nonlocal battery_cursor, battery_reading, calibrated_cursor
                device.read_file(col.remote_csv, snapshot)
                data = load_csv(snapshot)
                t = data["uptime"]
                if len(t) < 2:
                    return None
                state["device_now"] = device.device_uptime()
                if (not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
                        or state["device_now"] - t[-1] > stale_tol):
                    raise RuntimeError("设备采样时间无效或已停滞")
                active = t > state["last_checked"]
                temps = [data[key][active] for key in ("T2", "batt", "T1", "T1g")]
                limits = (min(args.redline + 1.5, 45.0), 42.0, 92.0, 90.0)
                if any(not np.isfinite(values).all() for values in temps):
                    raise RuntimeError("安全温度传感器数据缺失")
                if any(np.any(values >= limit) for values, limit in zip(temps, limits)):
                    values = [round(float(x.max()), 2) for x in temps]
                    raise RuntimeError(f"触发实验停载: 机身/电池/CPU/GPU = {values}°C")
                state["last_checked"] = t[-1]
                pc, pg, power = compute_power(data)
                if not np.isfinite(power[-1]) or not np.isfinite([data["gbusy"][-1], data["gidle"][-1]]).all():
                    raise RuntimeError("功率采样无效")
                ema.observe(t[1:], power[1:])
                if args.mode == "npu" or paced:
                    cpu_ema.observe(t[1:], pc[1:])
                    gpu_ema.observe(t[1:], pg[1:])
                if args.mode == "npu":
                    for i in range(calibrated_cursor, len(t)):
                        sch.observe_calibrated_row(data, i)
                    calibrated_cursor = len(t)
                if battery is not None:
                    for i in range(battery_cursor, len(t)):
                        battery_reading = battery.observe_row(data, i)
                    battery_cursor = len(t)
                return data, power

            def get_stats():
                return gfx_stats(shell(device, f"dumpsys gfxinfo {foreground}"))

            def interact():
                if swipe:
                    shell(device, swipe)

            col.begin_phase("foreground_only")
            baseline_start = col._phase_start
            last = None
            for _ in range(5):
                interact()
                if args.cpu_pressure:
                    probe(device, 0, cpu_seconds=min(2, args.period * .55))
                else:
                    time.sleep(2)
                last = sample()
            if last is None or last[0]["n"] < 4:
                raise RuntimeError("前台基线缺少温度样本")
            baseline_data, baseline = last
            mask = baseline_data["uptime"][1:] >= baseline_start
            floor = float(np.quantile(baseline[1:][mask], .1 if paced else .9))
            report["foreground_floor_W"] = floor
            status("baseline")
            if args.start_temp is not None:
                margin = args.start_tol
                due = time.monotonic() + args.condition_timeout
                cooling = baseline_data["T2"][-1] > args.start_temp + margin
                col.begin_phase("condition")
                print(f"[condition] {baseline_data['T2'][-1]:.2f} → {args.start_temp:.2f} °C", flush=True)
                screen_off = False
                while True:
                    # 息屏冷却时 adb 读回可能被设备 idle 节流, 放宽停滞容忍;
                    # 控制段仍用默认 5s 严格保护。
                    current, _ = sample(stale_tol=30)
                    temp = current["T2"][-1]
                    if paced:
                        # 纯冷却无法再加热: 从上方进窗即断, 跌穿下沿直接失败,
                        # 不能沿用非 paced 的过冷回弹判定。
                        if args.start_temp - margin <= temp <= args.start_temp + margin:
                            break
                        if temp < args.start_temp - margin:
                            raise RuntimeError(f"冷却跌穿起始温度窗口: {temp:.2f}°C")
                    else:
                        if cooling and temp <= args.start_temp - margin:
                            cooling = False
                        if not cooling and args.start_temp - margin <= temp <= args.start_temp + margin:
                            break
                    if time.monotonic() > due:
                        raise RuntimeError(f"预热/冷却未在时间内匹配起始温度: {temp:.2f}°C")
                    interact()
                    if paced or cooling or temp > args.start_temp + margin:
                        cooling = True
                        # 息屏散热: 亮屏(即使亮度 0)待机热会把平衡温度抬到
                        # 33°C 上下, 永远降不到目标窗口; 息屏平衡约 29.5°C。
                        # 设备 idle 可能拖慢 adb 读回, 由 device 层硬超时+退避
                        # 重试兜底, 采样器本身在设备端不受息屏影响。
                        if not screen_off:
                            shell(device, "input keyevent KEYCODE_SLEEP")
                            screen_off = True
                        time.sleep(3)
                    else:
                        probe(device, 2.8, cpu_seconds=2.8 if args.cpu_pressure else 0)
                if screen_off:
                    device.keep_awake()
                    shell(device, "wm dismiss-keyguard")
                    focus = shell(device, "dumpsys window | grep mCurrentFocus || true")
                    if f"{foreground}/" not in focus:
                        shell(device, "am start -W -a android.settings.SETTINGS", timeout=15)
                        focus = shell(device, "dumpsys window | grep mCurrentFocus || true")
                        if f"{foreground}/" not in focus:
                            raise RuntimeError(f"冷却后前台 {foreground} 未恢复焦点")
            status("start")
            shell(device, f"dumpsys gfxinfo {foreground} reset >/dev/null")
            prev = get_stats()
            initial_control = sample() if paced else None
            col.begin_phase("control")
            deadline = time.monotonic() + args.duration
            device_deadline = col._phase_start + args.duration if paced else None
            pace_ms = None
            if paced:
                if initial_control is None or initial_control[0]["T2"][-1] >= sch.redline:
                    raise RuntimeError("板温已达到红线或缺少新样本，未启动 NPU")
                pace_ms = args.npu_fixed_ms if args.npu_fixed_ms is not None else gear_table[-1][0]
                report["control_deadline_uptime"] = device_deadline
                paced_job.start(args.duration, pace_ms)
            last_uptime = -np.inf
            prev_pace_ms = pace_ms
            last_duty = 0.0
            jank_limit = 1.0
            latched = False
            while time.monotonic() < deadline:
                tick = time.monotonic()
                current, power = sample()
                if paced:
                    # WSL 的时钟与设备 uptime 不一定等速，先按设备预算停止续租。
                    device_left = device_deadline - state["device_now"]
                    if device_left <= 0:
                        break
                t = current["uptime"]
                if t[-1] <= last_uptime:
                    time.sleep(.2)
                    continue
                last_uptime = float(t[-1])
                temp = tuple(float(current[k][-1]) for k in ("T1", "T1g", "T2"))
                if args.mode != "npu" and not paced:
                    tail = t >= t[-1] - 5
                    slope = sliding_slope(t[tail], current["T2"][tail])[-1]
                    if np.isfinite(slope):
                        q = (temp[0] - temp[2]) / sch.R12c + (temp[1] - temp[2]) / sch.R12g
                        r = sch.rls.update(q + temp[2], temp[2], slope, last_uptime)
                        sch.theta = np.array([r["theta1"], r["theta2"]])
                if paced:
                    if paced_job.process.poll() is not None:
                        raise RuntimeError("PowerServe 在控制阶段提前结束")
                    pc, pg = max(cpu_ema.value, floor - gpu_ema.value), gpu_ema.value
                    # 双热容观测器逐拍推进：慢节点用实测 CPU+GPU 前馈功率积分。
                    sch.observe_body(last_uptime, temp[-1], pc + pg)
                    if gear_table:
                        pace_ms, path = sch.select_npu_gear(temp, pc, pg, gear_table, pace_ms)
                    else:
                        pace_ms = args.npu_fixed_ms if temp[-1] < sch.redline else -1
                        path = None
                    # 挡位切换追踪：τ_q 瞬态保护期内跳过 RLS 更新。
                    if pace_ms != prev_pace_ms:
                        sch.pace_last_gear_change = last_uptime
                        prev_pace_ms = pace_ms
                    # 干净慢速 RLS：用当前挡位前馈功率驱动 theta2 漂移。
                    # --npu-fixed-ms 时 gear_table 为空，无法查表功率，跳过。
                    if not args.pace_frozen_rls and gear_table:
                        effective_ms = pace_ms
                        if fast_loop is not None:
                            # 快环仲裁后真实生效挡位从 .ctl 读取
                            ctl_raw = shell(device, f"awk '{{print $1}}' {fast_loop.ctl_path} 2>/dev/null || echo {pace_ms}", timeout=3)
                            try:
                                effective_ms = int(ctl_raw.strip())
                            except (ValueError, AttributeError):
                                effective_ms = pace_ms
                        npu_w = dict(gear_table).get(effective_ms, 0.)
                        i_now = len(current["uptime"]) - 1
                        sch.observe_pace_row(current, i_now, pc, pg, npu_w, effective_ms)
                    paced_job.publish(pace_ms)
                    counts = gfx_delta(prev, counters := get_stats())
                    prev = counters
                    frames, janky = counts if counts is not None else (None, None)
                    rows.append({"t": last_uptime, "T2": temp[2], "pace_ms": pace_ms,
                                 "pred15": float(max(path)) if path is not None else None,
                                 "pred_end15_C": float(path[-1]) if path is not None else None,
                                 "p_cpu_ema_W": pc, "p_gpu_ema_W": pg,
                                 "theta1": float(sch.theta[0]), "theta2": float(sch.theta[1]),
                                 "fg_floor_active": pc > cpu_ema.value,
                                 "gfx_frames": frames, "gfx_janky": janky})
                    print(f"[npu-pace] T2={temp[2]:.2f} pace={pace_ms}ms", flush=True)
                    interact()
                    if len(rows) % 8 == 0:
                        status("control")
                    time.sleep(max(0, min(tick + min(args.period, device_left), deadline) - time.monotonic()))
                    continue
                watts = ema.value if args.mode in ("ema", "npu") else float(power[-1])
                budget = sch.budget(temp, sch.theta)
                cap, reserve = apply_budget(budget, watts, last_duty, floor, args.bg_w)
                activity = read_npu_activity(device, t) if args.mode == "npu" else None
                legacy_cap = cap
                branch = "ema_fallback" if args.mode == "npu" else args.mode
                if activity is not None:
                    prediction = sch.three_source_path(temp, cpu_ema.value, gpu_ema.value, activity, sch.theta)
                    cap, budget, reserve = sch.three_source_budget(temp, cpu_ema.value, gpu_ema.value,
                                                                   activity, last_duty, floor, args.bg_w)
                    cap = min(cap, legacy_cap)
                    branch = "npu"
                else:
                    prediction = sch.predict_path(temp, watts, sch.theta)
                peak = float(max(prediction))
                if args.hysteresis:
                    latched = (temp[2] >= args.redline
                               or (latched and temp[2] > args.redline - args.hysteresis))
                    if latched:
                        cap = 0.0
                counters = get_stats()
                counts = gfx_delta(prev, counters)
                prev = counters
                frames, janky = counts if counts is not None else (None, None)
                jank_pct = 100 * janky / frames if frames else None
                if args.jank_control and jank_pct is not None and args.mode != "off":
                    if jank_pct > 25:
                        jank_limit = last_duty * .5
                    elif jank_pct < 10:
                        jank_limit = min(1, jank_limit + .15)
                duty = min(jank_limit, cap) if args.mode != "off" else 1.0
                interact()
                slot = deadline - time.monotonic()
                if args.cpu_pressure:
                    slot = min(slot, tick + args.period - time.monotonic() - .25)
                on = max(0, min(args.period * duty, slot))
                cpu_on = max(0, min(2, args.period * .55, slot)) if args.cpu_pressure else 0
                if on < .30:
                    duty, on = 0.0, 0.0
                row = {"t": last_uptime, "T2": temp[2], "pred15": peak, "p_raw_W": float(power[-1]),
                       "p_ema_W": ema.value, "budget_W": budget, "reserved_W": reserve,
                       "thermal_duty_cap": cap, "duty": duty, "commanded_on_s": on,
                       "budget_limited": args.mode != "off" and cap < jank_limit - 1e-6,
                       "gfx_frames": frames, "gfx_janky": janky, "theta1": float(sch.theta[0]),
                       "gpu_frames": 0, "gpu_render_s": 0.0}
                if args.mode == "npu":
                    row.update(predictor=branch, pred_end15_C=float(prediction[-1]), theta2=float(sch.theta[1]),
                               p_cpu_ema_W=cpu_ema.value, p_gpu_ema_W=gpu_ema.value,
                               npu_activity_ema=activity, legacy_ema_duty_cap=legacy_cap)
                if battery is not None:
                    branch, candidate = sch.battery_forecast(temp, ema.value, *battery_reading, charge_model)
                    row.update(battery_source=battery_reading[0], battery_branch=branch,
                               battery_discharge_W=battery_reading[1] if battery_reading[0] == "discharge" else None,
                               charge_current_A=battery_reading[1] if battery_reading[0] == "charge" else None,
                               shadow_end15_C=float(candidate[-1]), shadow_peak15_C=float(max(candidate)))
                rows.append(row)
                row["gpu_frames"], row["gpu_render_s"] = probe(device, on, cpu_seconds=cpu_on)
                print(f"[{branch}] T2={temp[2]:.2f} pred={peak:.2f} "
                      f"budget={budget:.2f}W duty={duty:.2f} frames={row['gpu_frames']}", flush=True)
                last_duty = min(1.0, row["gpu_render_s"] / max(args.period, time.monotonic() - tick))
                if len(rows) % 8 == 0:
                    status("control")
                time.sleep(max(0, min(tick + args.period, deadline) - time.monotonic()))
            if not paced:
                status("end")
    except (Exception, KeyboardInterrupt) as exc:
        error = exc
        report["interrupted"] = str(exc) or type(exc).__name__
    finally:
        try:
            if paced:
                try:
                    report["qnn"] = paced_job.stop()
                    qnn = report["qnn"]
                    if error is None:
                        if (not qnn or qnn["returncode"] != 75 or not qnn["events"] or not qnn["signed_htp_runs"]
                                or not qnn["completed_decode_tokens"] or qnn["rpc_errors"]):
                            code = qnn["returncode"] if qnn else None
                            raise RuntimeError(f"未验证步间限流、签名 HTP、有效解码或合作停载（退出码 {code}）")
                        status("end")
                except Exception as exc:
                    if error is None:
                        error = exc
                        report["interrupted"] = str(exc)
                if fast_loop is not None:
                    fast_loop.stop()
                    report["fast_loop_log"] = fast_loop.read_log()
            if col._proc is not None:
                csv, meta = col.stop()
                phase = next((p for p in meta["phases"] if p["name"] == "control"), None)
                if phase is not None:
                    if paced:
                        report["metrics"] = summarize_paced(load_csv(csv), rows, phase, sch, report.get("qnn"), gear_table)
                        if error is not None and report["metrics"] is not None:
                            report["metrics"]["stage2_predictor_gate"] = False
                    else:
                        report["metrics"] = summarize(load_csv(csv), rows, phase, args.redline, sch.horizon)
        finally:
            stem.with_name(f"{tag}_log.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
            stem.with_name(f"{tag}_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            restore_screen(device, initial, launched)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if error:
        raise error


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=int, default=180)
    ap.add_argument("--period", type=float, default=4.0)
    ap.add_argument("--redline", type=float, default=41.5)
    ap.add_argument("--mode", choices=("npu", PACED_MODE, "hold", "ema", "off"), default=DEFAULT_MODE,
                    help="默认三源预测；可回退到瞬时总功率 (hold)、6 秒 EMA (ema) 或关闭预算 (off)")
    pace = ap.add_mutually_exclusive_group()
    pace.add_argument("--npu-gears", help="动作条件预测使用独立标定得到的 NPU 挡位表 JSON")
    pace.add_argument("--npu-fixed-ms", type=int, help="固定 QNN 休眠毫秒，采挡位标定轨迹")
    ap.add_argument("--pace-cpu-gain", type=float,
                    help="显式覆盖慢环前馈的 CPU 系数（联合拟合结果）；默认沿用三源标定")
    ap.add_argument("--pace-frozen-rls", action="store_true",
                    help="冻结 theta 于离线先验（旧策略）；默认启用 Q_in 前馈慢速 theta2 漂移")
    ap.add_argument("--fast-loop", action="store_true",
                    help="启用设备端 100ms 快环抢占（getevent 触摸 + CPU/GPU 高载兖底）；仅限 npu-pace")
    ap.add_argument("--body-rc",
                    help="启用 calibrate_body_rc 双热容机身模型的报告 JSON（仅限 npu-pace；默认单热容）")
    ap.add_argument("--bg-w", type=float, default=GPU_PEAK_W, help="EGL 满占空比估计瓦数")
    ap.add_argument("--hysteresis", type=float, default=0.0, help="越线后恢复所需温差")
    ap.add_argument("--start-temp", type=float, help="以预热/冷却匹配闭环起始温度")
    ap.add_argument("--start-tol", type=float, default=.25)
    ap.add_argument("--condition-timeout", type=int, default=300)
    ap.add_argument("--cpu-pressure", action="store_true", help="软红线实验时添加独立的固定两核脉冲")
    ap.add_argument("--jank-control", action="store_true", help="额外按前台掉帧限制占空比")
    ap.add_argument("--fg", help="已在前台的应用包名；未指定时打开系统设置页")
    ap.add_argument("--video", help="设备上受控视频的 file:// 或 content:// URI")
    ap.add_argument("--battery-shadow", action="store_true", help="记录电池预测，不参与热预算或占空比")
    ap.add_argument("--charge-model", help="使用独立充电标定输出的 JSON")
    ap.add_argument("--tag", default="sched_closed_loop")
    args = ap.parse_args()
    has_pace = args.npu_gears is not None or args.npu_fixed_ms is not None
    if ((args.mode == PACED_MODE) != has_pace or (has_pace and (args.cpu_pressure or args.battery_shadow))
            or (args.npu_fixed_ms is not None and not 0 <= args.npu_fixed_ms <= QNN_PACE_MAX_MS)
            or (args.pace_cpu_gain is not None and (not has_pace or not 0 <= args.pace_cpu_gain <= 8))
            or (args.body_rc is not None and args.mode != PACED_MODE)
            or (args.pace_frozen_rls and args.mode != PACED_MODE)
            or (args.fast_loop and args.mode != PACED_MODE)):
        ap.error("npu-pace 需要 --npu-gears 或 --npu-fixed-ms，且不使用 EGL/CPU 压力或电池影子分支；--body-rc/--pace-frozen-rls/--fast-loop 仅限 npu-pace")
    if args.charge_model and not args.battery_shadow:
        ap.error("--charge-model 需要 --battery-shadow")
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) or not 20 <= args.duration <= 300
            or not 2 <= args.period <= 6 or not 38 <= args.redline <= 44.5
            or not 0 < args.bg_w <= 24 or not 0 <= args.hysteresis <= 1
            or not 0 < args.start_tol <= .5 or not 10 <= args.condition_timeout <= 1800
            or (args.start_temp is not None and not 30 <= args.start_temp < args.redline)
            or (args.video is not None and not args.video.startswith(("file://", "content://")))):
        ap.error("参数超出实验范围")
    run_experiment(args)


if __name__ == "__main__":
    main()