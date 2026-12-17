"""CPU Performance Ceiling Predictor (CPU 性能上限预测器)。

动作条件的热性能状态转移预测层, 独立于 select_npu_gear 闭环。
仅依赖 Scheduler.predict_path/paced_path/source_terms 与标定参数。

边界声明 (本版):
  - 以 CPU7 (prime) 频率上限为主指标; CPU4 归一化已修正, CPU5 簇与 GPU 未纳入。
  - aggregate_weights 为启发式, 不参与主预测路径。
  - 尚未引入前台需求 D_fg, 故称 CPU Performance Ceiling Predictor 而非完整
    Performance Headroom Predictor (H_r = C_r - D_fg,r 留待后续)。

组件:
  1. PerfCeiling        温度 → cap 占比 (分段线性, heat 包络)
  2. StepCeiling        无迟滞阶梯模型 (cap = staircase(T)), 强基线
  3. ThermalHysteresis  进入/退出阈值状态机 (方向门控防振荡, 未辨识 exit 不用全局均值)
  4. CpuPerformanceCeilingPredictor  动作 → T2(t) → sensor_T(t) → 状态演化 → cap(t)
                        → 反事实增量损失 + Time-to-Throttle + 候选动作排序

标定参数来自 fit_perf_model.py 的 results/perf_headroom_params.json:
  {sensor, levels:[{cap_pct, freq_khz, entry_C, exit_C}], mapping_points,
   models:{quiet:{...}, skin:{...}}, t2_to_sensor:{slope, intercept},
   aggregate_weights, cpu7_hw_khz, residual_std_C}

不引入双热容/电池分支; T2 由调用方传入的 scheduler 预测。
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PARAMS = os.path.join(HERE, "..", "results", "perf_headroom_params.json")


def load_params(path=None):
    with open(path or DEFAULT_PARAMS) as f:
        return json.load(f)


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class PerfCeiling:
    """温度 → 性能上限占比。mapping_points 为 heat 包络 (sensor_T, cap_pct),
    cap 随温度升高单调不增; 分段线性插值, 端点外钳位。"""

    def __init__(self, params):
        pts = np.asarray(params["mapping_points"], dtype=float)
        order = np.argsort(pts[:, 0])
        self.T = pts[order, 0]
        self.cap_pct = pts[order, 1]
        # 启发式权重, 仅供 aggregate_cap 诊断, 不参与 estimate 主路径。
        self.weights = params.get("aggregate_weights",
                                  {"cpu0": 0.15, "cpu4": 0.35, "cpu7": 0.50})
        self.hw_khz = params.get("cpu7_hw_khz", 3302400)

    def cap(self, sensor_T):
        T = np.asarray(sensor_T, dtype=float)
        return np.interp(T, self.T, self.cap_pct)

    def aggregate_cap(self, sensor_T, core_caps=None):
        """按 big/prime 加权聚合 (启发式)。core_caps 给定时按各核占比加权;
        否则以 prime(cpu7) 上限为代表。未接入 estimate 主路径。"""
        if core_caps is not None:
            w = self.weights
            total = sum(w.get(k, 0.0) for k in core_caps)
            if total <= 0:
                return float(self.cap(sensor_T))
            return float(sum(w.get(k, 0.0) * v for k, v in core_caps.items()) / total)
        return float(self.cap(sensor_T))


class StepCeiling:
    """无迟滞阶梯模型: cap(T) = 进入阈值不超过 T 的最深档。
    供 Quiet-Step / Skin-Step 基线, 以及未辨识 exit 的对称 fallback。"""

    def __init__(self, levels):
        self.levels = sorted(levels, key=lambda r: r["cap_pct"], reverse=True)
        self._entry = [r.get("entry_C") for r in self.levels]

    def cap(self, sensor_T):
        T = np.asarray(sensor_T, dtype=float)
        flat = T.ravel()
        out = np.empty(len(flat))
        for i, x in enumerate(flat):
            k = 0
            for j in range(1, len(self.levels)):
                e = self._entry[j]
                if e is not None and x >= e:
                    k = j
            out[i] = self.levels[k]["cap_pct"]
        return out.reshape(T.shape) if T.ndim else float(out[0])

    def level(self, sensor_T):
        x = float(sensor_T)
        k = 0
        for j in range(1, len(self.levels)):
            e = self._entry[j]
            if e is not None and x >= e:
                k = j
        return k


class ThermalHysteresis:
    """离散限频档状态机。levels 按 cap_pct 降序 (索引 0 = 最优/满速)。

    方向门控: 升温 (T>=上一拍) 只允许降档, 降温只允许升档, 消除同拍
    先降后升的振荡。升温允许多级跳变 (响应大温差); 降温单步升档 (逐级恢复,
    不跳档)。

    未辨识 exit (null): 回退用该档 entry 作对称边界 (无迟滞), 并标记 uncertain;
    禁止用其它档退出温度的全局均值填补 (那会使 exit>entry 导致进入即退出)。
    不变量 exit<=entry 由构造保证。"""

    def __init__(self, levels):
        self.levels = sorted(levels, key=lambda r: r["cap_pct"], reverse=True)
        self.n = len(self.levels)
        self.idx = 0
        self._entry = [r.get("entry_C") for r in self.levels]
        self._exit = [r.get("exit_C") for r in self.levels]
        self._last_T = None
        self._uncertain = False

    def reset(self, sensor_T=None, cap_pct=None):
        """按实测 cap 重新校正状态 (在线 re-sync), 或按初温设定起始档。"""
        self._last_T = None
        self._uncertain = False
        if cap_pct is not None:
            caps = np.array([r["cap_pct"] for r in self.levels])
            self.idx = int(np.argmin(np.abs(caps - cap_pct)))
        elif sensor_T is not None:
            self.idx = 0
            self.step(sensor_T)
        else:
            self.idx = 0
        return self

    def _entry_of(self, k):
        v = self._entry[k]
        return v if v is not None else np.inf

    def _exit_of(self, k):
        e = self._entry[k]
        v = self._exit[k]
        if v is None:
            # 未辨识: 对称 fallback (无迟滞), 标记不确定; 不用全局均值。
            self._uncertain = True
            v = e if e is not None else -np.inf
        # 守卫 exit<=entry, 杜绝进入即退出。
        if e is not None:
            v = min(v, e)
        return v

    def step(self, sensor_T):
        T = float(sensor_T)
        heating = True if self._last_T is None else T >= self._last_T
        if heating:
            while self.idx + 1 < self.n and T >= self._entry_of(self.idx + 1):
                self.idx += 1
        else:
            # 降温单步升档, 逐级恢复不跳档。
            if self.idx > 0 and T < self._exit_of(self.idx):
                self.idx -= 1
        self._last_T = T
        return self.current_cap()

    def current_cap(self):
        return float(self.levels[self.idx]["cap_pct"])

    def current_level(self):
        return self.idx

    def uncertainty(self):
        """返回未辨识退出阈值的档索引列表 (这些档的升档转移用对称 fallback)。"""
        return [k for k in range(1, self.n) if self._exit[k] is None]

    @property
    def uncertain(self):
        return self._uncertain or bool(self.uncertainty())


class CpuPerformanceCeilingPredictor:
    """动作条件 CPU 性能上限预测 + 反事实增量损失 + Time-to-Throttle。"""

    def __init__(self, params, residual_std=None):
        self.params = params
        self.ceiling = PerfCeiling(params)
        self.levels = sorted(params["levels"], key=lambda r: r["cap_pct"], reverse=True)
        self.step = StepCeiling(self.levels)
        m = params.get("t2_to_sensor") or {}
        self.t2_slope = float(m.get("slope", 1.0))
        self.t2_intercept = float(m.get("intercept", 0.0))
        # 温度预测残差 std (°C), 由独立验证轨迹校准, 用于 throttle_probability。
        self.residual_std = residual_std if residual_std is not None \
            else params.get("residual_std_C")

    def set_residual_std(self, std):
        self.residual_std = float(std)

    def sensor_from_t2(self, t2):
        return self.t2_slope * np.asarray(t2, dtype=float) + self.t2_intercept

    def _t2_path(self, scheduler, state, pc, pg, npu_w, theta, horizon, dt):
        """真延长 horizon: 临时设 scheduler.horizon 生成对应长度路径, 再按 dt 重采样。"""
        n_sec = int(round(horizon))
        old = scheduler.horizon
        try:
            scheduler.horizon = n_sec
            raw = np.asarray(scheduler.paced_path(state, pc, pg, npu_w, theta), dtype=float)
        finally:
            scheduler.horizon = old
        # raw 为 1s 步长 (n_sec+1 点); 重采样到 dt 网格。
        t_raw = np.arange(len(raw), dtype=float)
        n = int(round(horizon / dt)) + 1
        t_grid = np.arange(n, dtype=float) * dt
        return np.interp(t_grid, t_raw, raw), t_grid

    def _evolve(self, sensor_path, init_cap):
        hyst = ThermalHysteresis(self.levels)
        if init_cap is not None:
            hyst.reset(cap_pct=init_cap)
            hyst.step(sensor_path[0])
        else:
            hyst.reset(sensor_T=sensor_path[0])
        cap = np.array([hyst.step(T) for T in sensor_path])
        return cap, hyst

    def _next_entry(self, level_idx):
        """下一更低档的进入阈值 (sensor 域); 已是最深档则 None。"""
        if level_idx + 1 < len(self.levels):
            return self.levels[level_idx + 1].get("entry_C")
        return None

    def estimate(self, scheduler, state, pc, pg, npu_w, theta,
                 horizon=15.0, dt=1.0, init_cap=None):
        """预测动作 a 的未来 cap 轨迹与指标。参考路径=同初态同前台下暂停(npu_w=0)。
        返回 predicted_cap_path/min_cap/mean_cap_loss/integral_loss/time_below_50pct/
        incremental_debt/time_to_throttle/thermal_margin/throttle_probability/
        recovery_time/init_uncertain/uncertain_levels 及轨迹数组。"""
        t2_a, t_grid = self._t2_path(scheduler, state, pc, pg, npu_w, theta, horizon, dt)
        t2_ref, _ = self._t2_path(scheduler, state, pc, pg, 0.0, theta, horizon, dt)
        sensor_a = self.sensor_from_t2(t2_a)
        sensor_ref = self.sensor_from_t2(t2_ref)

        init_uncertain = init_cap is None
        cap_a, hyst_a = self._evolve(sensor_a, init_cap)
        cap_ref, _ = self._evolve(sensor_ref, init_cap)
        cap0 = cap_a[0]

        loss_abs = 100.0 - cap_a
        # 反事实增量: 相对暂停参考的正向额外损失占比, 梯形积分 (单位 s)。
        with np.errstate(divide="ignore", invalid="ignore"):
            inc = np.where(cap_ref > 0, np.maximum(cap_ref - cap_a, 0.0) / cap_ref, 0.0)
        incremental_debt = float(np.trapezoid(inc, dx=dt))
        integral_loss = float(np.trapezoid(loss_abs, dx=dt))
        time_below_50 = float(np.trapezoid((cap_a < 50.0).astype(float), dx=dt))

        # time_to_throttle: 首次 cap 低于当前 cap 的时刻。
        below = np.where(cap_a[1:] < cap0)[0]
        time_to_throttle = float(t_grid[1:][below[0]]) if len(below) else None

        # thermal_margin / throttle_probability: 相对下一档进入阈值。
        nxt = self._next_entry(hyst_a.current_level())
        max_sensor = float(np.max(sensor_a))
        if nxt is not None:
            thermal_margin = float(nxt - max_sensor)
            std = self.residual_std
            if std and std > 1e-6:
                throttle_probability = float(_norm_cdf((max_sensor - nxt) / std))
            else:
                throttle_probability = 1.0 if max_sensor >= nxt else 0.0
        else:
            thermal_margin = None
            throttle_probability = 0.0

        # recovery_time: 暂停参考路径恢复到最优观测档 (level0) 的时刻。
        best = self.levels[0]["cap_pct"]
        rec = np.where(cap_ref >= best - 1e-6)[0]
        recovery_time = float(t_grid[rec[0]]) if len(rec) else None

        return {
            "predicted_cap_path": cap_a.tolist(),
            "min_cap": float(np.min(cap_a)),
            "mean_cap_loss": float(np.mean(loss_abs)),
            "integral_loss": integral_loss,
            "time_below_50pct": time_below_50,
            "incremental_debt": incremental_debt,
            "time_to_throttle": time_to_throttle,
            "thermal_margin": thermal_margin,
            "throttle_probability": throttle_probability,
            "recovery_time": recovery_time,
            "init_uncertain": init_uncertain,
            "uncertain_levels": hyst_a.uncertainty(),
            "cap_path": cap_a.tolist(),
            "ref_cap_path": cap_ref.tolist(),
            "sensor_path": sensor_a.tolist(),
            "t2_path": t2_a.tolist(),
            "t_grid": t_grid.tolist(),
        }

    def compare_actions(self, scheduler, state, pc, pg, theta, actions,
                        horizon=15.0, dt=1.0, init_cap=None):
        """actions: [(name, npu_w), ...]。按反事实增量损失升序排序; 并列时
        优先 time_to_throttle 更长 / thermal_margin 更大者 (红线内无档位差异
        时仍可区分未来风险)。返回 [{name, npu_w, **metrics}, ...]。"""
        out = []
        for name, npu_w in actions:
            m = self.estimate(scheduler, state, pc, pg, npu_w, theta,
                              horizon=horizon, dt=dt, init_cap=init_cap)
            for k in ("cap_path", "ref_cap_path", "sensor_path", "t2_path",
                      "t_grid", "predicted_cap_path"):
                m.pop(k, None)
            out.append({"name": name, "npu_w": float(npu_w), **m})

        def key(r):
            ttt = r["time_to_throttle"]
            margin = r["thermal_margin"]
            return (r["incremental_debt"],
                    -(ttt if ttt is not None else float("inf")),
                    -(margin if margin is not None else float("inf")))
        out.sort(key=key)
        return out


# 向后兼容别名 (旧脚本/报告引用)。
PerformanceLossEstimator = CpuPerformanceCeilingPredictor