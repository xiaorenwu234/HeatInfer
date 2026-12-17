"""性能余量预测/分析层 (独立于 select_npu_gear 闭环)。

三个组件, 仅依赖 Scheduler.predict_path/paced_path/source_terms 与标定参数:
  1. PerfCeiling        温度 → 各核 freq cap 占比 → 加权聚合算力 (分段线性, heat 包络)
  2. ThermalHysteresis  厂商限频档的进入/退出阈值状态机 (升温过 entry 降档,
                        降温须低于 exit 才升档, 复现迟滞)
  3. PerformanceLossEstimator  动作 → T2(t) → sensor_T(t) → 迟滞演化 → cap(t)
                        → 未来性能损失指标 + 候选动作排序

标定参数来自 fit_perf_model.py 产出的 results/perf_headroom_params.json:
  {sensor, levels:[{cap_pct, freq_khz, entry_C, exit_C}], mapping_points,
   aggregate_weights, t2_to_sensor:{slope, intercept}, cpu7_hw_khz}

不引入双热容/电池分支; T2 由调用方传入的 scheduler 预测。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PARAMS = os.path.join(HERE, "..", "results", "perf_headroom_params.json")


def load_params(path=None):
    with open(path or DEFAULT_PARAMS) as f:
        return json.load(f)


class PerfCeiling:
    """温度 → 性能上限占比。mapping_points 为 heat 包络 (sensor_T, cap_pct),
    cap 随温度升高单调不增; 用分段线性插值, 端点外钳位。"""

    def __init__(self, params):
        pts = np.asarray(params["mapping_points"], dtype=float)
        # 按温度升序, 保证插值单调
        order = np.argsort(pts[:, 0])
        self.T = pts[order, 0]
        self.cap_pct = pts[order, 1]
        self.weights = params.get("aggregate_weights",
                                  {"cpu0": 0.15, "cpu4": 0.35, "cpu7": 0.50})
        self.hw_khz = params.get("cpu7_hw_khz", 3302400)

    def cap(self, sensor_T):
        """单点或数组: 返回 cap 占比 (0-100)。"""
        T = np.asarray(sensor_T, dtype=float)
        return np.interp(T, self.T, self.cap_pct)

    def aggregate_cap(self, sensor_T, core_caps=None):
        """按 big/prime 加权聚合算力占比。
        core_caps 给定时按各核实测占比加权; 否则以 prime(cpu7) 上限为代表
        (各核同步限频时聚合占比≈prime 占比, 权重和归一)。"""
        if core_caps is not None:
            w = self.weights
            total = sum(w.get(k, 0.0) for k in core_caps)
            if total <= 0:
                return float(self.cap(sensor_T))
            return float(sum(w.get(k, 0.0) * v for k, v in core_caps.items()) / total)
        return float(self.cap(sensor_T))


class ThermalHysteresis:
    """离散限频档状态机。levels 按 cap_pct 降序 (索引 0 = 最优/满速)。
    升温: T 越过下一档 entry_C 才降档; 降温: T 低于当前档 exit_C 才升档。
    entry/exit 缺失的档用相邻档阈值兜底, 保证状态机总能演化。"""

    def __init__(self, levels):
        self.levels = sorted(levels, key=lambda r: r["cap_pct"], reverse=True)
        self.n = len(self.levels)
        self.idx = 0
        self._entry = [r.get("entry_C") for r in self.levels]
        self._exit = [r.get("exit_C") for r in self.levels]

    def reset(self, sensor_T=None, cap_pct=None):
        """按初始温度或初始占比设定起始档。"""
        if cap_pct is not None:
            caps = np.array([r["cap_pct"] for r in self.levels])
            self.idx = int(np.argmin(np.abs(caps - cap_pct)))
        elif sensor_T is not None:
            # 从最优档出发, 按 entry 阈值逐级降档到与温度相符的档
            self.idx = 0
            self.step(sensor_T)
        else:
            self.idx = 0
        return self

    def _entry_of(self, k):
        v = self._entry[k]
        if v is not None:
            return v
        # 兜底: 用相邻档已知 entry 的均值
        known = [e for e in self._entry if e is not None]
        return float(np.mean(known)) if known else np.inf

    def _exit_of(self, k):
        v = self._exit[k]
        if v is not None:
            return v
        known = [e for e in self._exit if e is not None]
        return float(np.mean(known)) if known else -np.inf

    def step(self, sensor_T):
        """按当前温度演化一档 (允许多级跳变以处理大温差)。返回当前占比。"""
        T = float(sensor_T)
        # 升温降档: 越过下一档 entry
        while self.idx + 1 < self.n and T >= self._entry_of(self.idx + 1):
            self.idx += 1
        # 降温升档: 低于当前档 exit
        while self.idx > 0 and T <= self._exit_of(self.idx):
            self.idx -= 1
        return self.current_cap()

    def current_cap(self):
        return float(self.levels[self.idx]["cap_pct"])

    def current_level(self):
        return self.idx


class PerformanceLossEstimator:
    """动作条件未来性能损失估计。"""

    def __init__(self, params):
        self.params = params
        self.ceiling = PerfCeiling(params)
        self.levels = params["levels"]
        m = params.get("t2_to_sensor") or {}
        self.t2_slope = float(m.get("slope", 1.0))
        self.t2_intercept = float(m.get("intercept", 0.0))

    def sensor_from_t2(self, t2):
        """RC 模型预测的 T2(quiet) → 标定选定的限频驱动传感器温度。"""
        return self.t2_slope * np.asarray(t2, dtype=float) + self.t2_intercept

    def estimate(self, scheduler, state, pc, pg, npu_w, theta,
                 horizon=None, dt=1.0, init_cap=None):
        """给定动作 (npu_w 等效入热) 预测未来 cap 轨迹与损失指标。
        返回 {mean_cap_loss, min_cap, integral_loss, time_below_50pct,
              cap_path, sensor_path, t2_path}。"""
        t2_path = np.asarray(scheduler.paced_path(state, pc, pg, npu_w, theta),
                             dtype=float)
        if horizon is not None:
            t2_path = t2_path[:int(horizon) + 1]
        sensor_path = self.sensor_from_t2(t2_path)
        hyst = ThermalHysteresis(self.levels)
        hyst.reset(sensor_T=sensor_path[0], cap_pct=init_cap)
        cap_path = np.array([hyst.step(T) for T in sensor_path])
        loss = 100.0 - cap_path
        return {
            "mean_cap_loss": float(np.mean(loss)),
            "min_cap": float(np.min(cap_path)),
            "integral_loss": float(np.sum(loss) * dt),
            "time_below_50pct": float(np.sum(cap_path < 50.0) * dt),
            "cap_path": cap_path.tolist(),
            "sensor_path": sensor_path.tolist(),
            "t2_path": t2_path.tolist(),
        }

    def compare_actions(self, scheduler, state, pc, pg, theta, actions,
                        horizon=None, dt=1.0, init_cap=None):
        """actions: [(name, npu_w), ...]。按未来平均性能损失升序排序。
        返回 [{name, npu_w, **metrics}, ...]。"""
        out = []
        for name, npu_w in actions:
            m = self.estimate(scheduler, state, pc, pg, npu_w, theta,
                              horizon=horizon, dt=dt, init_cap=init_cap)
            m.pop("cap_path"), m.pop("sensor_path"), m.pop("t2_path")
            out.append({"name": name, "npu_w": float(npu_w), **m})
        out.sort(key=lambda r: r["mean_cap_loss"])
        return out