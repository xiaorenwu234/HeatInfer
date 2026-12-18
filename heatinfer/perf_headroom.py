"""CPU Performance Ceiling Predictor (CPU 性能上限预测器)。

动作条件的热性能状态转移预测层, 独立于 select_npu_gear 闭环。
仅依赖 Scheduler.predict_path/paced_path/source_terms 与标定参数。

边界声明 (本版):
  - 以 CPU7 (prime) 频率上限为主指标; CPU4 归一化已修正, CPU5 簇与 GPU 未纳入
    (四频率域 domains 标定列为下一步, 探针已采集 policy0/2/5/7 上限)。
  - aggregate_weights 为启发式, 不参与主预测路径。
  - 尚未引入前台需求 D_fg, 故称 CPU Performance Ceiling Predictor 而非完整
    Performance Headroom Predictor (H_r = C_r - D_fg,r 留待后续)。

组件:
  1. PerfCeiling        温度 → cap 占比 (分段线性, heat 包络)
  2. StepCeiling        无迟滞阶梯模型 (cap = staircase(T)), 强基线
  3. ThermalHysteresis  进入/退出阈值状态机 (方向门控防振荡, 未辨识 exit 不用全局均值)
  4. CpuPerformanceCeilingPredictor  动作 → T2(t) → sensor_T(t) → 状态演化 → cap(t)
                        → 反事实增量损失 + Time-to-Throttle + 候选动作排序
                        + estimate_sequence 动作序列 (执行时序) 预测

模型选择接通: params["selected_model"] (如 "Quiet-Step"/"Quiet-Hysteresis"/"quiet")
决定 cap 模型类型 (step/hyst) 与传感器; 缺省回退 params["sensor"] + 迟滞状态机。

标定参数来自 fit_perf_model.py 的 results/perf_headroom_params.json:
  {sensor, selected_model, levels:[{cap_pct, freq_khz, entry_C, exit_C}],
   mapping_points, models:{quiet:{levels,mapping_points,t2_to_sensor}, skin:{...}},
   t2_to_sensor:{slope, intercept}, sensor_lead_s, aggregate_weights, cpu7_hw_khz,
   residual_std_C, peak_residual_std_C:{"4":s4,"15":s15,...}}

sensor_lead_s (quiet 域超前校正, 仅训练轨迹 heat 段 k<=15 标定):
quiet 为快响应虚拟传感器, 对功率阶跃的初始斜率约为板温 T2 的 3 倍;
恒等映射 quiet=T2 会使端到端降档时刻系统性滞后。校正 quiet = T2 + lead*dT2/dt
只修短窗斜率失配。

models.quiet.sensor_dyn {slope_gain_per_pp, lead_gate_cap} (快节点传感器动力学):
长窗 (>=30s) 残差由节流饱和主导。拆因结论: 残差由绝对档位驱动而非
窗内降档——深档起报窗口窗内零降档但残差最大 (cap~45 组 r60=-3.99°C);
实测 quiet/T2 斜率比随档位单调下降 (64%档 0.92 → 44.8%档 0.41)。
结构: quiet[k] = quiet[0] + Σ clip(b*cap[j]*power_frac,0.05,1.5)*ΔT2[j]
      + lead*clip(cap[0]/cap_ref,0,1)*dT2/dt
power_frac = npu_w/标定满功率: 低功率入热下 quiet/T2 斜率比更小 (饱和更深),
增益随功率正比缩放, 使低挡 paced/长 on 交替标定轨迹可参与拟合
(分档位饱和轨迹 perf_sweep_cal_* 补盲)。cap_ref 取满速轨迹初档而非
全局最高档 (低挡冷启动可能出现更高 OPP 档, 用全局 max 会削弱满速
初档 lead 门控致降档推迟)。
短窗 (<=onset_s) 保持 lead-only, 经 ramp_s 线性渐入动力学修正:
训练扫描深档平台长达百秒, 平均斜率比混合了快响应初期与后期饱和;
独立测试短窗看到的是初期快响应 (比≈1), 全程施加增益会推迟降档时刻。
cap 路径由状态机沿修正后 sensor 演化, 与传感器互为因果, 定点迭代
3 轮收敛, 初始档用实测 init_cap 锚定 (当前 cap 决定当前 quiet 斜率,
是物理因果而非预测量)。b 仅训练轨迹 heat 段以实测 cap 为 oracle 标定
(多 horizon 均衡目标, 不泄漏测试集); lead 沿用 sensor_lead_s 独立标定值。
缺省 (无 sensor_dyn) 退回 lead-only。功率/时长门控: 仅当
npu_w >= power_gate_frac*calibrated_npu_w 且持续高功率时长
power_elapsed_s >= min_elapsed_s 时启用 (调用方未提供功率上下文时
按持续满功率处理, 与 estimate 语义一致); 门控分数以下 (极低挡/pure CPU)
与交替短 on 段未标定, 施加增益会误抑制升温推迟降档。
estimate_sequence 的动力学门控为逐时间步演化 (评审 P0-1 因果性):
每步增量按当前功率 P_k 与截至当前连续高功率时长 tau_k 门控,
未来动作不影响此前预测 (相同功率轨迹/相同动作前缀 → 相同前缀预测,
MPC/动作序列搜索的基础条件)。恒定单动作与 estimate 逐位一致,
全程暂停逐步关闭修正; 暂停后 tau 清零, 重新运行需再积累 min_elapsed_s。
lead 仅满速持续加热扫描 (npu_max) 标定 (低挡/交替混入会拉漂 lead)。
阈值/包络标定只用满速持续加热轨迹: 厂商降档 entry 受升温速率影响,
低挡冷启动慢扫参与中位数合并会拉漂 entry 破坏事件匹配。
已排除结构 (负结果): 相对/绝对锚定漏积分与 LPF 降档修正 (深档零降档
窗口无法解释)、静态饱和映射、无 ramp 全程增益 (短窗降档时刻泛化退化)。

throttle_probability 的 sigma 优先取按预测范围标定的峰值残差 std
(peak_residual_std_C, e_H = max 实测 - max 预测, 见 validate_perf_models.py),
按 horizon 线性插值 (端点夹持); 缺省回退 residual_std_C。风险用瞬时
预测温度 (k>=1) 而非前缀峰值: 当前温度已被观测 (残差为零), 不确定性
只作用于未来增量 — 前缀峰值含 T0 会在冷却分支产生与动作无关的下界
Phi((T0-entry)/sigma_h), 使临界初态下任何动作 (含暂停) 都不可行
(第六轮评审 P0)。升温分支 sensor 单调, 瞬时=峰值, 行为不变。
高斯 CDF 为一阶近似, 条件残差/首次越界采样校准列为后续。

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
    不变量 exit<=entry 由构造保证。

    未辨识 entry (null, 如冷启动偶现的更高 OPP 档): 升温扫描越过该档直达
    温度可确认的最深已知档 (不得把未知阈值当 +inf 锁死状态机), 被越过档
    记入不确定集; 降温仍单步逐级恢复。"""

    def __init__(self, levels):
        self.levels = sorted(levels, key=lambda r: r["cap_pct"], reverse=True)
        self.n = len(self.levels)
        self.idx = 0
        self._entry = [r.get("entry_C") for r in self.levels]
        self._exit = [r.get("exit_C") for r in self.levels]
        self._last_T = None
        self._uncertain = False
        self._skipped_unknown = set()

    def reset(self, sensor_T=None, cap_pct=None):
        """按实测 cap 重新校正状态 (在线 re-sync), 或按初温设定起始档。
        cap_pct 与 sensor_T 同时给定: 以实测 cap 定档, sensor_T 仅建立方向
        基准 (首点不转移, 保证实测初档不被模型首拍覆盖)。"""
        self._last_T = None
        self._uncertain = False
        self._skipped_unknown = set()
        if cap_pct is not None:
            caps = np.array([r["cap_pct"] for r in self.levels])
            self.idx = int(np.argmin(np.abs(caps - cap_pct)))
            if sensor_T is not None:
                self._last_T = float(sensor_T)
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
            # 升温: 扫描更深已知 entry, 越过未辨识 entry 的中间档 (未知阈值
            # 不等于不可跨越, 否则顶档 entry=null 会锁死整条降档链),
            # 直达温度可确认的最深档; 被越过档记入不确定集。
            target = self.idx
            for k in range(self.idx + 1, self.n):
                e = self._entry[k]
                if e is None:
                    continue
                if T >= e:
                    target = k
            if target > self.idx:
                for k in range(self.idx + 1, target):
                    if self._entry[k] is None:
                        self._skipped_unknown.add(k)
                self.idx = target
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
        """不确定档索引: 未辨识 exit (升档用对称 fallback) + 升温时被越过的
        未辨识 entry 档 (实际转移可能早于模型确认的深档)。"""
        ks = {k for k in range(1, self.n) if self._exit[k] is None}
        return sorted(ks | self._skipped_unknown)

    @property
    def uncertain(self):
        return self._uncertain or bool(self.uncertainty())


class CpuPerformanceCeilingPredictor:
    """动作条件 CPU 性能上限预测 + 反事实增量损失 + Time-to-Throttle。"""

    def __init__(self, params, residual_std=None):
        self.params = params
        self.ceiling = PerfCeiling(params)
        # selected_model 接通: "Quiet-Step"/"Skin-Hysteresis"/裸 sensor 名。
        sel = params.get("selected_model") or params.get("sensor") or "quiet"
        self.selected_model_name = sel
        if "-" in sel:
            sensor_part, kind_part = sel.split("-", 1)
            self.model_kind = "step" if kind_part.lower() == "step" else "hyst"
            sensor = sensor_part.lower()
        else:
            self.model_kind = "hyst"
            sensor = sel.lower()
        if sensor not in ("quiet", "skin", "cpuss_max"):
            sensor = params.get("sensor", "quiet")
        self.model_sensor = sensor
        m = (params.get("models") or {}).get(sensor) or {}
        self.levels = sorted(m.get("levels") or params["levels"],
                             key=lambda r: r["cap_pct"], reverse=True)
        self.step = StepCeiling(self.levels)
        # T2→sensor 映射: 优先每模型自带 (fit 产出), 回退全局 t2_to_sensor。
        tm = m.get("t2_to_sensor") or params.get("t2_to_sensor") or {}
        self.t2_slope = float(tm.get("slope", 1.0))
        self.t2_intercept = float(tm.get("intercept", 0.0))
        # quiet 域超前校正 (s): 仅对 quiet 传感器生效 (skin 映射已含静态斜率)。
        self.sensor_lead_s = float(params.get("sensor_lead_s") or 0.0)
        # 快节点传感器动力学 (quiet 域): 档位依赖斜率增益 + 门控 lead。
        sd = m.get("sensor_dyn") or {}
        self.dyn_gain = float(sd.get("slope_gain_per_pp") or 0.0)
        self.dyn_gate_cap = float(sd.get("lead_gate_cap") or 0.0)
        self.dyn_onset_s = float(sd.get("onset_s", 15.0))
        self.dyn_ramp_s = float(sd.get("ramp_s", 10.0))
        # 功率/时长门控 (标定条件: 持续满功率; 见模块 docstring)。
        self.dyn_calibrated_w = float(sd.get("calibrated_npu_w") or 0.0)
        self.dyn_power_frac = float(sd.get("power_gate_frac", 0.9))
        self.dyn_min_elapsed_s = float(sd.get("min_elapsed_s", 45.0))
        # 连续热状态 (第六轮 M1.2/M1.4 消融, 缺省 0=硬门控旧行为):
        # z_{k}=α z_{k-1}+(1-α)·clip(P/P_cal,0,1), α=exp(-Δt/τ), 停止推理
        # 自然衰减, 再次启动继承剩余状态 — 替代 45s 硬时长清零。
        self.dyn_state_tau_s = float(sd.get("state_tau_s") or 0.0)
        # 温度预测残差 std (°C): 全局回退值 + 按 horizon 标定的峰值残差。
        self.residual_std = residual_std if residual_std is not None \
            else params.get("residual_std_C")
        self.peak_residual_std = dict(params.get("peak_residual_std_C") or {})

    def set_residual_std(self, std):
        self.residual_std = float(std)

    def set_peak_residual_std(self, mapping):
        """按预测范围标定的峰值残差 std {"15": s15, ...} (°C)。"""
        self.peak_residual_std = {str(k): float(v) for k, v in mapping.items()}

    def _sigma_for(self, horizon):
        """throttle_probability 的 sigma: 按 horizon 在标定点间线性插值
        (端点夹持), 缺省回退全局 residual_std。不同 horizon 的残差不可
        混用。第六轮评审: 最近邻匹配在 45->46s 产生 sigma 跳变
        (0.2647->0.7002), 风险可行边界随之突变 (40.771->40.213°C);
        插值消除非物理不连续。sigma 随 h 不减, 前缀 max 保证 F(h) 单调。"""
        if self.peak_residual_std:
            keys = sorted(float(k) for k in self.peak_residual_std)
            vals = []
            for k in keys:
                ks = str(int(k)) if str(int(k)) in self.peak_residual_std else str(k)
                vals.append(float(self.peak_residual_std[ks]))
            h = float(horizon)
            if h <= keys[0]:
                return vals[0]
            if h >= keys[-1]:
                return vals[-1]
            for i in range(len(keys) - 1):
                if keys[i] <= h <= keys[i + 1]:
                    w = (h - keys[i]) / (keys[i + 1] - keys[i])
                    return vals[i] + w * (vals[i + 1] - vals[i])
        return self.residual_std

    @staticmethod
    def _causal_gradient(y, dt):
        """因果后向差分 (第五轮评审 P1): grad[k]=(y[k]-y[k-1])/(t_k-t_(k-1)),
        grad[0]=0 (无历史)。前缀一致: k 处值仅依赖 [0,k], 不随窗口延伸
        改变 (np.gradient 末端单侧差分随 horizon 变, 中心差分 peek k+1,
        均破坏概率前缀嵌套与严格因果); 标定 (fit_sensor_lead) 同口径。"""
        y = np.asarray(y, dtype=float)
        g = np.zeros_like(y)
        if len(y) > 1:
            tk = np.asarray(dt, dtype=float) if np.ndim(dt) else \
                np.arange(len(y), dtype=float) * float(dt)
            g[1:] = np.diff(y) / np.diff(tk)
        return g

    def sensor_from_t2(self, t2, dt=1.0):
        t2 = np.asarray(t2, dtype=float)
        s = self.t2_slope * t2 + self.t2_intercept
        if self.model_sensor == "quiet" and self.sensor_lead_s and t2.ndim and len(t2) > 1:
            # 超前校正: quiet 快响应, 用预测 T2 斜率补偿初始斜率失配。
            # 梯度按真实时间单位 (dt 或实际时间网格), 否则改步长即改预测;
            # 因果后向差分保证前缀一致 (首点不 peek 未来, 评审 P0-3/P1)。
            s = s + self.sensor_lead_s * self._causal_gradient(s, dt)
        return s

    def _dyn_enabled(self, npu_w=None, power_elapsed_s=None):
        if not (self.model_sensor == "quiet" and self.dyn_gain > 0.0
                and self.dyn_gate_cap > 0.0):
            return False
        # 功率门控: 仅满功率附近启用 (低挡/pure CPU 负荷未标定)。
        if npu_w is not None and self.dyn_calibrated_w > 0.0:
            if float(npu_w) < self.dyn_power_frac * self.dyn_calibrated_w:
                return False
        # 时长门控: 持续高功率不足时 quiet 未达饱和 (交替短 on 段)。
        if power_elapsed_s is not None:
            if float(power_elapsed_s) < self.dyn_min_elapsed_s:
                return False
        return True

    def _step_power_gate(self, power_grid, t_grid, power_elapsed_s=None):
        """逐时间步动力学门控 (评审 P0-1): 返回 (gate, power_frac) 数组。
        增量 into k 覆盖区间 (t_(k-1), t_k], 用左端点功率 P_(k-1) 判定
        (因果: t_k 预测仅依赖 [0,t_k) 的动作, 分叉时刻动作不泄漏进
        此前预测); gate[k] = 基础条件 ∧ P>=门控分数×标定满功率 ∧
        tau>=min_elapsed_s, tau 为截至区间起点连续高功率时长
        (低功率步清零; 调用方未提供初始时长时按持续高功率处理,
        与 estimate 缺省语义一致)。g[k] 用 cap[k] 同口径。"""
        n = len(power_grid)
        gate = np.zeros(n, dtype=bool)
        pf = np.ones(n, dtype=float)
        if not (self.model_sensor == "quiet" and self.dyn_gain > 0.0
                and self.dyn_gate_cap > 0.0 and self.dyn_calibrated_w > 0.0):
            return gate, pf
        tk = np.asarray(t_grid, dtype=float) if np.ndim(t_grid) else \
            np.arange(n, dtype=float) * float(t_grid)
        hi = self.dyn_power_frac * self.dyn_calibrated_w
        tau = float("inf") if power_elapsed_s is None else float(power_elapsed_s)
        pf[0] = float(power_grid[0]) / self.dyn_calibrated_w
        for k in range(1, n):
            p = float(power_grid[k - 1])  # 区间左端点功率 (因果)
            pf[k] = p / self.dyn_calibrated_w
            gate[k] = (p >= hi) and (tau >= self.dyn_min_elapsed_s)
            step = float(tk[k] - tk[k - 1])
            tau = tau + step if p >= hi else 0.0
        return gate, pf

    def _step_power_state(self, power_grid, t_grid, z0=1.0):
        """连续热状态演化 (第六轮 M1.2/M1.4): 返回 (z, power_frac)。
        z∈[0,1] 为饱和状态 EMA: z_k=α z_(k-1)+(1-α)·clip(P_(k-1)/P_cal,0,1),
        α=exp(-Δt/τ)。用区间左端点功率 (因果, 与 _step_power_gate 同口径);
        低功率步 z 自然衰减不清零, 再次高功率继承剩余状态。
        z0 由调用方传入 (跨动作保留, M1.3); 缺省 1=持续高功率语义。"""
        n = len(power_grid)
        tk = np.asarray(t_grid, dtype=float) if np.ndim(t_grid) else \
            np.arange(n, dtype=float) * float(t_grid)
        z = np.zeros(n, dtype=float)
        pf = np.ones(n, dtype=float)
        z[0] = float(np.clip(z0, 0.0, 1.0))
        pf[0] = float(power_grid[0]) / self.dyn_calibrated_w
        tau = max(self.dyn_state_tau_s, 1e-6)
        for k in range(1, n):
            p = float(power_grid[k - 1])
            pf[k] = p / self.dyn_calibrated_w
            alpha = math.exp(-(tk[k] - tk[k - 1]) / tau)
            z[k] = alpha * z[k - 1] + (1.0 - alpha) * min(max(pf[k], 0.0), 1.0)
        return z, pf

    def _sensor_with_dyn(self, t2, cap_path, dt=1.0, power_frac=1.0, gate=None):
        """档位依赖斜率增益 + 门控 lead, 短窗 ramp 渐入 (cap 路径给定,
        供标定/迭代复用)。动力学路径 quiet[k] = quiet[0] + Σ g[j]*ΔT2[j]
        + lead*lg[k]*dT2/dt, g=clip(b*cap*power_frac,0.05,1.5),
        gate 给定时逐时间步门控 (评审 P0-1): 关闭步 g=1 (传感器随 T2 快响应,
        饱和亏缺保持不清零), lead 门控同步关闭 (lg=1), 全关闭时与
        lead-only 路径逐位一致; power_frac 可为标量或逐步数组
        (=P_k/标定满功率, 低功率入热饱和更深, g 随功率正比缩放);
        gate=None 为窗级恒定口径 (estimate/标定), lg=clip(cap[0]/cap_ref,0,1)。
        与 lead-only 路径按 w=clip((t-onset)/ramp,0,1) 混合 (短窗保持
        lead 行为, 避免深档平台平均增益推迟独立轨迹短窗降档时刻)。
        dt 可为标量步长或实际时间网格 (非均匀末端间隔用真实坐标)。"""
        t2 = np.asarray(t2, dtype=float)
        cap_path = np.asarray(cap_path, dtype=float)
        s_lead = self.sensor_from_t2(t2, dt)
        g = np.clip(self.dyn_gain * cap_path * np.asarray(power_frac, dtype=float),
                    0.05, 1.5)
        continuous = False
        if gate is not None:
            gate = np.asarray(gate)
            if gate.dtype.kind == "f":
                # 连续模式 (第六轮): gate=z∈[0,1], 增益在 1 (lead-only)
                # 与 g (完全饱和) 间线性混合; z 自身连续渐入, 不再用
                # onset/ramp 硬混合。
                continuous = True
                g = 1.0 + gate * (g - 1.0)
            else:
                g = np.where(gate, g, 1.0)
        inc = g[1:] * np.diff(t2)
        s_dyn = t2[0] + np.concatenate([[0.0], np.cumsum(inc)])
        if self.sensor_lead_s and len(t2) > 1:
            gate0 = float(np.clip(cap_path[0] / self.dyn_gate_cap, 0.0, 1.0))
            if gate is None:
                lg = gate0
            elif continuous:
                lg = 1.0 + gate * (gate0 - 1.0)
            else:
                lg = np.where(gate, gate0, 1.0)
            s_dyn = s_dyn + self.sensor_lead_s * lg * self._causal_gradient(t2, dt)
        k = np.asarray(dt, dtype=float) if np.ndim(dt) else \
            np.arange(len(t2), dtype=float) * float(dt)
        w = np.ones_like(k) if continuous else \
            np.clip((k - self.dyn_onset_s) / max(self.dyn_ramp_s, 1e-6), 0.0, 1.0)
        return s_lead + w * (s_dyn - s_lead)

    def _sensor_cap_path(self, t2, init_cap, dt=1.0, n_iter=3,
                         npu_w=None, power_elapsed_s=None, power_timeline=None,
                         dyn_state_init=None):
        """传感器/限频状态机耦合演化。无 sensor_dyn (或门控关闭) 时与
        _evolve(sensor_from_t2) 一致; 有动力学时 quiet 修正依赖预测 cap,
        cap 又依赖 quiet, 定点迭代: 首轮用 lead-only sensor 演化 cap, 随后
        逐轮用上一轮 cap 重算 sensor。初始档用实测 init_cap 锚定 (当前 cap
        决定当前 quiet 斜率, 是物理因果而非预测量; 不锚定会形成降档自强化
        滞后环)。power_timeline 给定 (与 t2 同网格的逐步功率 W) 时走
        逐时间步门控 (estimate_sequence, 评审 P0-1 因果性); 否则窗级恒定
        口径: npu_w/power_elapsed_s 缺省按持续满功率处理 (estimate 语义)。
        dt 可为标量步长或实际时间网格 (非均匀末端用真实坐标算梯度)。
        返回 (sensor_path, cap_path, meta)。"""
        t2 = np.asarray(t2, dtype=float)
        if power_timeline is not None:
            if self.dyn_state_tau_s > 0.0 and self.dyn_calibrated_w > 0.0:
                # 连续热状态模式 (第六轮 M1.2/M1.4): z0 由调用方传入
                # (跨动作保留 M1.3); 缺省按 power_elapsed_s 折算饱和度
                # (None=持续高功率 z0=1, 与 estimate 语义一致)。
                if dyn_state_init is not None:
                    z0 = float(dyn_state_init)
                elif power_elapsed_s is None:
                    z0 = 1.0
                else:
                    z0 = 1.0 - math.exp(-float(power_elapsed_s)
                                        / self.dyn_state_tau_s)
                gate, pf = self._step_power_state(power_timeline, dt, z0)
            else:
                gate, pf = self._step_power_gate(power_timeline, dt, power_elapsed_s)
            if not np.asarray(gate)[1:].any():
                sensor = self.sensor_from_t2(t2, dt)
                cap, meta = self._evolve(sensor, init_cap)
                return sensor, cap, meta
            cap = None
            for _ in range(n_iter):
                if cap is None:
                    sensor = self.sensor_from_t2(t2, dt)
                else:
                    if init_cap is not None:
                        cap = np.concatenate([[float(init_cap)], cap[1:]])
                    sensor = self._sensor_with_dyn(t2, cap, dt, power_frac=pf,
                                                   gate=gate)
                cap, meta = self._evolve(sensor, init_cap)
            return sensor, cap, meta
        if not self._dyn_enabled(npu_w, power_elapsed_s):
            sensor = self.sensor_from_t2(t2, dt)
            cap, meta = self._evolve(sensor, init_cap)
            return sensor, cap, meta
        cap = None
        pf = 1.0
        if npu_w is not None and self.dyn_calibrated_w > 0.0:
            pf = float(npu_w) / self.dyn_calibrated_w
        for _ in range(n_iter):
            if cap is None:
                sensor = self.sensor_from_t2(t2, dt)
            else:
                if init_cap is not None:
                    cap = np.concatenate([[float(init_cap)], cap[1:]])
                sensor = self._sensor_with_dyn(t2, cap, dt, power_frac=pf)
            cap, meta = self._evolve(sensor, init_cap)
        return sensor, cap, meta

    @staticmethod
    def _time_grid(horizon, dt):
        """预测时间网格: 0 起步长 dt, 非整除时保留 horizon 真实末端点
        (旧 floor 截断会遗漏最后不足一个 dt 的区间)。"""
        tg = np.arange(0.0, float(horizon) + 1e-9, float(dt))
        if tg[-1] < float(horizon) - 1e-9:
            tg = np.append(tg, float(horizon))
        return tg

    def _t2_path(self, scheduler, state, pc, pg, npu_w, theta, horizon, dt):
        """真延长 horizon: 临时设 scheduler.horizon 生成对应长度路径, 再按 dt 重采样。
        时间网格含 horizon 末端点 (非整除 dt 不外溢也不遗漏)。"""
        n_sec = int(math.ceil(horizon))
        old = scheduler.horizon
        try:
            scheduler.horizon = n_sec
            raw = np.asarray(scheduler.paced_path(state, pc, pg, npu_w, theta), dtype=float)
        finally:
            scheduler.horizon = old
        # raw 为 1s 步长 (n_sec+1 点); 重采样到 dt 网格 (含末端)。
        t_raw = np.arange(len(raw), dtype=float)
        t_grid = self._time_grid(horizon, dt)
        return np.interp(t_grid, t_raw, raw), t_grid

    def _evolve(self, sensor_path, init_cap):
        """沿 sensor 路径演化 cap。init_cap 给定时首点保持实测档 (re-sync),
        不被模型首拍覆盖; 方向基准设为 sensor_path[0]。
        返回 (cap 数组, meta{init_level, final_level, uncertain_levels})。"""
        sensor_path = np.asarray(sensor_path, dtype=float)
        if self.model_kind == "step":
            cap = np.asarray(self.step.cap(sensor_path), dtype=float)
            return cap, {"init_level": self.step.level(sensor_path[0]),
                         "final_level": self.step.level(sensor_path[-1]),
                         "uncertain_levels": []}
        hyst = ThermalHysteresis(self.levels)
        if init_cap is not None:
            hyst.reset(cap_pct=init_cap, sensor_T=sensor_path[0])
            init_level = hyst.current_level()
            cap = np.array([hyst.current_cap()]
                           + [hyst.step(T) for T in sensor_path[1:]])
        else:
            hyst.reset(sensor_T=sensor_path[0])
            init_level = hyst.current_level()
            cap = np.array([hyst.current_cap()]
                           + [hyst.step(T) for T in sensor_path[1:]])
        return cap, {"init_level": init_level,
                     "final_level": hyst.current_level(),
                     "uncertain_levels": hyst.uncertainty()}

    def _next_entry(self, level_idx):
        """初始档之下首个已辨识进入阈值 (sensor 域)。紧邻档 entry 未辨识时
        继续向更深档找 (未知阈值不等于零风险), 返回 (阈值, 是否越过未辨识档);
        其下无已知档则 (None, False)。"""
        skipped = False
        for k in range(level_idx + 1, len(self.levels)):
            e = self.levels[k].get("entry_C")
            if e is not None:
                return e, skipped
            skipped = True
        return None, False

    def _recovery_after(self, scheduler, state, pc, pg, theta, t2_end, cap_end,
                        target_cap, recovery_horizon, dt):
        """R(a): 动作结束后暂停推理 (前台 pc/pg 保持), 恢复到目标 cap 所需时间
        (自停止时刻起)。末态近似: 保持初始热点-板温差偏移 (准稳态), T2 取动作末
        预测值。返回 None = recovery_horizon 内无法恢复 (如前台持续负荷下
        稳态温度仍高于目标档退出阈值, 物理上不可恢复)。"""
        off_c = float(state[0]) - float(state[-1])
        off_g = float(state[1]) - float(state[-1])
        state_end = (t2_end + off_c, t2_end + off_g, t2_end)
        t2_p, t_grid = self._t2_path(scheduler, state_end, pc, pg, 0.0, theta,
                                     recovery_horizon, dt)
        # 恢复段 npu_w=0: 功率门控自然关闭 dyn (未标定零功率饱和动力学)。
        _, cap_p, _ = self._sensor_cap_path(t2_p, cap_end, t_grid, npu_w=0.0)
        rec = np.where(cap_p >= target_cap - 1e-6)[0]
        return float(t_grid[rec[0]]) if len(rec) else None

    def _metrics(self, scheduler, state, pc, pg, theta, t2_a, t2_ref, t_grid,
                 init_cap, horizon, dt, recovery_horizon, npu_w=None,
                 power_elapsed_s=None, power_timeline=None,
                 canonical_t2=None, canonical_timeline=None,
                 dyn_state_init=None):
        """公共指标计算: 反事实增量/TTT/初始档余量与概率/R(a)。"""
        sensor_a, cap_a, meta = self._sensor_cap_path(t2_a, init_cap, t_grid,
                                                      npu_w=npu_w,
                                                      power_elapsed_s=power_elapsed_s,
                                                      power_timeline=power_timeline,
                                                      dyn_state_init=dyn_state_init)
        sensor_ref, cap_ref, _ = self._sensor_cap_path(t2_ref, init_cap, t_grid, npu_w=0.0)
        init_uncertain = init_cap is None
        # OOD 初态: 实测 cap 超出已知最高档 (如冷机硬件满频 100%,
        # 标定轨迹未覆盖该 OPP) → 显式标记不确定, 预测不可静默采信。
        if init_cap is not None and \
                float(init_cap) > self.levels[0]["cap_pct"] + 0.5:
            init_uncertain = True
        cap0 = cap_a[0]

        loss_abs = 100.0 - cap_a
        # 反事实增量: 相对暂停参考的正向额外损失占比, 梯形积分 (单位 s)。
        with np.errstate(divide="ignore", invalid="ignore"):
            inc = np.where(cap_ref > 0, np.maximum(cap_ref - cap_a, 0.0) / cap_ref, 0.0)
        incremental_debt = float(np.trapezoid(inc, x=t_grid))
        integral_loss = float(np.trapezoid(loss_abs, x=t_grid))
        time_below_50 = float(np.trapezoid((cap_a < 50.0).astype(float), x=t_grid))

        # time_to_throttle: 首次 cap 低于当前 cap 的时刻。
        below = np.where(cap_a[1:] < cap0)[0]
        time_to_throttle = float(t_grid[1:][below[0]]) if len(below) else None

        # thermal_margin / throttle_probability: 用初始档 (演化前) 的下一档
        # 进入阈值。Bug 修复: 旧版用演化结束档, 导致已降档动作反而用更深档
        # 阈值算出更低风险, 动作间不可比。
        nxt, nxt_skipped = self._next_entry(meta["init_level"])
        max_sensor = float(np.max(sensor_a))
        if nxt is not None:
            thermal_margin = float(nxt - max_sensor)
            # 时间单调性 (评审 P0-2 / 第五轮 P1): 概率用原始 1s canonical
            # 路径计算 (canonical_t2/canonical_timeline 由调用方传入),
            # 不再从 dt 网格插值重建 — 降采样会抹平动作切换时刻, 且
            # 差分随窗口变致 dt 不一致; 原始路径 + 因果后向差分保证
            # 前缀一致, 任意 horizon/dt 下 F(h) 不减。sigma 按整数秒就近
            # 匹配标定窗口, 非标定查询点 (如 22s) 的前缀风险在更长查询
            # 中被保留, 修复最近邻 sigma 跳变致回落。
            ks = np.arange(0, int(math.floor(float(horizon) + 1e-9)) + 1)
            tg1 = ks.astype(float)
            if canonical_t2 is not None:
                t2_a1 = np.asarray(canonical_t2, dtype=float)[:len(ks)]
                tl1 = np.asarray(canonical_timeline, dtype=float)[:len(ks)] \
                    if canonical_timeline is not None else None
            else:
                t2_a1 = np.interp(tg1, t_grid, t2_a)
                tl1 = np.interp(tg1, t_grid, power_timeline) \
                    if power_timeline is not None else None
            sensor_p, _, _ = self._sensor_cap_path(
                t2_a1, init_cap, tg1, npu_w=npu_w,
                power_elapsed_s=power_elapsed_s, power_timeline=tl1,
                dyn_state_init=dyn_state_init)
            # 第六轮评审 P0: 风险用瞬时预测温度 sensor_p[k] (k>=1),
            # 不用前缀峰值 — 当前温度已被观测 (残差为零), 不确定性只
            # 作用于未来增量。旧版 peaks=max.accumulate 含 T0, 冷却分支
            # 产生与动作无关的下界 Phi((T0-entry)/sigma_h): T0=40.7/
            # entry=41.11/sigma60=0.70 时全程暂停 P60>=27.9%, 临界初态
            # 下任何动作都不可行 (可行边界 entry-1.2816*sigma_h=40.213°C,
            # 9/9 排序初态与 21/25 hist 初态全部越过)。升温分支 sensor
            # 单调, 瞬时=峰值, 行为不变; 冷却分支温度随时间下降, 风险
            # 正确衰减。前缀 max 仍保证 F(h) 不减。
            throttle_probability = 0.0
            for j in range(1, len(ks)):
                std = self._sigma_for(float(ks[j]))
                if std and std > 1e-6:
                    p_k = float(_norm_cdf((sensor_p[j] - nxt) / std))
                else:
                    p_k = 1.0 if sensor_p[j] >= nxt else 0.0
                if p_k > throttle_probability:
                    throttle_probability = p_k
        else:
            thermal_margin = None
            throttle_probability = 0.0

        # R(a): 动作结束后暂停, 恢复到初始观测档的时间 (自停止时刻起)。
        recovery_time = self._recovery_after(
            scheduler, state, pc, pg, theta, float(t2_a[-1]), float(cap_a[-1]),
            cap0, recovery_horizon, dt)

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
            "recovery_target_cap": cap0,
            "recovery_horizon_s": float(recovery_horizon),
            "init_uncertain": init_uncertain,
            "throttle_risk_uncertain": bool(nxt_skipped),
            "uncertain_levels": meta["uncertain_levels"],
            "initial_level": meta["init_level"],
            "final_level": meta["final_level"],
            "cap_path": cap_a.tolist(),
            "ref_cap_path": cap_ref.tolist(),
            "sensor_path": sensor_a.tolist(),
            "t2_path": t2_a.tolist(),
            "t_grid": t_grid.tolist(),
        }

    def estimate(self, scheduler, state, pc, pg, npu_w, theta,
                 horizon=15.0, dt=1.0, init_cap=None, recovery_horizon=120.0,
                 power_elapsed_s=None, dyn_state_init=None):
        """预测动作 a 的未来 cap 轨迹与指标。参考路径=同初态同前台下暂停(npu_w=0)。
        recovery_time 为 R(a): 动作结束后暂停 (前台保持) 恢复到初始档的时间
        (自停止时刻起); None = recovery_horizon 内不可恢复。

        Phase 0.1 统一预测接口: 恒定动作委托 estimate_sequence([(a,H)])
        同一底层演化 (_sensor_cap_path + 逐时间步门控/连续 z), 硬门控与
        连续门控两种模式都满足 estimate(a,H)=estimate_sequence([(a,H)],H);
        compare_actions/暂停反事实/恢复路径同用该演化。power_elapsed_s/
        dyn_state_init 透传 (缺省持续高功率语义不变)。"""
        return self.estimate_sequence(
            scheduler, state, pc, pg, theta, [(float(npu_w), float(horizon))],
            horizon=horizon, dt=dt, init_cap=init_cap, gear_w=None,
            recovery_horizon=recovery_horizon, power_elapsed_s=power_elapsed_s,
            dyn_state_init=dyn_state_init)

    @staticmethod
    def _step_response(timeline, basis, L):
        """分段恒定功率 timeline (1s 网格) 的阶跃响应叠加: 等价于
        按跳变 Δp_j·u(t-j) 叠加 basis (与段式 w·[u(t-s)-u(t-s+d)] 同解)。
        用于前台 pc/pg 时变功率 (评审 P1: cool/off 段前台停载)。"""
        out = np.zeros(L)
        tl = np.asarray(timeline, dtype=float)
        jumps = np.diff(np.concatenate([[0.0], tl[:L]]))
        for j in np.nonzero(jumps)[0]:
            ji = int(j)
            if 0 <= ji < L:
                out[ji:] += jumps[ji] * basis[:L - ji]
        return out

    def estimate_sequence(self, scheduler, state, pc, pg, theta, actions,
                          horizon=60.0, dt=1.0, init_cap=None, gear_w=None,
                          recovery_horizon=120.0, power_elapsed_s=None,
                          pc_timeline=None, pg_timeline=None,
                          dyn_state_init=None):
        """动作序列 (执行时序) 预测。actions=[(挡位, 持续秒), ...]。
        gear_w 给定时挡位解释为 sleep_ms (-1=暂停→0W), 否则解释为等效入热 W。
        序列总时长不足 horizon 的剩余时间按暂停处理。
        pc_timeline/pg_timeline (1s 网格, 长度 horizon+1) 给定时前台功率
        逐段时变 (评审 P1: cool/off 段前台停载 pc=0, 不再整轨固定),
        与 NPU 动作同用阶跃叠加 (scheduler 对 pc/pg/npu_w 仿射线性);
        缺省时前台恒为 pc/pg (与旧版一致)。

        方法: 单热容/双热容模型对 npu_w 均为线性, 用单位阶跃响应叠加精确构造
        分段功率的 T2 路径: T2 = zero + Σ w_k·[u(t-s_k) - u(t-s_k-d_k)]。
        输出与 estimate 同构 (反事实参考=同初态同前台全程暂停); 额外返回
        power_timeline_W / action_end_s。动力学门控逐时间步演化
        (评审 P0-1): 每步按当前功率与连续高功率时长门控, 未来动作
        不影响此前预测; 恒定单动作与 estimate 逐位一致, 全程暂停
        逐步关闭修正。预计 Token 数与增量能耗需能效扫描模型, 列为后续。"""
        fg_given = pc_timeline is not None or pg_timeline is not None
        if fg_given:
            # 单侧 timeline 不遗漏另一侧基础功率 (第五轮评审 P0):
            # 只传 pc_timeline 时 GPU 仍恒为 pg (旧版双侧归零丢 0.5W,
            # 偏差达迟滞宽度量级); 未给 timeline 的一侧保持标量。
            base_pc = 0.0 if pc_timeline is not None else pc
            base_pg = 0.0 if pg_timeline is not None else pg
            t2_base, t_grid = self._t2_path(scheduler, state, base_pc, base_pg, 0.0,
                                            theta, horizon, 1.0)
            basis = self._t2_path(scheduler, state, base_pc, base_pg, 1.0,
                                  theta, horizon, 1.0)[0] - t2_base
            # 单位响应须与 base 同另一侧功率 (仿射叠加: 差分时消去
            # base 分量), 否则单侧 timeline 会把另一侧基础功率重复扣除。
            basis_pc = self._t2_path(scheduler, state, 1.0, base_pg, 0.0,
                                     theta, horizon, 1.0)[0] - t2_base \
                if pc_timeline is not None else None
            basis_pg = self._t2_path(scheduler, state, base_pc, 1.0, 0.0,
                                     theta, horizon, 1.0)[0] - t2_base \
                if pg_timeline is not None else None
        else:
            t2_base, t_grid = self._t2_path(scheduler, state, pc, pg, 0.0,
                                            theta, horizon, 1.0)
            basis = self._t2_path(scheduler, state, pc, pg, 1.0,
                                  theta, horizon, 1.0)[0] - t2_base
        L = len(t2_base)

        def shifted(s):
            out = np.zeros(L)
            si = int(round(s))
            if 0 <= si < L:
                out[si:] = basis[:L - si]
            return out

        # 反事实参考 = 同前台 (时变或恒定) 全程暂停 NPU。
        fg_resp = np.zeros(L)
        if pc_timeline is not None:
            fg_resp += self._step_response(pc_timeline, basis_pc, L)
        if pg_timeline is not None:
            fg_resp += self._step_response(pg_timeline, basis_pg, L)
        t2_ref_1s = t2_base + fg_resp
        t2_seq = t2_ref_1s.copy()
        timeline = np.zeros(L)
        s = 0.0
        for gear, dur in actions:
            w = float(gear_w.get(gear, 0.0) if gear_w is not None else gear)
            if gear_w is not None and gear == -1:
                w = 0.0
            d = float(dur)
            t2_seq += w * (shifted(s) - shifted(s + d))
            i0, i1 = int(round(s)), min(L, int(round(s + d)))
            if i0 < L:
                timeline[i0:i1] = w
            s += d
            if s >= horizon:
                break
        action_end = min(s, horizon)
        # 重采样到 dt 网格 (与 estimate 一致, 含末端点)。用真实 1s 时间
        # 坐标 t_grid (分数 horizon 末端点非整秒, arange 索引会错位)。
        tg = self._time_grid(horizon, dt)
        t2_a = np.interp(tg, t_grid, t2_seq)
        t2_ref = np.interp(tg, t_grid, t2_ref_1s)
        # 逐时间步功率门控 (评审 P0-1 因果性): 功率轨迹重采样到 dt 网格,
        # 每步增量按当前功率/连续高功率时长门控。等价动作序列 (含默认
        # 补齐暂停 vs 显式暂停) 功率轨迹相同 → 预测逐位相同; 相同动作
        # 前缀在分叉前预测相同 (MPC/序列搜索基础)。旧窗级 w_min 门控
        # 会让未来暂停关闭此前所有时刻的 dyn, 已废弃。
        tl_dt = np.interp(tg, t_grid, timeline)
        m = self._metrics(scheduler, state, pc, pg, theta, t2_a, t2_ref, tg,
                          init_cap, horizon, dt, recovery_horizon,
                          power_elapsed_s=power_elapsed_s, power_timeline=tl_dt,
                          canonical_t2=t2_seq, canonical_timeline=timeline,
                          dyn_state_init=dyn_state_init)
        m["power_timeline_W"] = timeline.tolist()
        m["action_end_s"] = action_end
        return m

    def evaluate_actions(self, scheduler, state, history, foreground,
                         candidate_actions, horizon=60, init_cap=None,
                         gear_w=None, resid_model=None, risk_model=None,
                         tps_map=None, eps_abs=0.10, eps_inc=0.05,
                         power_elapsed_s=0.0, recovery_horizon=120.0):
        """C2 冻结统一接口 (最终攻关计划 §十, 供 C3 决策调用):
        F(x_t, a_{t:t+H}) → {action, temperature_path, cap_path, min_cap,
        time_to_throttle, throttle_probability, pause_probability,
        incremental_risk, incremental_debt, recovery_time, thermal_margin,
        uncertain, ood}。

        state=(T1c,T1g,T2) 热状态; foreground=(pc,pg) 前台功率;
        history=M3 历史特征 dict (fit_c2_residual.history_arrays 口径,
        缺 None 时校正仍可用但标 uncertain); candidate_actions=候选
        sleep_ms 列表 (-1=暂停, 始终内隐评估作增量基线); 元素为 int
        时恒动作 [(g,H)], 为 (g,dur_s) 时执行 dur 后暂停补齐 H
        (与 c2_decision_eval 的 act+lag 口径一致); 同一底层演化,
        前缀因果。
        管线: RC 预测 → M3 残差校正 (resid_model) → 迟滞 cap 演化 →
        风险概率 (risk_model: P0/P1/P2, P2 传 init_cap/tq) → 双约束
        argmax TPS (eps_abs/eps_inc, 与 c2_decision_eval 同口径)。
        risk_model=None 时退化为硬门控判降档 (无概率, 显式标注);
        tps_map=None 时不做决策 (action=None, 仅返回逐候选预测)。
        ood: quiet 超出开发覆盖包络 [33,48]°C (实测 33.08-47.14) /
        候选挡不在 gear_w / init_cap 超已知最高档。"""
        import perf_residual as pres
        import perf_risk as pr
        import fit_c2_residual as fcr
        if gear_w is None:
            raise ValueError("evaluate_actions 需 gear_w (sleep_ms→等效入热 W)")
        H = float(horizon)
        pc, pg = float(foreground[0]), float(foreground[1])
        tq = float(state[2])
        cands = list(candidate_actions)
        if not any((a[0] if isinstance(a, (tuple, list)) else a) == -1
                   for a in cands):
            cands.append(-1)  # 暂停基线始终评估 (增量风险参考)
        tq_ood = not (33.0 <= tq <= 48.0)
        cap_ood = (init_cap is not None
                   and float(init_cap) > self.levels[0]["cap_pct"] + 0.5)
        per = {}
        for a in cands:
            if isinstance(a, (tuple, list)):
                g, dur = int(a[0]), float(a[1])
                acts = [(g, dur), (-1, max(H - dur, 0.0))]
            else:
                g = int(a)
                acts = [(g, float(H))]
            m = self.estimate_sequence(
                scheduler, state, pc, pg, scheduler.theta, acts,
                horizon=H, dt=1.0, init_cap=init_cap, gear_w=gear_w,
                power_elapsed_s=power_elapsed_s,
                recovery_horizon=recovery_horizon)
            sensor = np.asarray(m["sensor_path"], dtype=float)[:int(H) + 1]
            if resid_model is not None:
                cap0 = (float(init_cap) if init_cap is not None
                        else float(m["cap_path"][0]))
                s = fcr._mk_sample("evaluate_actions", "live", "live", g,
                                   state, cap0, pc, pg, power_elapsed_s,
                                   sensor, sensor, acts, gear_w, hist=history)
                corr = pres.corrected_path(resid_model, s)
            else:
                corr = sensor
            cap_c, meta_c = self._evolve(corr, init_cap)
            # recovery 口径统一 (C2 收尾 P1): 有 M3 校正时从校正末态
            # 起算, 与 cap_c 同源; 无校正保持 estimate_sequence 原值。
            # debt 在全部候选评估后统一用校正暂停路径作参考重算
            # (见循环后), 保证暂停对暂停增量恒零。
            recov = m["recovery_time"]
            if resid_model is not None:
                recov = self._recovery_after(
                    scheduler, state, pc, pg, scheduler.theta,
                    float(corr[-1]), float(cap_c[-1]), float(cap_c[0]),
                    recovery_horizon, 1.0)
            entry, skipped = self._next_entry(meta_c["init_level"])
            if entry is None:
                p = 0.0
            elif risk_model is None:
                p = None  # 硬门控模式: 无概率, 决策用 hard_throttle
            elif isinstance(risk_model, pr.P2TrajectorySampling):
                p = float(risk_model.predict(
                    corr, entry, H, branch=pr.branch_of(corr), gear=g,
                    init_cap=init_cap, tq=tq))
            else:
                # P0/P1 不传整窗 branch: P1 逐 k 前缀分支保因果
                # (与 c2_decision_eval/fit_c2_risk 同口径)。
                p = float(risk_model.predict(corr, entry, H))
            hard = bool(np.min(cap_c[1:]) < cap_c[0] - 1e-9)
            below = np.where(cap_c[1:] < cap_c[0] - 1e-9)[0]
            per[g] = {
                "gear": g,
                "throttle_probability": p,
                "hard_throttle": hard,
                "temperature_path": corr.tolist(),
                "cap_path": cap_c.tolist(),
                "min_cap": float(np.min(cap_c)),
                "time_to_throttle": float(below[0] + 1) if len(below) else None,
                "thermal_margin": (float(entry - np.max(corr))
                                   if entry is not None else None),
                "incremental_debt": m["incremental_debt"],
                "recovery_time": recov,
                "uncertain": bool(m["init_uncertain"] or skipped
                                  or (resid_model is not None
                                      and history is None)),
                "ood": bool(tq_ood or cap_ood
                            or (g != -1 and g not in gear_w)),
                "uncertain_levels": meta_c["uncertain_levels"],
            }
        p_pause = per[-1]["throttle_probability"]
        # debt 口径统一 (C2 收尾 P1): 有 M3 校正时参考 = 同接口校正后的
        # 暂停 cap 路径 (per[-1]), 与候选 cap_path 同用 _evolve 迟滞口径;
        # 暂停对暂停增量恒零。无校正保持 estimate_sequence 原值。
        if resid_model is not None:
            cap_pause = np.asarray(per[-1]["cap_path"], dtype=float)
            t_grid = np.arange(int(H) + 1, dtype=float)
            for g in per:
                cap_g = np.asarray(per[g]["cap_path"], dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    inc = np.where(cap_pause > 0,
                                   np.maximum(cap_pause - cap_g, 0.0)
                                   / cap_pause, 0.0)
                per[g]["incremental_debt"] = float(np.trapezoid(inc, x=t_grid))
        gs = sorted(per.keys())  # 挡位键 (候选可为 (g,dur) 元组)
        # 决策: 概率双约束 (与 c2_decision_eval 同口径) 或硬门控回退。
        action, infeasible, reason = None, False, ""
        if tps_map is None:
            reason = "no_tps_map (仅预测, 不做决策)"
        else:
            tps = {int(g): float(v) for g, v in tps_map.items()}
            tps[-1] = 0.0
            if risk_model is not None:
                dec = pr.dual_constraint_decision(
                    {g: per[g]["throttle_probability"] for g in gs},
                    tps, eps_abs, eps_inc)
                action, infeasible = dec["pick"], dec["infeasible"]
                reason = dec["reason"]
            else:
                safe = [g for g in gs if not per[g]["hard_throttle"]]
                if safe:
                    action = max(safe, key=lambda g: tps.get(g, 0.0))
                    reason = "hard_gate_only (无概率模型, 硬判降档选挡)"
                else:
                    infeasible = True
                    reason = "hard_gate_infeasible (含暂停均硬判降档)"
        sel = per[action] if action is not None else per[-1]
        p_sel = sel["throttle_probability"]
        inc_risk = (float(p_sel - p_pause)
                    if p_sel is not None and p_pause is not None else None)
        return {
            "action": action,
            "infeasible": bool(infeasible),
            "reason": reason,
            "temperature_path": sel["temperature_path"],
            "cap_path": sel["cap_path"],
            "min_cap": sel["min_cap"],
            "time_to_throttle": sel["time_to_throttle"],
            "throttle_probability": p_sel,
            "pause_probability": p_pause,
            "incremental_risk": inc_risk,
            "incremental_debt": sel["incremental_debt"],
            "recovery_time": sel["recovery_time"],
            "thermal_margin": sel["thermal_margin"],
            "uncertain": bool(sel["uncertain"]),
            "ood": bool(tq_ood or cap_ood
                        or any(per[g]["ood"] for g in gs)),
            "per_candidate": per,
            "horizon_s": H,
            "eps_abs": float(eps_abs), "eps_inc": float(eps_inc),
            "risk_model": (getattr(risk_model, "name", None)
                           or type(risk_model).__name__
                           if risk_model is not None else "hard_gate"),
            "residual_correction": resid_model is not None,
        }

    def compare_actions(self, scheduler, state, pc, pg, theta, actions,
                        horizon=15.0, dt=1.0, init_cap=None):
        """actions: [(name, npu_w), ...]。按反事实增量损失升序排序; 并列时
        优先 time_to_throttle 更长 / thermal_margin 更大者 (红线内无档位差异
        时仍可区分未来风险)。返回 [{name, npu_w, **metrics}, ...]。

        注意: 这是风险排序, 不是调度决策——第一名通常偏向暂停/最慢挡。
        调度器须将本排序与吞吐量/能效目标联合优化 (C3), 不应直接取第一名。"""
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