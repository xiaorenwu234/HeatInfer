"""条件概率风险模型 P0-P3 + 增量风险双约束 (第六轮评审 §三, 实验原型)。

背景 (第六轮 P0): 旧概率用全局峰值残差 Gaussian CDF, 且前缀峰值含 T0
产生动作无关下界 (已在 perf_headroom._metrics 修复为瞬时温度)。但全局
sigma 把升温/冷却/稳态、不同动作的残差合并为一个 horizon 相关分布,
假设 e_h ~ N(0, sigma_h^2)。hist23 实测误差有明显正向偏置 (模型高估
+1.33°C, 25 trial 全冷却分支), 冷却与持续加热共用不确定性使临界初态
概率过度保守。本模块比较四种概率 baseline 并实现增量风险双约束。

模型 (评审 §3.1):
  P0  全局峰值残差 Gaussian CDF (当前正式模型参照)
  P1  按升温/冷却/稳态分支估计残差均值+方差 e_h|x ~ N(mu_h(b), sigma_h(b)^2)
  P2  按热状态×动作区分的经验残差分布 (经验 CDF, 非参数)
  P3  首次降频时间的条件风险 (经验首次越界时间 CDF, 按分支)

概率口径与 perf_headroom 修复一致: 用瞬时预测温度 sensor[k] (k>=1),
当前温度已被观测 (残差为零), 不确定性只作用于未来增量; F(h)=max_{k<=h}
保证时间单调。P1 对预测温度施加分支条件偏置 mu_b (负值=模型高估校正)。

条件残差轨迹采样语义 (评审 §3.1): 每条候选轨迹当前时刻残差为零,
未来增量按条件分布采样, 同一组采样轨迹上算不同 horizon 天然单调。
本模块 P1/P2 用解析/经验 CDF 等价实现 (前缀 max), 不显式蒙特卡洛。

增量风险双约束 (评审 §3.2, 连接 C2-C3):
  P_base = P(Throttle | Pause)      背景风险 (前台自身)
  P_a    = P(Throttle | a)
  dP_a   = P_a - P_base             后台推理增量风险
  约束①  绝对性能风险 P_a <= eps_abs   (保护前台服务质量)
  约束②  增量风险预算 dP_a <= eps_inc  (限制后台额外损害)
  绝对约束不可行 → 显式 infeasible + 保守降级, 不得仅凭增量低宣称安全。

样本 schema (fit/predict 共用):
  {traj, branch, gear, entry, init_cap, sensor:[...], meas:[...], y, h}
  branch ∈ {heating, cooling, steady} (预测 sensor 窗口斜率符号);
  sensor/meas 为 1s 网格瞬时温度 (长度 h+1); y=窗口内实测降档。
  拟合残差 e_H = max(meas) - max(sensor) (峰值残差, 与现有 sigma 同口径)。

所有拟合在开发数据上完成 (LOCO/留一轨迹), 不写回正式 params。
"""
import math

import numpy as np

BRANCHES = ("heating", "cooling", "steady")


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def branch_of(sensor, steady_tol=0.005):
    """预测 sensor 路径分支: 窗口净斜率 (°C/s) 符号。"""
    s = np.asarray(sensor, dtype=float)
    if len(s) < 2:
        return "steady"
    slope = (s[-1] - s[0]) / max(len(s) - 1, 1)
    if slope > steady_tol:
        return "heating"
    if slope < -steady_tol:
        return "cooling"
    return "steady"


def peak_resid(sample):
    """峰值残差 e_H = max(meas) - max(sensor) (与 peak_residual_std 同口径)。"""
    return float(np.max(sample["meas"]) - np.max(sample["sensor"]))


def _sigma_interp(table, h):
    """horizon 线性插值 (端点夹持), 与 perf_headroom._sigma_for 同口径。"""
    if not table:
        return None
    keys = sorted(float(k) for k in table)
    vals = []
    for k in keys:
        ks = str(int(k)) if str(int(k)) in table else str(k)
        vals.append(float(table[ks]))
    h = float(h)
    if h <= keys[0]:
        return vals[0]
    if h >= keys[-1]:
        return vals[-1]
    for i in range(len(keys) - 1):
        if keys[i] <= h <= keys[i + 1]:
            w = (h - keys[i]) / (keys[i + 1] - keys[i])
            return vals[i] + w * (vals[i + 1] - vals[i])
    return vals[-1]


class P0GlobalGaussian:
    """全局峰值残差 Gaussian CDF (当前正式模型参照)。"""

    name = "P0_global_gaussian"

    def __init__(self, sigma_table):
        self.sigma = {str(k): float(v) for k, v in sigma_table.items()}

    def fit(self, samples):
        return self  # sigma 由外部标定 (peak_residual_std_C)

    def predict(self, sensor, entry, h, branch=None, gear=None):
        s = np.asarray(sensor, dtype=float)
        p = 0.0
        for k in range(1, min(int(h), len(s) - 1) + 1):
            sig = _sigma_interp(self.sigma, k)
            if sig and sig > 1e-6:
                pk = norm_cdf((s[k] - entry) / sig)
            else:
                pk = 1.0 if s[k] >= entry else 0.0
            p = max(p, pk)
        return p


class P1BranchGaussian:
    """分支条件残差 Gaussian: e_h|b ~ N(mu_h(b), sigma_h(b)^2)。
    预测温度施加分支偏置 mu_b (负=高估校正), sigma 用分支残差 std。
    小样本分支回退全局 (mu=0, sigma=全局)。"""

    name = "P1_branch_gaussian"

    def __init__(self, sigma_table, min_n=5):
        self.sigma_global = {str(k): float(v) for k, v in sigma_table.items()}
        self.min_n = min_n
        self.mu = {}      # branch -> {h: mu}
        self.sigma = {}   # branch -> {h: sigma}
        self.n = {}       # branch -> {h: n}

    def fit(self, samples):
        hs = sorted({int(s["h"]) for s in samples})
        for b in BRANCHES:
            self.mu[b], self.sigma[b], self.n[b] = {}, {}, {}
            for h in hs:
                es = [peak_resid(s) for s in samples
                      if s["branch"] == b and int(s["h"]) == h]
                self.n[b][h] = len(es)
                if len(es) >= self.min_n:
                    self.mu[b][h] = float(np.mean(es))
                    self.sigma[b][h] = float(np.std(es)) or 1e-3
                else:
                    self.mu[b][h] = 0.0
                    self.sigma[b][h] = _sigma_interp(self.sigma_global, h) or 1e-3
        return self

    def _mu_sigma(self, branch, k):
        b = branch if branch in BRANCHES else "steady"
        hs = sorted(self.mu.get(b, {}))
        if not hs:
            return 0.0, _sigma_interp(self.sigma_global, k) or 1e-3
        # 最近标定点 (mu/sigma 随 h 缓变, 就近取分支统计)。
        hk = min(hs, key=lambda x: abs(x - k))
        return self.mu[b][hk], self.sigma[b][hk]

    def predict(self, sensor, entry, h, branch=None, gear=None):
        s = np.asarray(sensor, dtype=float)
        b = branch or branch_of(s)
        p = 0.0
        for k in range(1, min(int(h), len(s) - 1) + 1):
            mu, sig = self._mu_sigma(b, k)
            pk = norm_cdf((s[k] + mu - entry) / sig) if sig > 1e-6 \
                else (1.0 if s[k] + mu >= entry else 0.0)
            p = max(p, pk)
        return p


class P2EmpiricalConditional:
    """热状态×动作经验残差 CDF (非参数)。按 (branch, gear_bucket) 分组
    存峰值残差经验分布; P_h = 经验 exceedance(entry - pred_peak),
    逐 k 计算后前缀 max 保单调。gear_bucket: 0=MAX, 1=低挡(5-80), 2=暂停。"""

    name = "P2_empirical_conditional"

    def __init__(self, min_n=5):
        self.min_n = min_n
        self.resid = {}   # (branch, bucket) -> {h: [e_H]}
        self.fallback = {}

    @staticmethod
    def gear_bucket(gear):
        if gear is None:
            return 1
        if gear == 0:
            return 0
        if gear == -1:
            return 2
        return 1

    def fit(self, samples):
        hs = sorted({int(s["h"]) for s in samples})
        groups = {}
        for s in samples:
            key = (s["branch"], self.gear_bucket(s["gear"]))
            groups.setdefault(key, []).append(s)
        for key, ss in groups.items():
            self.resid[key] = {}
            for h in hs:
                es = [peak_resid(s) for s in ss if int(s["h"]) == h]
                if len(es) >= self.min_n:
                    self.resid[key][h] = sorted(es)
        # 分支级回退 (动作组样本不足时)。
        for b in BRANCHES:
            self.fallback[b] = {}
            bs = [s for s in samples if s["branch"] == b]
            for h in hs:
                es = [peak_resid(s) for s in bs if int(s["h"]) == h]
                if len(es) >= self.min_n:
                    self.fallback[b][h] = sorted(es)
        return self

    def _dist(self, branch, bucket, k):
        key = (branch, bucket)
        for table in (self.resid.get(key, {}), self.fallback.get(branch, {})):
            hs = sorted(table)
            if hs:
                hk = min(hs, key=lambda x: abs(x - k))
                return table[hk]
        return None

    def predict(self, sensor, entry, h, branch=None, gear=None):
        s = np.asarray(sensor, dtype=float)
        b = branch or branch_of(s)
        bucket = self.gear_bucket(gear)
        p = 0.0
        for k in range(1, min(int(h), len(s) - 1) + 1):
            dist = self._dist(b, bucket, k)
            if dist is None:
                pk = 1.0 if s[k] >= entry else 0.0
            else:
                # 瞬时越界: e >= entry - sensor[k]; 经验 exceedance。
                thr = entry - s[k]
                pk = float(np.mean([e >= thr for e in dist]))
            p = max(p, pk)
        return p


class P3FirstCrossing:
    """首次降频时间条件风险 (经验首次越界时间 CDF, 按分支)。
    拟合: 各分支实测首次越界时间 tau 的经验分布; P_h = P(tau <= h | branch)。
    条件于预测是否越界: 预测不越界且分支冷却时风险按经验衰减。"""

    name = "P3_first_crossing"

    def __init__(self, min_n=5):
        self.min_n = min_n
        self.tau = {}   # branch -> [tau] (实测首次越界时间, None=未越界记 inf)

    def fit(self, samples):
        for b in BRANCHES:
            ts = []
            for s in samples:
                if s["branch"] != b:
                    continue
                meas = np.asarray(s["meas"], dtype=float)
                entry = s["entry"]
                cross = np.where(meas[1:] >= entry)[0]
                ts.append(float(cross[0] + 1) if len(cross) else float("inf"))
            self.tau[b] = ts if len(ts) >= self.min_n else None
        return self

    def predict(self, sensor, entry, h, branch=None, gear=None):
        s = np.asarray(sensor, dtype=float)
        b = branch or branch_of(s)
        ts = self.tau.get(b)
        if ts is None:
            # 回退: 预测瞬时越界比例。
            return max((1.0 if s[k] >= entry else 0.0)
                       for k in range(1, min(int(h), len(s) - 1) + 1)) if len(s) > 1 else 0.0
        return float(np.mean([t <= h for t in ts]))


def dual_constraint_decision(pmap, tps, eps_abs=0.10, eps_inc=0.05):
    """增量风险双约束安全动作选择 (评审 §3.2, C3 决策接口原型)。

    pmap={gear: P_a} (含 -1 暂停), tps={gear: 实测 tok/s}。
    约束① P_a <= eps_abs (绝对性能风险); 约束② P_a - P_pause <= eps_inc
    (后台增量预算)。a* = argmax TPS s.t. 双约束。
    返回 {pick, infeasible, feasible, pause_risk, incremental, reason}。
    绝对约束不可行 → infeasible (pick=None), 不得仅凭增量低宣称安全。"""
    p_pause = pmap.get(-1, 0.0)
    feasible, abs_feasible = [], []
    inc = {}
    for g, pa in pmap.items():
        d = pa - p_pause
        inc[g] = round(d, 4)
        if pa <= eps_abs:
            abs_feasible.append(g)
            if d <= eps_inc:
                feasible.append(g)
    if not abs_feasible:
        return {"pick": None, "infeasible": True, "feasible": [],
                "abs_feasible": [], "pause_risk": round(p_pause, 4),
                "incremental": inc,
                "reason": "absolute_risk_infeasible (含暂停均超 eps_abs, 保守降级)"}
    if not feasible:
        # 绝对可行但增量超预算: 降级到暂停 (增量 0), 显式标注。
        return {"pick": -1, "infeasible": False, "feasible": [],
                "abs_feasible": abs_feasible, "pause_risk": round(p_pause, 4),
                "incremental": inc,
                "reason": "incremental_budget_exceeded (降级暂停, 绝对仍可行)"}
    pick = max(feasible, key=lambda g: tps.get(g, 0.0))
    return {"pick": pick, "infeasible": False, "feasible": feasible,
            "abs_feasible": abs_feasible, "pause_risk": round(p_pause, 4),
            "incremental": inc, "reason": "ok"}