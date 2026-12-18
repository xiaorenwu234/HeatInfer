"""条件概率风险模型 P0-P2 + 增量风险双约束 (C2 最终攻关 Phase 0.2/3)。

背景 (第六轮 P0): 旧概率用全局峰值残差 Gaussian CDF, 且前缀峰值含 T0
产生动作无关下界 (已在 perf_headroom._metrics 修复为瞬时温度)。但全局
sigma 把升温/冷却/稳态、不同动作的残差合并为一个 horizon 相关分布,
假设 e_h ~ N(0, sigma_h^2)。hist23 实测误差有明显正向偏置 (模型高估
+1.33°C, 25 trial 全冷却分支), 冷却与持续加热共用不确定性使临界初态
概率过度保守。

模型 (最终计划 §七, 只保留三种):
  P0  全局残差 Gaussian CDF (baseline)
  P1  条件均值与方差 Gaussian (轻量候选)
  P2  条件残差分布 (经验 CDF; Phase 3 升级为条件残差轨迹采样)
  P3  已退出候选 (不同预测窗口删失处理问题, 最终计划 §七; 仅保留兼容)。

概率口径与 perf_headroom 修复一致: 用瞬时预测温度 sensor[k] (k>=1),
当前温度已被观测 (残差为零), 不确定性只作用于未来增量; F(h)=max_{k<=h}
保证时间单调。

Phase 0.2 前缀因果修复 (第七轮复审两反例: 10ms 执行 16s 后暂停
44s→45s; 80ms 持续 64s→65s): 旧版 branch_of 对整个未来窗口分类后
把该分支 mu/sigma 施加到此前所有时刻 — 窗口延伸改变分支即重算历史
风险, F(h) 可能回落。现每时刻 k 只用截至 k 的前缀 s[:k+1] 分类
(以及预测开始时已知的历史, 由调用方显式 branch 传入), 窗口延伸不
改变此前任何时刻的风险。mu/sigma 与经验分布按标定节点线性插值
(旧最近邻在 k=45.5 处跳变), 消除非物理不连续。

增量风险双约束 (评审 §3.2, 连接 C2-C3):
  P_base = P(Throttle | Pause)      背景风险 (前台自身)
  P_a    = P(Throttle | a)
  dP_a   = P_a - P_base             后台推理增量风险
  约束①  绝对性能风险 P_a <= eps_abs   (保护前台服务质量)
  约束②  增量风险预算 dP_a <= eps_inc  (限制后台额外损害)
  绝对约束不可行 → 显式 infeasible + 保守降级, 不得仅凭增量低宣称安全。
  缺失暂停风险 → pause_risk=unknown, 增量约束不可评估 (禁默认零)。

样本 schema (fit/predict 共用):
  {traj, branch, gear, entry, init_cap, sensor:[...], meas:[...], y, h}
  branch ∈ {heating, cooling, steady} (拟合时按样本窗口分类);
  sensor/meas 为 1s 网格瞬时温度 (长度 h+1); y=窗口内实测降档。
  拟合残差 e_H = max(meas) - max(sensor) (峰值残差, 与现有 sigma 同口径;
  Phase 1 后概率层改用样本外瞬时增量残差, 见 fit_c2_residual.py)。

所有拟合在开发数据上完成 (LOCO/留一轨迹), 不写回正式 params。
"""
import math

import numpy as np

BRANCHES = ("heating", "cooling", "steady")


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def branch_of(sensor, steady_tol=0.005):
    """sensor 前缀分支: 净斜率 (°C/s) 符号。只对传入前缀分类 —
    预测时刻 k 的分支须用 branch_of(sensor[:k+1]) (前缀因果),
    禁止整窗分类后重算此前时刻风险 (Phase 0.2)。"""
    s = np.asarray(sensor, dtype=float)
    if len(s) < 2:
        return "steady"
    slope = (s[-1] - s[0]) / max(len(s) - 1, 1)
    if slope > steady_tol:
        return "heating"
    if slope < -steady_tol:
        return "cooling"
    return "steady"


def _interp_nodes(table, k):
    """标定节点线性插值 (端点夹持), 返回 (下节点, 上节点, 权重)。
    table: {h: value}; 空表返回 None。消除最近邻跳变 (Phase 0.2)。"""
    hs = sorted(table)
    if not hs:
        return None
    k = float(k)
    if k <= hs[0]:
        return hs[0], hs[0], 0.0
    if k >= hs[-1]:
        return hs[-1], hs[-1], 0.0
    for i in range(len(hs) - 1):
        if hs[i] <= k <= hs[i + 1]:
            w = (k - hs[i]) / (hs[i + 1] - hs[i])
            return hs[i], hs[i + 1], w
    return hs[-1], hs[-1], 0.0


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
        """分支 mu/sigma 按标定节点线性插值 (旧最近邻在节点中点跳变,
        如 hs={15,30,60} 时 k=45.5 处 mu/sigma 突变, Phase 0.2)。"""
        b = branch if branch in BRANCHES else "steady"
        nodes = _interp_nodes(self.mu.get(b, {}), k)
        if nodes is None:
            return 0.0, _sigma_interp(self.sigma_global, k) or 1e-3
        h0, h1, w = nodes
        mu = self.mu[b][h0] + w * (self.mu[b][h1] - self.mu[b][h0])
        sig = self.sigma[b][h0] + w * (self.sigma[b][h1] - self.sigma[b][h0])
        return mu, max(sig, 1e-3)

    def per_step(self, sensor, entry, h, branch=None, gear=None):
        """逐时刻瞬时风险 p_k (k=1..h)。前缀因果: k 处分支只用 s[:k+1]
        (branch 显式给定时视为预测开始已知历史, 全程恒定); mu/sigma
        只依赖 k。窗口延伸不改变此前 p_k → F(h)=max 天然单调。"""
        s = np.asarray(sensor, dtype=float)
        out = []
        for k in range(1, min(int(h), len(s) - 1) + 1):
            b = branch if branch is not None else branch_of(s[:k + 1])
            mu, sig = self._mu_sigma(b, k)
            pk = norm_cdf((s[k] + mu - entry) / sig) if sig > 1e-6 \
                else (1.0 if s[k] + mu >= entry else 0.0)
            out.append(float(pk))
        return out

    def predict(self, sensor, entry, h, branch=None, gear=None):
        ps = self.per_step(sensor, entry, h, branch=branch, gear=gear)
        return max(ps) if ps else 0.0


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

    def _exceedance(self, branch, bucket, k, thr):
        """瞬时越界经验概率 P(e >= thr)。分组分布按标定节点线性混合
        (旧最近邻跳变, Phase 0.2); 动作组样本不足回退分支级。"""
        key = (branch, bucket)
        for table in (self.resid.get(key, {}), self.fallback.get(branch, {})):
            nodes = _interp_nodes(table, k)
            if nodes is None:
                continue
            h0, h1, w = nodes
            p0 = float(np.mean([e >= thr for e in table[h0]]))
            if h1 == h0:
                return p0
            p1 = float(np.mean([e >= thr for e in table[h1]]))
            return p0 + w * (p1 - p0)
        return None

    def per_step(self, sensor, entry, h, branch=None, gear=None):
        """逐时刻瞬时风险 (前缀因果, 与 P1 同口径)。"""
        s = np.asarray(sensor, dtype=float)
        bucket = self.gear_bucket(gear)
        out = []
        for k in range(1, min(int(h), len(s) - 1) + 1):
            b = branch if branch is not None else branch_of(s[:k + 1])
            pk = self._exceedance(b, bucket, k, entry - s[k])
            if pk is None:
                pk = 1.0 if s[k] >= entry else 0.0
            out.append(float(pk))
        return out

    def predict(self, sensor, entry, h, branch=None, gear=None):
        ps = self.per_step(sensor, entry, h, branch=branch, gear=gear)
        return max(ps) if ps else 0.0


class P2TrajectorySampling:
    """Phase 3 主推荐: 条件残差轨迹采样 + 同一迟滞状态机 (计划 §七)。

    拟合样本: {traj, branch, gear, tq, r:[0,r1..rH]} — r 为样本外
    (LOTO/LOCO) 校正后瞬时增量残差 r_k = e_k - ê_k (避免双重偏置修正)。
    预测: 选热状态×动作相近残差轨迹池 (branch, gear_bucket, tq_bin
    逐级回退), 固定种子抽 n 条; T^j_k = T̂*_k + r^j_k; 每条过同一
    ThermalHysteresis (init_cap re-sync); τ_j = min{k≥1: C_k < C_0};
    P(τ≤h) = mean(τ_j≤h)。同窗同池同种子 → τ_j 跨 horizon 复用,
    天然前缀一致 + 时间单调 (max_k P 只是近似, 本模型不用)。
    n=128 与 256 稳定性对比由评价脚本执行。"""

    name = "P2_trajectory_sampling"

    def __init__(self, levels, n_samples=128, seed=20261218, min_n=8,
                 tq_bin=0.5):
        from perf_headroom import ThermalHysteresis  # 局部导入避免顶层循环
        self._hyst_cls = ThermalHysteresis
        self.levels = levels
        self.n = int(n_samples)
        self.seed = int(seed)
        self.min_n = int(min_n)
        self.tq_bin = float(tq_bin)
        self.pool = {}        # (branch, bucket, tq_bin) -> [r array]
        self.pool_bb = {}     # (branch, bucket) -> [r array]
        self.pool_b = {}      # branch -> [r array]
        self.pool_all = []

    @staticmethod
    def gear_bucket(gear):
        if gear is None:
            return 1
        if gear == 0:
            return 0
        if gear == -1:
            return 2
        return 1

    def _tq_key(self, tq):
        return int(round(float(tq) / self.tq_bin)) if tq is not None else None

    def fit(self, samples):
        self.pool, self.pool_bb, self.pool_b, self.pool_all = {}, {}, {}, []
        for s in samples:
            r = np.asarray(s["r"], dtype=float)
            b = s["branch"]
            bk = self.gear_bucket(s.get("gear"))
            tk = self._tq_key(s.get("tq"))
            self.pool.setdefault((b, bk, tk), []).append(r)
            self.pool_bb.setdefault((b, bk), []).append(r)
            self.pool_b.setdefault(b, []).append(r)
            self.pool_all.append(r)
        return self

    def _select_pool(self, branch, gear, tq):
        b = branch if branch in BRANCHES else "steady"
        bk = self.gear_bucket(gear)
        tk = self._tq_key(tq)
        for p in (self.pool.get((b, bk, tk)), self.pool_bb.get((b, bk)),
                  self.pool_b.get(b), self.pool_all):
            if p and len(p) >= self.min_n:
                return p
        for p in (self.pool.get((b, bk, tk)), self.pool_bb.get((b, bk)),
                  self.pool_b.get(b), self.pool_all):
            if p:
                return p
        return None

    def sample_tau(self, sensor_corr, init_cap, branch=None, gear=None,
                   tq=None, n=None):
        """一次计算 τ_j (全可用 horizon), 跨 h 复用保前缀一致。
        返回 τ 数组 (inf=未降档); 无池返回 None。"""
        s = np.asarray(sensor_corr, dtype=float)
        H = len(s) - 1
        if H < 1:
            return None
        b = branch if branch is not None else branch_of(s)
        pool = self._select_pool(b, gear, tq)
        if pool is None:
            return None
        nn = int(n or self.n)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(pool), size=nn, replace=len(pool) < nn)
        taus = []
        for j in idx:
            r = pool[j]
            L = min(H, len(r) - 1)
            T = s[:L + 1] + r[:L + 1]
            hyst = self._hyst_cls(self.levels)
            if init_cap is not None:
                hyst.reset(cap_pct=float(init_cap), sensor_T=T[0])
            else:
                hyst.reset(sensor_T=T[0])
            c0 = hyst.current_cap()
            tau = float("inf")
            for k in range(1, L + 1):
                if hyst.step(T[k]) < c0 - 1e-9:
                    tau = float(k)
                    break
            taus.append(tau)
        return np.asarray(taus)

    def sample_tau_fast(self, sensor_corr, init_cap, branch=None, gear=None,
                        tq=None, n=None):
        """sample_tau 的向量化等价实现 (Phase 6 延迟预算 P95≤100ms):
        同一迟滞状态机语义跨 n 条轨迹 numpy 批量演化 (逐时间步
        升温扫描最深已知 entry / 降温单步 exit 守卫), 与逐条循环
        sample_tau 逐位等价 (test_c2_risk 回归)。rng/池选择同口径。"""
        s = np.asarray(sensor_corr, dtype=float)
        H = len(s) - 1
        if H < 1:
            return None
        b = branch if branch is not None else branch_of(s)
        pool = self._select_pool(b, gear, tq)
        if pool is None:
            return None
        nn = int(n or self.n)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(pool), size=nn, replace=len(pool) < nn)
        lv = sorted(self.levels, key=lambda r: r["cap_pct"], reverse=True)
        caps = np.array([r["cap_pct"] for r in lv])
        E = np.array([np.nan if r.get("entry_C") is None else r["entry_C"]
                      for r in lv])
        X = np.empty(len(lv))
        for l, r in enumerate(lv):
            e = r.get("entry_C")
            x = r.get("exit_C")
            if x is None:
                x = e if e is not None else -np.inf
            if e is not None:
                x = min(x, e)
            X[l] = x
        known = ~np.isnan(E)
        lids = np.arange(len(lv))
        idx0 = np.full(nn, int(np.argmin(np.abs(caps - float(init_cap))))
                       if init_cap is not None else 0, dtype=int)
        Rs = np.zeros((nn, H + 1))
        Ls = np.zeros(nn, dtype=int)
        for a, j in enumerate(idx):
            r = np.asarray(pool[j], dtype=float)
            L = min(H, len(r) - 1)
            Rs[a, :L + 1] = r[:L + 1]
            Ls[a] = L
        T = s[None, :] + Rs
        ii = np.full(nn, idx0, dtype=int)
        if init_cap is None:
            # 与 reset(sensor_T=T0) 等价: 首点升温扫描 (last_T=None → heating)
            cross0 = ((T[:, 0][:, None] >= E[None, :]) & known[None, :]
                      & (lids[None, :] > 0))
            ii = np.where(cross0.any(axis=1),
                          np.where(cross0, lids[None, :], -1).max(axis=1), 0)
            # reset(sensor_T=T0) 的 c0 = 首点扫描后的档位 (逐轨迹不同)
            idx0 = ii.copy()
        last = T[:, 0].copy()
        tau = np.full(nn, np.inf)
        for k in range(1, H + 1):
            Tk = T[:, k]
            active = k <= Ls
            heat = Tk >= last
            cross = ((Tk[:, None] >= E[None, :]) & known[None, :]
                     & (lids[None, :] > ii[:, None]))
            tgt = np.where(cross.any(axis=1),
                           np.where(cross, lids[None, :], -1).max(axis=1), ii)
            up = (~heat) & (ii > 0) & (Tk < X[ii])
            newii = np.where(heat, tgt, ii - up.astype(int))
            ii = np.where(active, newii, ii)
            last = np.where(active, Tk, last)
            dropped = active & (ii > idx0) & np.isinf(tau)
            tau[dropped] = float(k)
        return tau

    def predict_from_tau(self, taus, h):
        if taus is None or not len(taus):
            return 0.0
        return float(np.mean(taus <= float(h)))

    def predict(self, sensor, entry, h, branch=None, gear=None,
                init_cap=None, tq=None):
        taus = self.sample_tau_fast(sensor, init_cap, branch=branch, gear=gear,
                                    tq=tq)
        if taus is None:
            s = np.asarray(sensor, dtype=float)
            return max((1.0 if s[k] >= entry else 0.0)
                       for k in range(1, min(int(h), len(s) - 1) + 1)) \
                if len(s) > 1 else 0.0
        return self.predict_from_tau(taus, h)

    def to_dict(self):
        def ser(p):
            return {str(k): [r.tolist() for r in v] for k, v in p.items()}
        return {"model": self.name, "n_samples": self.n, "seed": self.seed,
                "min_n": self.min_n, "tq_bin": self.tq_bin,
                "pool": {f"{b}|{bk}|{tk}": [r.tolist() for r in v]
                         for (b, bk, tk), v in self.pool.items()},
                "pool_bb": {f"{b}|{bk}": [r.tolist() for r in v]
                            for (b, bk), v in self.pool_bb.items()},
                "pool_b": ser(self.pool_b),
                "pool_all": [r.tolist() for r in self.pool_all]}

    @classmethod
    def from_dict(cls, d, levels):
        m = cls(levels, n_samples=d["n_samples"], seed=d["seed"],
                min_n=d["min_n"], tq_bin=d["tq_bin"])
        for key, rs in d["pool"].items():
            b, bk, tk = key.split("|")
            m.pool[(b, int(bk), None if tk == "None" else int(tk))] = \
                [np.asarray(r) for r in rs]
        for key, rs in d["pool_bb"].items():
            b, bk = key.split("|")
            m.pool_bb[(b, int(bk))] = [np.asarray(r) for r in rs]
        m.pool_b = {b: [np.asarray(r) for r in rs]
                    for b, rs in d["pool_b"].items()}
        m.pool_all = [np.asarray(r) for r in d["pool_all"]]
        return m


class P3FirstCrossing:
    """[已退出候选] 首次降频时间经验 CDF (最终计划 §七: 不同预测窗口
    的删失处理问题 — 短窗未越界样本被当永久安全, 长窗删失不可比;
    且不以预测路径为条件, 无法区分动作)。仅保留向后兼容, 不参与
    C2 最终评价与交付; 概率请用 P0/P1/P2。"""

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
    绝对约束不可行 → infeasible (pick=None), 不得仅凭增量低宣称安全。
    缺失暂停风险 (pmap 无 -1 或值为 None) → pause_risk="unknown",
    增量不可评估 (记 None), 仅按绝对约束选择 (Phase 0.3: 禁默认零)。
    阈值判断用未四舍五入原始概率; 输出展示值才 round。"""
    p_pause = pmap.get(-1)
    pause_known = p_pause is not None
    if not pause_known:
        p_pause = 0.0  # 仅占位, 增量记 None 不参与约束。
    feasible, abs_feasible = [], []
    inc = {}
    for g, pa in pmap.items():
        if pa is None:
            inc[g] = None
            continue
        d = pa - p_pause if pause_known else None
        inc[g] = round(d, 4) if d is not None else None
        if pa <= eps_abs:
            abs_feasible.append(g)
            if d is None or d <= eps_inc:
                feasible.append(g)
    pause_out = round(p_pause, 4) if pause_known else "unknown"
    if not abs_feasible:
        return {"pick": None, "infeasible": True, "feasible": [],
                "abs_feasible": [], "pause_risk": pause_out,
                "incremental": inc,
                "reason": "absolute_risk_infeasible (含暂停均超 eps_abs, 保守降级)"}
    if not feasible:
        # 绝对可行但增量超预算: 降级到暂停 (增量 0), 显式标注。
        return {"pick": -1, "infeasible": False, "feasible": [],
                "abs_feasible": abs_feasible, "pause_risk": pause_out,
                "incremental": inc,
                "reason": "incremental_budget_exceeded (降级暂停, 绝对仍可行)"}
    pick = max(feasible, key=lambda g: tps.get(g, 0.0))
    return {"pick": pick, "infeasible": False, "feasible": feasible,
            "abs_feasible": abs_feasible, "pause_risk": pause_out,
            "incremental": inc, "reason": "ok"}