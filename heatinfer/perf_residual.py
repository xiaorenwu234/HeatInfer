#!/usr/bin/env python3
"""C2 条件残差校正模型库 (最终攻关计划 Phase 1, M0-M3)。

瞬时增量残差定义 (锚定初态, 只校增量偏置):
  e_k = (T_real_k - T_real_0) - (T̂_RC_k - T̂_RC_0),  e_0 = 0
  T̂_corrected_k = T̂_RC_k + ê_k
初态锚定使校正不吸收初态测量误差, 且 k=0 恒零 (前缀因果/暂停增量零兼容)。

模型 (严格四选一, 禁额外变体):
  M0  原始 RC (ê=0, 参照)
  M1  分挡位×分时间均值 μ_{g,k}: g∈{-1,0,5,10,20,40,80},
      k 节点 {0,5,15,30,45,60,75} 线性插值, 小样本收缩到全局节点均值
  M2  多变量 Ridge (主推荐): 热状态/功率/时间/RC增量/累计入热 + 交互项,
      λ∈{0.01,0.1,1,10,100}, 标准化仅训练折, 完整轨迹分组 CV
  M3  M2 + 历史特征 (斜率/平均功率/距上次停止/累计入热/z EMA);
      改善<5% 采 M2 (计划判据)

样本 schema (fit_c2_residual.collect_* 产出):
  {traj, batch, group, gear, low_power, h,
   sensor: [T̂_RC_0..H], meas: [T_real_0..H], e: [e_0..H],
   dT_rc: [T̂_RC_k-T̂_RC_0], e_npu: [累计 NPU W·s],
   ctx: {tq, dc, dg, cap0, p_npu, p_cpu, p_gpu, elapsed},
   hist: {slope10/30/60, pmean30/60, t_since_stop, heat60, z30/60/120}}
所有模型接口: fit(samples) / predict_e(sample, k, dT_rc_k) / to_dict()。
"""
import numpy as np

K_NODES = [0, 5, 15, 30, 45, 60, 75]
GEARS = [-1, 0, 5, 10, 20, 40, 80]
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]
LOW_POWER_GEARS = (10, 20, 40, 80)

FEATURES_M2 = ["tq", "dc", "dg", "cap0", "p_npu", "p_cpu", "p_gpu",
               "elapsed", "dT_rc", "e_npu", "k",
               "p_npu_tq", "p_npu_dc", "p_npu_k"]
FEATURES_HIST = ["slope10", "slope30", "slope60", "pmean30", "pmean60",
                 "t_since_stop", "heat60", "z30", "z60", "z120"]


def feature_row(s, k, dT_rc_k, history=False):
    """单 (样本, k) 特征行 (与 FEATURES_M2 [+FEATURES_HIST] 顺序一致)。"""
    c = s["ctx"]
    pn = c["p_npu"]
    row = [c["tq"], c["dc"], c["dg"], c["cap0"], pn, c["p_cpu"], c["p_gpu"],
           c["elapsed"], dT_rc_k, s["e_npu"][k], float(k),
           pn * c["tq"], pn * c["dc"], pn * float(k)]
    if history:
        h = s.get("hist") or {}
        row += [h.get(f, 0.0) for f in FEATURES_HIST]
    return row


def _interp_k(k):
    """k → (节点下标, 线性权重) 端点夹持。"""
    if k <= K_NODES[0]:
        return 0, 0.0
    if k >= K_NODES[-1]:
        return len(K_NODES) - 2, 1.0
    j = int(np.searchsorted(K_NODES, k)) - 1
    w = (k - K_NODES[j]) / (K_NODES[j + 1] - K_NODES[j])
    return j, float(w)


class M0Raw:
    name = "M0"

    def fit(self, samples):
        return self

    def predict_e(self, s, k, dT_rc_k):
        return 0.0

    def to_dict(self):
        return {"model": "M0"}


class M1GearTime:
    """分挡位×分时间节点均值, 线性插值 + 小样本收缩到全局。"""
    name = "M1"

    def __init__(self, min_n=8.0):
        self.min_n = float(min_n)
        self.tab = {}     # gear -> [sum_w, cnt_w] per node
        self.glob = None  # [sum_w, cnt_w] per node

    def fit(self, samples):
        nn = len(K_NODES)
        self.tab = {g: [np.zeros(nn), np.zeros(nn)] for g in GEARS}
        self.glob = [np.zeros(nn), np.zeros(nn)]
        for s in samples:
            g = s["gear"] if s["gear"] in self.tab else -1
            for k in range(1, len(s["e"])):
                j, w = _interp_k(k)
                for jj, ww in ((j, 1.0 - w), (j + 1, w)):
                    if ww <= 0:
                        continue
                    self.tab[g][0][jj] += ww * s["e"][k]
                    self.tab[g][1][jj] += ww
                    self.glob[0][jj] += ww * s["e"][k]
                    self.glob[1][jj] += ww
        return self

    def _node_mu(self, g, j):
        gs, gc = self.tab[g][0][j], self.tab[g][1][j]
        ms, mc = self.glob[0][j], self.glob[1][j]
        mu_g = gs / gc if gc > 1e-9 else 0.0
        mu_all = ms / mc if mc > 1e-9 else 0.0
        w = min(1.0, gc / self.min_n)  # 小样本收缩
        return w * mu_g + (1.0 - w) * mu_all

    def predict_e(self, s, k, dT_rc_k):
        if k <= 0:
            return 0.0
        g = s["gear"] if s["gear"] in self.tab else -1
        j, w = _interp_k(k)
        return (1.0 - w) * self._node_mu(g, j) + w * self._node_mu(g, j + 1)

    def to_dict(self):
        return {"model": "M1", "min_n": self.min_n, "k_nodes": K_NODES,
                "gears": GEARS,
                "sum_w": {str(g): self.tab[g][0].tolist() for g in GEARS},
                "cnt_w": {str(g): self.tab[g][1].tolist() for g in GEARS},
                "glob_sum": self.glob[0].tolist(),
                "glob_cnt": self.glob[1].tolist(),
                "mu": {str(g): [round(float(self._node_mu(g, j)), 6)
                                for j in range(len(K_NODES))] for g in GEARS},
                "n": {str(g): [round(float(c), 2) for c in self.tab[g][1]]
                      for g in GEARS}}

    @classmethod
    def from_dict(cls, d):
        m = cls(min_n=d.get("min_n", 8.0))
        nn = len(K_NODES)
        m.tab = {g: [np.asarray(d["sum_w"][str(g)]),
                     np.asarray(d["cnt_w"][str(g)])] for g in GEARS}
        m.glob = [np.asarray(d["glob_sum"]), np.asarray(d["glob_cnt"])]
        return m


class RidgeResidual:
    """M2/M3 多变量 Ridge (标准化仅训练折; 截距=训练 y 均值)。"""

    def __init__(self, lam=1.0, history=False):
        self.lam = float(lam)
        self.history = bool(history)
        self.names = FEATURES_M2 + (FEATURES_HIST if history else [])
        self.mu = self.sd = self.w = None
        self.b = 0.0

    @property
    def name(self):
        return "M3" if self.history else "M2"

    def _xy(self, samples):
        """向量化特征矩阵 (逐样本 numpy 广播, 避免逐 k Python 循环)。"""
        Xs, ys = [], []
        for s in samples:
            e = s["e"]
            n = len(e) - 1
            if n <= 0:
                continue
            c = s["ctx"]
            pn = c["p_npu"]
            K = np.arange(1, n + 1, dtype=float)
            dT = np.asarray(s["dT_rc"][1:n + 1], dtype=float)
            en = np.asarray(s["e_npu"][1:n + 1], dtype=float)
            cols = [np.full(n, c["tq"]), np.full(n, c["dc"]),
                    np.full(n, c["dg"]), np.full(n, c["cap0"]),
                    np.full(n, pn), np.full(n, c["p_cpu"]),
                    np.full(n, c["p_gpu"]), np.full(n, c["elapsed"]),
                    dT, en, K,
                    np.full(n, pn * c["tq"]), np.full(n, pn * c["dc"]),
                    pn * K]
            if self.history:
                h = s.get("hist") or {}
                cols += [np.full(n, h.get(f, 0.0)) for f in FEATURES_HIST]
            Xs.append(np.column_stack(cols))
            ys.append(np.asarray(e[1:], dtype=float))
        if not Xs:
            return np.zeros((0, len(self.names))), np.zeros(0)
        return np.vstack(Xs), np.concatenate(ys)

    def fit(self, samples):
        X, y = self._xy(samples)
        if len(y) < 5:
            self.mu = np.zeros(X.shape[1])
            self.sd = np.ones(X.shape[1])
            self.w = np.zeros(X.shape[1])
            self.b = 0.0
            return self
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        Xs = (X - self.mu) / self.sd
        self.b = float(y.mean())
        yc = y - self.b
        A = Xs.T @ Xs + self.lam * np.eye(Xs.shape[1])
        self.w = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict_e(self, s, k, dT_rc_k):
        if k <= 0 or self.w is None:
            return 0.0
        x = np.asarray(feature_row(s, k, dT_rc_k, self.history))
        return float(self.b + self.w @ ((x - self.mu) / self.sd))

    def to_dict(self):
        return {"model": self.name, "lam": self.lam, "features": self.names,
                "feature_mean": self.mu.tolist() if self.mu is not None else None,
                "feature_std": self.sd.tolist() if self.sd is not None else None,
                "weights": self.w.tolist() if self.w is not None else None,
                "intercept": self.b}

    @classmethod
    def from_dict(cls, d):
        m = cls(lam=d["lam"], history=(d["model"] == "M3"))
        m.mu = np.asarray(d["feature_mean"])
        m.sd = np.asarray(d["feature_std"])
        m.w = np.asarray(d["weights"])
        m.b = float(d["intercept"])
        return m


def load_model(d):
    """从 to_dict 产物重建模型 (供 Phase 2/3 及冻结接口使用)。"""
    kind = d["model"]
    if kind == "M0":
        return M0Raw()
    if kind == "M1":
        return M1GearTime.from_dict(d)
    return RidgeResidual.from_dict(d)


def corrected_path(model, s):
    """T̂_corrected_k = T̂_RC_k + ê_k (ê_0=0 锚定初态)。"""
    sensor = np.asarray(s["sensor"], dtype=float)
    e = np.array([model.predict_e(s, k, s["dT_rc"][k])
                  for k in range(len(sensor))])
    e[0] = 0.0
    return sensor + e


def endpoint_errors(model, samples, horizons=(15, 30, 60)):
    """端点绝对温度误差 (校正后 T̂ vs 实测), 按 horizon 分组。
    返回 {h: {"rmse","mae","bias","n"}} + 全 k 增量残差统计。"""
    out = {}
    for h in horizons:
        errs = []
        for s in samples:
            if len(s["sensor"]) <= h:
                continue
            eh = model.predict_e(s, h, s["dT_rc"][h])
            errs.append(s["sensor"][h] + eh - s["meas"][h])
        a = np.asarray(errs)
        out[str(h)] = ({"rmse": round(float(np.sqrt((a**2).mean())), 4),
                        "mae": round(float(np.abs(a).mean()), 4),
                        "bias": round(float(a.mean()), 4), "n": len(a)}
                       if len(a) else None)
    return out


def rise_error(model, samples):
    """hist23/rank 口径: 预测温升 (max sensor - t0) 误差 vs 实测温升。
    样本须带 rise_meas (实测 max 温升); 校正后峰值 = max(corrected)。"""
    errs = []
    for s in samples:
        cp = corrected_path(model, s)
        pr = float(cp.max() - s["sensor"][0])
        errs.append(pr - s["rise_meas"])
    a = np.asarray(errs)
    if not len(a):
        return None
    return {"rise_mae_C": round(float(np.abs(a).mean()), 4),
            "rise_rmse_C": round(float(np.sqrt((a**2).mean())), 4),
            "rise_bias_C": round(float(a.mean()), 4), "n": len(a)}