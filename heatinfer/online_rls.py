"""在线参数估计: 带遗忘因子的递推最小二乘 (RLS).

    y_t = C2·(dT2/dt) - (T1-T2)/R12 = -θ1·T2 + θ2
    θ1 = 1/R2a(t)  等效外部导热系数
    θ2 = T_amb/R2a + P_other  等效环境热偏置
- dT2/dt 由调用方用 5s 滑窗线性回归斜率提供 (规避单步差分噪声)
- λ=0.95 遗忘因子 (约 20~40s 记忆窗口)
- 冷启动: θ 用离线标定先验初始化, 协方差取小值(正则化), 参数裁剪到物理区间
- 三个数值保护:
  1) 回归变量中心化 phi=[-(T2-Tref),1]: 窄温度区间内 [-T2,1] 强共线导致参数不可分
  2) 协方差上限裁剪: 无激励段遗忘因子使 P 按 1/λ 膨胀, 增益→1 引起参数飞走
  3) 新息门限 (robust RLS): 负载阶跃/冷却起点的快瞬态是双节点模型结构残差,
     超阈新息降权, 防止被误吸收为外部环境变化; 裁剪时 anti-windup 收缩 P
"""
import numpy as np


class OnlineRLS:
    def __init__(self, C2, R12, theta_prior, lam=0.95,
                 theta1_bounds=(0.02, 2.0), theta2_bounds=(0.0, 15.0),
                 p0_scale=0.02, t2_ref=35.0, innov_gate=1.0):
        self.C2, self.R12, self.lam = C2, R12, lam
        self.t2_ref = t2_ref
        # 中心化回归变量 phi=[-(T2-Tref), 1], 消除窄温度区间内的强共线性;
        # 内部参数 theta_c = [theta1, theta2 - theta1*Tref]
        self.theta = np.array([theta_prior[0],
                               theta_prior[1] - theta_prior[0] * t2_ref], float)
        # 冷启动保护: 小协方差 = 强先验正则化
        self.P = np.diag([(p0_scale * max(abs(theta_prior[0]), 0.05)) ** 2,
                          (p0_scale * max(abs(theta_prior[1]), 0.5)) ** 2])
        self.b1, self.b2 = theta1_bounds, theta2_bounds
        self.innov_gate = innov_gate
        # 协方差上限: 防止无激励段遗忘因子使 P 无限膨胀 (增益→1 导致参数飞走)
        self.p_cap = np.array([(0.25 * max(abs(theta_prior[0]), 0.05)) ** 2,
                               (0.06 * max(abs(theta_prior[1]), 0.5)) ** 2])
        self.hist = []

    def update(self, T1, T2, slope2, t=None):
        y = self.C2 * slope2 - (T1 - T2) / self.R12
        phi = np.array([-(T2 - self.t2_ref), 1.0])
        Pphi = self.P @ phi
        denom = self.lam + phi @ Pphi
        K = Pphi / denom
        err = y - phi @ self.theta
        # 新息门限 (robust RLS): 阶跃/冷却起点的快瞬态属双节点模型结构残差,
        # 超阈新息降权, 避免被误吸收为外部环境变化
        w = min(1.0, (self.innov_gate / max(abs(err), 1e-6)) ** 2)
        K = K * w
        self.theta = self.theta + K * err
        self.P = (self.P - np.outer(K, Pphi)) / self.lam
        # 协方差上限裁剪 (对角 congruence 缩放, 保持半正定)
        for i in range(2):
            if self.P[i, i] > self.p_cap[i]:
                f = np.sqrt(self.p_cap[i] / self.P[i, i])
                self.P[i, :] *= f
                self.P[:, i] *= f
        # 物理区间裁剪 + anti-windup (裁剪后收缩协方差, 防止积分饱和)
        t1 = float(np.clip(self.theta[0], *self.b1))
        t2 = float(np.clip(self.theta[1] + t1 * self.t2_ref, *self.b2))
        clipped = (t1 != self.theta[0]) or (t2 != self.theta[1] + t1 * self.t2_ref)
        self.theta = np.array([t1, t2 - t1 * self.t2_ref])
        if clipped:
            self.P *= 0.5
        rec = {"t": t, "T1": T1, "T2": T2, "slope2": slope2, "y": y,
               "innovation_W": float(err), "innovation_weight": float(w),
               "covariance_p11": float(self.P[0, 0]), "covariance_p22_centered": float(self.P[1, 1]),
               "gain_theta1": float(K[0]), "theta1": t1, "theta2": t2,
               "R2a_eff": 1.0 / t1,
               "Tamb_eff": t2 / t1}
        self.hist.append(rec)
        return rec