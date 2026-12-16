"""多源星型 RC 网络联合标定 (第一站修正).

单源标定的 R12i 在多源并发下不守恒: CPU 热经 GPU 节点二次流入机身被重复计数
(cpu_only 时 Q_in > P_cpu). 补 CPU<->GPU 直接耦合支路 R_cg 后能量守恒恢复:
  C1c dT1c = Pc - (T1c-T2)/R12c - (T1c-T1g)/Rcg
  C1g dT1g = Pg + f*Pc - (T1g-T2)/R12g + (T1c-T1g)/Rcg
  C2  dT2  = (T1c-T2)/R12c + (T1g-T2)/R12g - (T2-Tamb)/R2a + Po
机身 (C2,R2a,Po,Tamb) 仍共享 CPU 路器件级属性; 只拟合局部 [C1c,R12c,C1g,R12g,Rcg,f].
用法: python3 calibrate_dual.py [csv]
"""
import argparse
import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from power_model import load_csv, compute_power

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_rhs(t, Pcs, Pgs, C1c, R12c, C1g, R12g, Rcg, f, C2, R2a, Po, Tamb):
    def rhs(tt, y):
        pc = np.interp(tt, t, Pcs)
        pg = np.interp(tt, t, Pgs) + f * np.interp(tt, t, Pcs)
        qc = (y[0] - y[2]) / R12c
        qg = (y[1] - y[2]) / R12g
        qcg = (y[0] - y[1]) / Rcg
        return [(pc - qc - qcg) / C1c, (pg - qg + qcg) / C1g,
                (qc + qg - (y[2] - Tamb) / R2a + Po) / C2]
    return rhs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=os.path.join(ROOT, "data", "dual.csv"))
    ap.add_argument("--body", default=os.path.join(ROOT, "results", "calib_params.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "dual_params.json"))
    args = ap.parse_args()
    body = json.load(open(args.body))
    C2, R2a, Po, Tamb = body["C2"], body["R2a"], body["P_other"], body["T_amb"]

    data = load_csv(args.csv)
    t = data["uptime"]
    T1c, T1g, T2 = data["T1"], data["T1g"], data["T2"]
    Pcs, Pgs, _ = compute_power(data)
    # 降采样拟合 (1Hz -> 2s) 加速
    idx = np.arange(0, len(t), 2)
    tt, yc, yg, y2 = t[idx], T1c[idx], T1g[idx], T2[idx]
    pc, pg = Pcs[idx], Pgs[idx]

    def resid(x):
        C1c, R12c, C1g, R12g, Rcg, f = x
        rhs = make_rhs(tt, pc, pg, C1c, R12c, C1g, R12g, Rcg, f, C2, R2a, Po, Tamb)
        sol = solve_ivp(rhs, (tt[0], tt[-1]), [yc[0], yg[0], y2[0]],
                        t_eval=tt, method="LSODA", rtol=1e-5, atol=1e-7)
        if sol.y.shape[1] != len(tt):
            return np.full(3 * len(tt), 1e3)
        return np.concatenate([(sol.y[0] - yc) / 3.0,
                               (sol.y[1] - yg) / 3.0,
                               (sol.y[2] - y2) / 0.5])

    x0 = [8.0, 8.0, 2.5, 4.0, 6.0, 0.15]
    lo = [0.5, 1.0, 0.3, 1.0, 1.0, 0.0]
    hi = [40.0, 40.0, 20.0, 30.0, 60.0, 1.0]
    r = least_squares(resid, x0, bounds=(lo, hi),
                      x_scale=np.array([8.0, 8.0, 2.5, 4.0, 6.0, 0.15]),
                      diff_step=1e-3, max_nfev=200)
    C1c, R12c, C1g, R12g, Rcg, f = r.x
    rhs = make_rhs(t, Pcs, Pgs, C1c, R12c, C1g, R12g, Rcg, f, C2, R2a, Po, Tamb)
    sol = solve_ivp(rhs, (t[0], t[-1]), [T1c[0], T1g[0], T2[0]],
                    t_eval=t, method="LSODA", rtol=1e-6, atol=1e-8)
    rmse = lambda a, b: float(np.sqrt(np.nanmean((a - b) ** 2)))
    out = {"C1c": C1c, "R12c": R12c, "C1g": C1g, "R12g": R12g, "Rcg": Rcg,
           "f_cpu_into_gpu_node": f, "C2": C2, "R2a": R2a, "P_other": Po,
           "T_amb": Tamb, "theta_prior": body["theta_prior"],
           "t1_sensor": "T1", "t2_sensor": "T2", "path": "dual",
           "rmse_T1c": rmse(sol.y[0], T1c), "rmse_T1g": rmse(sol.y[1], T1g),
           "rmse_T2": rmse(sol.y[2], T2)}
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()