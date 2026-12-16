"""离线标定: 双节点 RC 模型参数辨识.

流程 (对应 plan 第一部分, 并按本机传感器特性做了工程修正):
1. 冷却阶段双指数拟合 -> 慢时间常数 tau2 ≈ R2a·C2, 外推 Tinf 作 T_amb 初值
2. R12: 温控钉住 T1 的稳态段, s1≈0 => P=(T1-T2)/R12 直接解出
3. C1: 加载初期升温 ramp (温控介入前) 由 C1·s1 = P-(T1-T2)/R12 解出
4. C2/R2a/P_other/T_amb: 机身节点方程(2)全程 ODE 仿真拟合 (实测 T1 作输入).
   注: 本机 cpuss 传感器非真结温, 冷却段背景功耗不全部流经该节点,
   故方程(1)只用于 ramp/稳态段, 不用于冷却段 (plan 工程坑#2 的实例).
5. 前向仿真验证机身温度轨迹.
"""
import argparse
import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, least_squares

from power_model import load_csv, compute_power, sliding_slope


def fit_cooling(t, T2):
    """双指数衰减拟合 (快过程=SoC热量再分配, 慢过程=机身向环境散热).
    返回 (tau2=慢时间常数, Tinf, A_slow, rmse)."""
    x = t - t[0]

    def model(x, tinf, a1, tau1, a2, tau2):
        return tinf + a1 * np.exp(-x / tau1) + a2 * np.exp(-x / tau2)

    p0 = [T2[-1] - 2, 3.0, 60.0, 3.0, 400.0]
    lo = [T2[-1] - 15, 0.0, 10.0, 0.0, 100.0]
    hi = [T2[-1] + 5, 30.0, 300.0, 30.0, 7200.0]
    popt, _ = curve_fit(model, x, T2, p0=p0, bounds=(lo, hi), maxfev=40000)
    tinf, a1, tau1, a2, tau2 = popt
    if tau1 > tau2:  # 保证 tau2 是慢过程
        a1, tau1, a2, tau2 = a2, tau2, a1, tau1
    rmse = float(np.sqrt(np.mean((model(x, *popt) - T2) ** 2)))
    print(f"[cooling] fast: A={a1:.2f}C tau={tau1:.0f}s | slow: A={a2:.2f}C tau={tau2:.0f}s")
    return float(tau2), float(tinf), float(a2), rmse


def identify(data, phases, t2_key="T2", slope_win=5.0):
    t = data["uptime"]
    T1, T2 = data["T1"], data[t2_key]
    _, _, P = compute_power(data)
    cool = next(p for p in phases if p["name"] == "cool")
    load = next(p for p in phases if p["name"] == "load")
    cmask = (t >= cool["start"] + 10) & (t <= cool["end"])
    tau2, tinf, amp, cool_rmse = fit_cooling(t[cmask], T2[cmask])
    print(f"[cooling] tau2={tau2:.1f}s  Tinf={tinf:.2f}C  A={amp:.2f}C  rmse={cool_rmse:.3f}C")

    s1 = sliding_slope(t, T1, slope_win)
    s2 = sliding_slope(t, T2, slope_win)
    k = np.ones(5) / 5
    Ps = np.convolve(P, k, mode="same")
    dT = T1 - T2

    # --- R12: 温控钉住 T1 的稳态段 (s1≈0 => P = (T1-T2)/R12) ---
    pin = ((t >= load["start"] + 20) & (t <= load["end"] - 5)
           & (np.abs(s1) < 0.05) & (Ps > 3.0))
    a = float(np.median(Ps[pin] / dT[pin]))
    R12 = 1.0 / a
    print(f"[R12] pinned-load segment n={pin.sum()}  R12={R12:.2f} K/W")

    # --- C1: 加载初期升温 ramp (温控介入前) ---
    ramp = ((t >= load["start"] + 2) & (t <= load["start"] + 25)
            & (s1 > 0.3) & np.isfinite(s1))
    C1 = float(np.median((Ps[ramp] - a * dT[ramp]) / s1[ramp]))
    C1 = float(np.clip(C1, 0.2, 30.0))
    print(f"[C1] load-ramp segment n={ramp.sum()}  C1={C1:.2f} J/K")

    # --- C2/R2a/P_other/T_amb: 机身节点 ODE 全程拟合 (T1 实测作输入) ---
    def sim_T2(x):
        C2, R2a, Po, Tamb = x
        def rhs(tt, y):
            t1 = np.interp(tt, t, T1)
            return [(a * (t1 - y[0]) - (y[0] - Tamb) / R2a + Po) / C2]
        sol = solve_ivp(rhs, [t[0], t[-1]], [T2[0]], t_eval=t, max_step=2.0)
        return sol.y[0]

    x0 = [80.0, float(np.clip(tau2 / 80.0, 1.5, 25.0)), 0.8,
          float(np.clip(tinf - 3, 16.0, 35.0))]
    res = least_squares(lambda x: sim_T2(x) - T2, x0=x0,
                        bounds=([5.0, 1.0, 0.0, 15.0], [400.0, 60.0, 6.0, 36.0]),
                        x_scale="jac")
    C2, R2a, Po, Tamb = res.x
    rmse2 = float(np.sqrt(np.mean(res.fun ** 2)))
    print(f"[body-ODE] C2={C2:.1f} J/K  R2a={R2a:.2f} K/W  P_other={Po:.2f} W  "
          f"T_amb={Tamb:.2f}C  rmse={rmse2:.3f}C  (tau2_model={R2a*C2:.0f}s vs cool {tau2:.0f}s)")
    params = {"C1": C1, "C2": float(C2), "R12": float(R12),
              "R2a": float(R2a), "tau2": tau2, "T_amb": float(Tamb),
              "P_other": float(Po), "cool_rmse": cool_rmse, "body_rmse": rmse2,
              "t2_sensor": t2_key,
              "theta_prior": [float(1 / R2a), float(Tamb / R2a + Po)]}
    return params, (t, T1, T2, P, pin | ramp)


def simulate(params, t, P, T1_0, T2_0, P_other=None):
    """前向仿真验证."""
    C1, C2, R12, R2a = params["C1"], params["C2"], params["R12"], params["R2a"]
    Tamb = params["T_amb"]
    Po = params["P_other"] if P_other is None else P_other
    Ps = np.convolve(P, np.ones(5) / 5, mode="same")

    def rhs(tt, y):
        p = np.interp(tt, t, Ps)
        return [(p - (y[0] - y[1]) / R12) / C1,
                ((y[0] - y[1]) / R12 - (y[1] - Tamb) / R2a + Po) / C2]

    sol = solve_ivp(rhs, [t[0], t[-1]], [T1_0, T2_0], t_eval=t, max_step=2.0)
    return sol.y[0], sol.y[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--t2", default="T2",
                    choices=["T2", "T2_batt", "T2_shell", "T2_skin"])
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    with open(args.csv.replace(".csv", "_phases.json")) as f:
        meta = json.load(f)
    data = load_csv(args.csv)
    params, (t, T1, T2, P, use) = identify(data, meta["phases"], args.t2)
    # 机身节点验证: 实测 T1 作输入; SoC 节点仅作参考 (cpuss 非真结温)
    a = 1.0 / params["R12"]

    def rhs2(tt, y):
        t1 = np.interp(tt, t, T1)
        return [(a * (t1 - y[0]) - (y[0] - params["T_amb"]) / params["R2a"]
                 + params["P_other"]) / params["C2"]]
    sol2 = solve_ivp(rhs2, [t[0], t[-1]], [T2[0]], t_eval=t, max_step=2.0)
    T2s = sol2.y[0]
    T1s, _ = simulate(params, t, P, T1[0], T2[0])
    tag = meta["tag"]
    with open(os.path.join(args.outdir, f"{tag}_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    tmin = (t - t[0]) / 60
    for p in meta["phases"]:
        for a_ in ax:
            a_.axvspan((p["start"] - t[0]) / 60, (p["end"] - t[0]) / 60,
                       alpha=0.08, color="red" if p["name"] == "load" else "gray")
    ax[0].plot(tmin, T1, label="T1 measured (cpuss max)")
    ax[0].plot(tmin, T1s, "--", alpha=0.6, label="T1 sim (2-node ref, see caveat)")
    ax[0].set_ylabel("SoC temp (C)")
    ax[0].legend()
    ax[1].plot(tmin, T2, label=f"T2 measured ({args.t2})")
    ax[1].plot(tmin, T2s, "--", label="T2 sim (body ODE, measured T1 input)")
    ax[1].set_ylabel("Body temp (C)")
    ax[1].legend()
    ax[2].plot(tmin, P, alpha=0.4, label="P active (raw)")
    ax[2].plot(tmin, np.convolve(P, np.ones(5) / 5, mode="same"), label="P active (5s MA)")
    ax[2].set_ylabel("Power (W)")
    ax[2].set_xlabel("time (min)")
    ax[2].legend()
    fig.suptitle(f"Offline calibration: C1={params['C1']:.2f}J/K C2={params['C2']:.1f}J/K "
                 f"R12={params['R12']:.2f}K/W R2a={params['R2a']:.2f}K/W")
    fig.tight_layout()
    out = os.path.join(args.outdir, f"{tag}_calibration.png")
    fig.savefig(out, dpi=130)
    print(f"[calibrate] params + plot saved: {out}")


if __name__ == "__main__":
    main()