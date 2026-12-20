#!/usr/bin/env python3
"""C3 在线状态/特征装配 (计划 v2 §2.3, 第三步)。

每 4 s 一拍从设备 sampler 累积 CSV 装配冻结 M3 接口 (c3_policy.predict →
evaluate_actions) 所需输入, 全部因果 (只用 now 及之前已观测样本):
  state      = (T1c, T1g, T2) 因果 ZOH 热状态 (vpm.thermal_state_at 口径)
  history    = M3 历史特征 dict (fit_c2_residual.history_arrays, [t-60,t) 生效功率)
  foreground = (pc, pg) 前台功率 EMA + 下界 (scheduler.run_experiment 同口径)
  init_cap   = 当前实测 CPU7 cap 百分点 C(t) = cpu7_cap/cpu7_hw*100
  quiet      = 当前 quiet_therm (°C, 独立热保护红线判据)

与 C2 冻结口径对齐的关键适配:
  - C3 sampler.sh 输出原始热区 c0..c3/g0..g3, 无旧 perf_sweep 的 cpuss_max/gpuss
    列。本模块合成 cpuss_max=max(c0..c3)、gpuss=max(g0..g3) (与 power_model.T1/T1g
    同义), 再走 resample_traj 产 *_zoh 因果温度, 保证 thermal_state_at 与
    history_arrays 与 C2 评价管线逐位同口径。
  - 历史功率按"生效挡"历史构建 (gear_segments), 停载/暂停为 0 W; phase 显式
    gear 字段优先 (vpm.phase_gear), kind="paced"。请求/生效/未知挡由 run_c3
    记录区分, 本模块只消费已确认的生效段。
  - 前台功率下界 floor 由前台独占基线分位数标定 (run_c3 传入), EMA tau=6 s
    (scheduler.TotalPowerEMA), 与 current 臂同源, 保证臂间前台估计可比。

本模块不触设备、不发控制文件、不做快环、不选挡 (选挡在 c3_policy.decide)。
RLS theta2 自适应与换挡后 15 s 暂停更新由 run_c3 在 env["sch"] 上推进
(scheduler.observe_pace_row), predict 读取自适应后的 theta。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fit_perf_model as fpm  # noqa: E402
import fit_c2_residual as fcr  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
import power_model as pm  # noqa: E402
from scheduler import TotalPowerEMA  # noqa: E402

HISTORY_WINDOW_S = 60.0   # [t-60, t) 历史特征窗 (§2.3)
RESAMPLE_PAD_S = 5.0      # 重采样窗前向余量 (保证 60s 历史完整)
EMA_TAU_S = 6.0           # 前台功率 EMA 时间常数 (scheduler 同口径)


def load_c3_sweep(csv_path):
    """加载 C3 sampler CSV → 与 resample_traj/thermal_state_at 兼容的 dict。

    合成 cpuss_max/gpuss (原始热区取 max), 温度毫摄氏度→°C, cap_pct 归一化。
    只读数值列; 缺失热区 (nan) 保留 nan 由上层守卫判缺失。
    """
    raw = np.genfromtxt(csv_path, delimiter=",", names=True)
    if raw.dtype.names is None:
        raise ValueError(f"sampler CSV 无表头/空文件: {csv_path}")
    d = {k: np.atleast_1d(raw[k]).astype(float) for k in raw.dtype.names}
    for s in ("quiet", "skin", "shell"):
        if s in d:
            d[s] = d[s] / 1000.0
    c = np.stack([d.get(k, np.full_like(d["uptime"], np.nan))
                  for k in ("c0", "c1", "c2", "c3")])
    g = np.stack([d.get(k, np.full_like(d["uptime"], np.nan))
                  for k in ("g0", "g1", "g2", "g3")])
    with np.errstate(invalid="ignore"):
        d["cpuss_max"] = np.nanmax(c, axis=0) / 1000.0
        d["gpuss"] = np.nanmax(g, axis=0) / 1000.0
    if "cpu7_cap" in d and "cpu7_hw" in d:
        hw = d["cpu7_hw"]
        ok = np.isfinite(hw) & (hw > 0) & np.isfinite(d["cpu7_cap"])
        pct = np.full_like(d["cpu7_cap"], np.nan)
        pct[ok] = d["cpu7_cap"][ok] / hw[ok] * 100.0
        d["cap_pct"] = pct
    return d


class PowerEstimator:
    """前台功率 EMA + 下界 (scheduler.run_experiment 同口径)。

    observe(data) 喂入 power_model.load_csv 结果, 推进 cpu/gpu EMA;
    foreground 返回 (pc, pg): pc=max(cpu_ema, floor-gpu_ema), pg=gpu_ema。
    floor 为前台独占基线分位数 (run_c3 标定), 缺省 0 退化为纯 EMA。
    """

    def __init__(self, floor_W=0.0, tau=EMA_TAU_S):
        self.cpu_ema = TotalPowerEMA(tau=tau)
        self.gpu_ema = TotalPowerEMA(tau=tau)
        self.floor = float(floor_W)
        self.n_obs = 0

    def observe(self, data):
        pc, pg, power = pm.compute_power(data)
        t = data["uptime"]
        if len(t) >= 2:
            self.cpu_ema.observe(t[1:], pc[1:])
            self.gpu_ema.observe(t[1:], pg[1:])
            self.n_obs += len(t) - 1
        return pc, pg, power

    @property
    def foreground(self):
        if self.cpu_ema.value is None or self.gpu_ema.value is None:
            return None
        pg = float(self.gpu_ema.value)
        pc = max(float(self.cpu_ema.value), self.floor - pg)
        return (pc, pg)


def gear_phases(gear_segments):
    """生效挡历史 → history_arrays 所需 meta (kind=paced, 显式 gear 字段)。

    gear_segments: [{"start": uptime, "end": uptime, "gear": sleep_ms|-1}, ...]
    暂停/停载段 gear=-1 → 入热 0 W (vpm.phase_gear 显式 gear 优先)。
    """
    phases = [{"name": "on", "start": float(s["start"]),
               "end": float(s["end"]), "gear": int(s["gear"])}
              for s in gear_segments if s["end"] > s["start"]]
    return {"kind": "paced", "phases": phases}


def assemble(sampler_csv, gear_segments, gear_w, power_est, now_uptime,
             window_s=HISTORY_WINDOW_S):
    """装配单拍 M3 输入。返回 dict 或 None (样本不足/时间停滞)。

    因果性: 重采样窗 [now-window-pad, now], 取末网格点为当前拍;
    history_arrays 只用 i 及之前观测; thermal_state_at 用 *_zoh 因果温度。
    """
    d = load_c3_sweep(sampler_csv)
    t = d["uptime"]
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return None
    if now_uptime - t[-1] > 5.0:
        return None  # 采样停滞 (失联守卫由 run_c3 另判)
    start = max(float(t[0]), now_uptime - window_s - RESAMPLE_PAD_S)
    dr = fpm.resample_traj(d, start=start, end=now_uptime)
    grid = dr["uptime"]
    if len(grid) < 2:
        return None
    mask = np.ones(len(grid), dtype=bool)
    i0 = len(grid) - 1
    state = vpm.thermal_state_at(dr, mask, i0)
    meta = gear_phases(gear_segments)
    hist_arr = fcr.history_arrays(dr, mask, meta, gear_w)
    history = {k: float(v[i0]) for k, v in hist_arr.items()}
    cap = float(dr["cap_pct"][i0]) if np.isfinite(dr["cap_pct"][i0]) else None
    quiet = float(dr["quiet_zoh"][i0])
    fg = power_est.foreground if power_est is not None else None
    return {"state": state, "history": history, "foreground": fg,
            "init_cap": cap, "quiet": quiet, "cap": cap,
            "grid_uptime": float(grid[i0]), "n_grid": len(grid),
            "history_window_s": float(grid[i0] - grid[0])}


def frame_guards(fg_rows, now_uptime, focus_pkg, expected_pkg,
                 stale_tol_s=3.0):
    """前台守卫 (§2.3): 焦点已知/切换确认/帧采集有效。

    fg_rows: c3_fg_probe CSV 行 (uptime,fg_pkg,focus_ok,refresh_hz,gfx_total,gfx_janky)。
    返回 {foreground_known, switch_confirmed, frame_ok, refresh_hz, focus_ok}。
    帧采集失效 (近期无焦点命中样本或 gfx 空) → frame_ok=False (decide 暂停)。
    """
    recent = [r for r in fg_rows
              if r.get("uptime") and now_uptime - float(r["uptime"]) <= stale_tol_s]
    focus_ok = any(r.get("focus_ok") == "1" for r in recent)
    fg_pkg = recent[-1].get("fg_pkg") if recent else None
    foreground_known = fg_pkg == expected_pkg
    gfx_ok = any(r.get("gfx_total") for r in recent)
    rh = None
    for r in reversed(recent):
        if r.get("refresh_hz"):
            rh = float(r["refresh_hz"])
            break
    return {"foreground_known": bool(foreground_known),
            "switch_confirmed": bool(focus_ok),
            "frame_ok": bool(gfx_ok and focus_ok),
            "refresh_hz": rh, "focus_ok": bool(focus_ok),
            "fg_pkg": fg_pkg}