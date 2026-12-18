#!/usr/bin/env python3
"""标定 "温度→CPU 性能上限" 映射与厂商温控阈值 (quiet/skin 双模型)。

输入: run_perf_sweep.py 产出的 perf_sweep_<stamp>.csv + _phases.json (可多条训练轨迹)
  列: uptime,quiet,skin,cpuss_max,cpu0_cap,cpu4_cap,cpu7_cap,cpu7_cur,cpu7_hw[,cpu4_hw]
  温度毫摄氏度, 频率 KHz; phases 含 heat/cool 边界 uptime。

方法 (去循环论证):
  1. cpu7 cap_pct = cpu7_cap/cpu7_hw, 聚类成离散限频档 (OPP)。
  2. 对 quiet/skin/cpuss_max 分别标定 entry/exit 阈值与 heat 包络映射, 产出 models。
     传感器/模型的最终选择由 validate_perf_models.py 在独立测试轨迹上的预测能力
     决定; 本脚本只给出基于加热段阶梯准确率的 provisional 选择与诊断分数,
     不以"必须存在迟滞"作为准入条件 (允许无迟滞模型竞争)。
  3. entry_C: heat 段首次降入某档的温度; exit_C: cool 段确实回升离开某档的温度;
     未辨识的 exit 保持 null (禁止全局均值兜底)。迟滞带宽=entry-exit 仅作诊断。
  4. 多条训练轨迹的阈值按档取中位数合并; 标定只用训练轨迹。

输出: results/perf_headroom_params.json
  {sensor, levels, mapping_points, models:{quiet,skin,cpuss_max},
   t2_to_sensor, sensor_scores, selected_model, selection_evidence, split,
   aggregate_weights, cpu7_hw_khz}

训练/测试划分: 标定只用训练轨迹 (完整轨迹为单位, 杜绝相邻点泄漏)。
  位置 csv 与 --train/--test 合并后按轨迹名默认分组: perf_traj_* → 测试,
  其余 (perf_sweep_*) → 训练; 显式 --train/--test 优先。
"""
import argparse
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENSORS = ["quiet", "skin", "cpuss_max"]


def load_sweep(csv_path):
    raw = np.genfromtxt(csv_path, delimiter=",", names=True)
    d = {k: raw[k] for k in raw.dtype.names}
    for s in SENSORS:
        d[s] = d[s] / 1000.0  # 毫摄氏度 → °C
    # gpuss (GPU 热点, 新探针列): 同样毫摄氏度→°C; 不进 SENSORS 标定列表
    # (仅作热模型 T1g 初值, 不参与 cap 模型竞争)。旧 CSV 缺列时不创建。
    if "gpuss" in d:
        d["gpuss"] = d["gpuss"] / 1000.0
    d["cap_pct"] = d["cpu7_cap"] / d["cpu7_hw"] * 100.0
    # cpu4 归一化: 优先用 cpu4 自身硬件上限; 旧 CSV 缺列时回退 prime 上限并标注。
    if "cpu4_hw" in d:
        d["cpu4_pct"] = d["cpu4_cap"] / d["cpu4_hw"] * 100.0
        d["cpu4_norm"] = "cpu4_hw"
    else:
        d["cpu4_pct"] = d["cpu4_cap"] / d["cpu7_hw"] * 100.0
        d["cpu4_norm"] = "cpu7_hw_fallback"
    # 四频率域 (policy0/2/5/7) 各自硬件上限归一化: 供非对称热干扰标定。
    # 旧 CSV 缺列/节点空值 (nan) 时对应点置 nan, 不强行回退 prime 上限。
    for dom, capk, hwk in (("cpu0", "cpu0_cap", "cpu0_hw"),
                           ("cpu5", "cpu5_cap", "cpu5_hw")):
        if hwk in d and capk in d:
            hw = d[hwk]
            ok = np.isfinite(hw) & (hw > 0) & np.isfinite(d[capk])
            pct = np.full_like(d[capk], np.nan)
            pct[ok] = d[capk][ok] / hw[ok] * 100.0
            d[f"{dom}_pct"] = pct
    return d


# 离散档位/频率字段 (零阶保持): cap 是离散 OPP 档, 线性插值会产生
# 不存在档位且用未来观测泄漏降频时刻 (评审 P0-3)。温度真值用离线
# 线性插值; 预测初态用因果 ZOH (仅历史样本, *_zoh 变体)。
def _is_zoh_field(k):
    return any(tok in k for tok in ("cap", "_hw", "_cur", "_pct"))


def resample_traj(d, start=None, end=None):
    """按设备 uptime 重采样到均匀 1s 网格 (fit/validate 共用时间口径,
    评审 P0-3/P1): 采样实际间隔非严格 1s, 按行号 i+h 会混入时间错位。
    字段语义: 离散 cap/频率零阶保持 (最近已观测值, 不产生假档位/
    不泄漏未来); 连续温度线性插值 (离线真值); 另产 *_zoh 因果温度
    (仅历史样本) 供预测初态。返回新 dict (uptime=grid)。"""
    t = np.asarray(d["uptime"], dtype=float)
    if start is None:
        start = float(t[0])
    if end is None:
        end = float(t[-1])
    mask = (t >= start) & (t <= end)
    src = t[mask]
    if len(src) < 2:
        return {k: (np.asarray(v)[mask] if k != "uptime" else src)
                for k, v in d.items()}
    t0, t1 = float(src[0]), float(src[-1])
    grid = np.arange(np.ceil(t0), np.floor(t1) + 1e-9, 1.0)
    zi = np.clip(np.searchsorted(src, grid, side="right") - 1, 0, len(src) - 1)
    out = {"uptime": grid}
    for k, v in d.items():
        if k == "uptime":
            continue
        if not np.issubdtype(np.asarray(v).dtype, np.number):
            out[k] = v  # 非数值元数据 (如 cpu4_norm 标签) 原样保留
            continue
        arr = np.asarray(v, dtype=float)[mask]
        out[k] = arr[zi] if _is_zoh_field(k) else np.interp(grid, src, arr)
    for s in ("quiet", "skin", "cpuss_max", "gpuss"):
        if s in d and np.issubdtype(np.asarray(d[s]).dtype, np.number):
            out[s + "_zoh"] = np.asarray(d[s], dtype=float)[mask][zi]
    return out


def discover_levels(cap_pct, tol=0.5):
    """把 cap_pct 聚类成离散档, 返回降序排列的档中心列表。"""
    vals = np.sort(np.unique(np.round(cap_pct, 1)))[::-1]
    centers = []
    for v in vals:
        if not centers or abs(v - centers[-1]) > tol:
            centers.append(float(v))
    merged = []
    for c in centers:
        members = cap_pct[np.abs(cap_pct - c) <= tol]
        merged.append(float(np.mean(members)))
    return sorted(set(round(m, 2) for m in merged), reverse=True)


def assign_level(cap_pct, levels):
    lv = np.array(levels)
    return np.argmin(np.abs(cap_pct[:, None] - lv[None, :]), axis=1)


def extract_thresholds(d, lvl_idx, heat_mask, cool_mask, levels, sensor):
    """从真实切换点提取每档 entry/exit。exit 只在冷却确实离开该档时取值,
    否则 null (避免把数据末端温度误当退出阈值而产生负迟滞)。"""
    T = d[sensor]
    hi = np.where(heat_mask)[0]
    ci = np.where(cool_mask)[0]
    entry = {k: None for k in range(len(levels))}
    exit_ = {k: None for k in range(len(levels))}
    for a, b in zip(hi[:-1], hi[1:]):
        if lvl_idx[b] > lvl_idx[a]:
            k = int(lvl_idx[b])
            if entry[k] is None:
                entry[k] = float(T[b])
    for a, b in zip(ci[:-1], ci[1:]):
        if lvl_idx[b] < lvl_idx[a]:
            k = int(lvl_idx[a])
            exit_[k] = float(T[a])
    return entry, exit_


def heat_staircase_score(T, lvl_idx, heat_mask, levels, entry):
    """加热段阶梯映射锐利度 (诊断): 用 entry 阈值按温度预测档位的准确率与 RMSE。"""
    caps = np.array(levels)
    thr = sorted((entry[k], k) for k in range(1, len(levels)) if entry[k] is not None)
    hm_T = T[heat_mask]
    hm_idx = lvl_idx[heat_mask]
    pred = np.zeros(len(hm_T), dtype=int)
    for i, x in enumerate(hm_T):
        k = 0
        for t_k, kk in thr:
            if x >= t_k:
                k = kk
        pred[i] = k
    acc = float(np.mean(pred == hm_idx)) if len(hm_idx) else 0.0
    rmse = float(np.sqrt(np.mean((caps[pred] - caps[hm_idx]) ** 2))) if len(hm_idx) else 0.0
    return acc, rmse


def mapping_points_for(d, heat_mask, sensor):
    """heat 包络 (sensor_T, cap_pct), 单调化 (累积最小) 供分段线性。"""
    hs = np.argsort(d[sensor][heat_mask])
    map_T = d[sensor][heat_mask][hs]
    map_cap = np.minimum.accumulate(d["cap_pct"][heat_mask][hs])
    return [[round(float(a), 2), round(float(b), 2)]
            for a, b in zip(map_T[::5], map_cap[::5])]


def calibrate_sensor(trajs, levels, sensor):
    """对单传感器跨训练轨迹标定: 阈值按档取中位数合并, 输出 levels/mapping/scores。
    trajs: [(d, lvl_idx, heat_mask, cool_mask), ...]。"""
    entries = {k: [] for k in range(len(levels))}
    exits = {k: [] for k in range(len(levels))}
    accs, rmses, hysts, corrs = [], [], [], []
    map_d = map_hm = None
    for d, lvl_idx, hm, cm in trajs:
        entry, exit_ = extract_thresholds(d, lvl_idx, hm, cm, levels, sensor)
        for k in range(len(levels)):
            if entry[k] is not None:
                entries[k].append(entry[k])
            if exit_[k] is not None:
                exits[k].append(exit_[k])
        acc, rmse = heat_staircase_score(d[sensor], lvl_idx, hm, levels, entry)
        accs.append(acc), rmses.append(rmse)
        for k in range(1, len(levels)):
            if entry[k] is not None and exit_[k] is not None:
                hysts.append(entry[k] - exit_[k])
        if hm.sum() > 2:
            corrs.append(float(np.corrcoef(d[sensor][hm], d["cap_pct"][hm])[0, 1]))
        # 用第一条轨迹的 heat 包络作映射代表 (多轨迹合并见 mapping 拼接)
        if map_d is None:
            map_d, map_hm = d, hm
    thresholds = []
    hw = trajs[0][0]["cpu7_hw"][0]
    for k, cap in enumerate(levels):
        e = float(np.median(entries[k])) if entries[k] else None
        x = float(np.median(exits[k])) if exits[k] else None
        rec = {"cap_pct": round(cap, 2), "freq_khz": int(round(cap / 100.0 * hw)),
               "entry_C": round(e, 2) if e is not None else None,
               "exit_C": round(x, 2) if x is not None else None}
        if e is not None and x is not None:
            rec["hysteresis_C"] = round(e - x, 2)
        thresholds.append(rec)
    # 拼接所有训练轨迹的 heat 包络映射点
    all_pts = []
    for d, lvl_idx, hm, cm in trajs:
        all_pts += mapping_points_for(d, hm, sensor)
    all_pts.sort(key=lambda p: p[0])
    scores = {"heat_acc": round(float(np.mean(accs)), 4) if accs else 0.0,
              "heat_rmse_pp": round(float(np.mean(rmses)), 3) if rmses else 0.0,
              "mean_hysteresis_C": round(float(np.mean(hysts)), 3) if hysts else 0.0,
              "corr": round(float(np.mean(corrs)), 4) if corrs else 0.0}
    return {"levels": thresholds, "mapping_points": all_pts, "scores": scores}


def provisional_select(models):
    """纯预测能力 provisional 选择 (无迟滞门槛): 加热段准确率降序, RMSE 升序。
    最终选择由 validate_perf_models.py 在独立测试轨迹上决定。"""
    order = sorted(SENSORS,
                   key=lambda s: (-models[s]["scores"]["heat_acc"],
                                  models[s]["scores"]["heat_rmse_pp"]))
    return order[0]


def fit_t2_to_sensor(trajs_raw, sensor):
    """T2(quiet) → sensor 线性映射, 每模型独立标定 (拼接全部训练轨迹)。
    quiet 为恒等映射; 其余 polyfit + heat/cool 分段残差诊断。
    静态线性映射已降级为可选; 动态映射 f(T_quiet,T_skin,dT/dt,P) 列为后续。"""
    if sensor == "quiet":
        return {"slope": 1.0, "intercept": 0.0}
    q = np.concatenate([d["quiet"] for d, _, _ in trajs_raw])
    s = np.concatenate([d[sensor] for d, _, _ in trajs_raw])
    slope, intercept = np.polyfit(q, s, 1)
    out = {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4)}
    for tag, mi in (("heat", 1), ("cool", 2)):
        errs = []
        for d, hm, cm in trajs_raw:
            m = hm if mi == 1 else cm
            if m.sum() > 2:
                pred = slope * d["quiet"][m] + intercept
                errs.extend(((pred - d[sensor][m]) ** 2).tolist())
        if errs:
            out[f"{tag}_rmse_C"] = round(float(np.sqrt(np.mean(errs))), 3)
    return out


def traj_ctx(d, hm, cm, meta, gear_w):
    """轨迹功率上下文: (npu_w, pc, kind)。paced 按挡位表取等效功率;
    cpu_load 无 NPU 入热 (pc=6.0 前台 busy-loop 等效, 与 validate 口径一致);
    alternating/npu_max 用满速功率。"""
    kind = meta.get("kind", "npu_max")
    params = meta.get("params", {})
    if kind == "paced":
        return gear_w.get(params.get("sleep_ms", 0), gear_w.get(0, 12.58)), 1.0, kind
    if kind == "cpu_load":
        return 0.0, 6.0, kind
    return gear_w.get(0, 12.58), 1.0, kind


def dyn_window_ok(meta, ti, npu_w, gear_w_max, power_frac_gate=0.25,
                  min_elapsed_s=45.0):
    """标定窗资格 (与预测器 _dyn_enabled 门控同口径): 功率≥门控分数×满功率;
    交替轨迹另需 on 段链累计时长≥min_elapsed_s (off 清零)。"""
    if npu_w < power_frac_gate * gear_w_max:
        return False
    if meta.get("kind") == "alternating":
        cur = 0.0
        for p in sorted(meta.get("phases", []), key=lambda x: x["start"]):
            if p["name"].startswith("on_") and p["start"] <= ti:
                cur += min(p["end"], ti) - p["start"]
            elif p["name"].startswith("off_") and p["start"] < ti:
                cur = 0.0
        return cur >= min_elapsed_s
    return True


def fit_sensor_lead(ctxs, levels, dp_path, gear_w, horizon=60, k_fit=15):
    """quiet 域超前校正 lead (s): 仅满速持续加热轨迹 (npu_max) heat 段标定,
    与旧口径一致。低挡 T2 斜率小残差结构不同, 交替 on 段初态非冷机稳态,
    混入都会拉漂 lead (实测 4.347→4.183/4.639 致 T1 h30 回归)。
    最小二乘 resid(quiet实测 - T2预测) = lead * slope(T2预测)。
    dual_params 缺失时返回 0。"""
    if not os.path.exists(dp_path):
        return 0.0
    import perf_headroom as ph
    from scheduler import Scheduler
    with open(dp_path) as f:
        dp = json.load(f)
    sch = Scheduler(dp, 45.0, horizon=float(horizon))
    params = {"levels": levels, "sensor": "quiet", "selected_model": "quiet",
              "mapping_points": [[30.0, 100.0], [60.0, 40.0]],
              "models": {"quiet": {"levels": levels,
                                    "t2_to_sensor": {"slope": 1.0, "intercept": 0.0}}}}
    pred = ph.CpuPerformanceCeilingPredictor(params)  # lead 缺省 0
    gear_w_max = max(gear_w.values()) if gear_w else 12.58
    num = den = 0.0
    for d, hm, cm, meta in ctxs:
        if meta.get("kind", "npu_max") != "npu_max":
            continue  # lead 只用满速持续加热扫描 (见 docstring)
        npu_w, pc, _ = traj_ctx(d, hm, cm, meta, gear_w)
        t = d["uptime"]
        quiet = d["quiet"]
        # 预测初态用因果 ZOH 温度 (仅历史样本, 与 validate 同口径, 评审 P1)。
        quiet_c = d.get("quiet_zoh", quiet)
        skin_c = d.get("skin_zoh", d["skin"])
        cpuss_c = d.get("cpuss_max_zoh", d["cpuss_max"])
        N = len(t)
        for i in range(0, N - horizon, 5):
            # lead 只用满功率窗 (≥0.9×满功率, 旧标定口径): 低挡 T2 斜率小
            # 残差结构不同, 混入会拉漂 lead (实测 4.347→4.183 致 T1 h30 回归)。
            if not hm[i] or npu_w < 0.9 * gear_w_max:
                continue
            if not dyn_window_ok(meta, t[i], npu_w, gear_w_max):
                continue
            state = (float(cpuss_c[i]), float(skin_c[i]), float(quiet_c[i]))
            t2, _ = pred._t2_path(sch, state, pc, 0.5, npu_w,
                                  sch.theta, float(horizon), 1.0)
            # 与预测器同口径的因果后向差分 (第五轮 P1): 中心差分会
            # peek 未来且末端单侧差分随窗口变, lead 标定失配。
            sl = pred._causal_gradient(t2, 1.0)
            r = quiet[i + 1:i + k_fit + 1] - t2[1:k_fit + 1]
            num += float(sl[1:k_fit + 1] @ r)
            den += float(sl[1:k_fit + 1] @ sl[1:k_fit + 1])
    return round(num / den, 3) if den > 0 else 0.0


def fit_sensor_dyn(ctxs, levels, dp_path, gear_w, lead_s,
                   horizon=60, stride=5):
    """快节点传感器动力学标定 (仅训练轨迹 dyn 资格窗, 不泄漏测试集)。
    以实测 cap 为 oracle (解耦传感器/状态机因果环), 网格搜索
    slope_gain_per_pp 使多 horizon (5/15/30/60s) 温度 RMSE 相对 lead-only
    基线的比值均值最小 (均衡目标, 避免全窗最优牺牲短窗)。
    分功率上下文: T2 预测按各轨迹 npu_w/pc; 增益按 power_frac=npu_w/满功率
    缩放 (低挡 paced/长 on 交替参与拟合); 资格窗与预测器门控同口径
    (功率≥0.25×满功率, 交替 on 链≥45s 且窗口不跨 off)。
    lead_gate_cap=满速档; lead 沿用独立标定的 lead_s。dual_params 缺失返回 {}。"""
    if not os.path.exists(dp_path):
        return {}
    import perf_headroom as ph
    from scheduler import Scheduler
    with open(dp_path) as f:
        dp = json.load(f)
    sch = Scheduler(dp, 45.0, horizon=float(horizon))
    gear_w_max = max(gear_w.values()) if gear_w else 12.58
    params = {"levels": levels, "sensor": "quiet", "selected_model": "quiet",
              "mapping_points": [[30.0, 100.0], [60.0, 40.0]],
              "sensor_lead_s": lead_s,
              "models": {"quiet": {"levels": levels,
                                    "t2_to_sensor": {"slope": 1.0, "intercept": 0.0}}}}
    pred = ph.CpuPerformanceCeilingPredictor(params)
    # lead 门控参考档 = 满速轨迹初档 (非全局最高档: 低挡冷启动可能出现
    # 更高 OPP 档, 用全局 max 会削弱满速初档的 lead 门控致 T1 降档推迟)。
    ref_caps = [float(d["cap_pct"][hm][0]) for d, hm, cm, meta in ctxs
                if meta.get("kind", "npu_max") == "npu_max" and hm.any()]
    cap_ref = float(np.median(ref_caps)) if ref_caps else max(r["cap_pct"] for r in levels)
    wins = []
    for d, hm, cm, meta in ctxs:
        npu_w, pc, kind = traj_ctx(d, hm, cm, meta, gear_w)
        pf = npu_w / gear_w_max if gear_w_max > 0 else 1.0
        t = d["uptime"]
        quiet, cap = d["quiet"], d["cap_pct"]
        # 初态因果 ZOH (与 validate/lead 标定同口径, 评审 P1)。
        quiet_c = d.get("quiet_zoh", quiet)
        skin_c = d.get("skin_zoh", d["skin"])
        cpuss_c = d.get("cpuss_max_zoh", d["cpuss_max"])
        N = len(t)
        on_segs = ([(p["start"], p["end"]) for p in meta.get("phases", [])
                    if p["name"].startswith("on_")] if kind == "alternating" else None)
        for i in range(0, N - horizon, stride):
            if not hm[i] or not dyn_window_ok(meta, t[i], npu_w, gear_w_max):
                continue
            if on_segs is not None:
                # 窗口须完整落在单一 on 段内 (跨 off 的窗功率输入不恒定)。
                if not any(a <= t[i] and t[i + horizon] <= b for a, b in on_segs):
                    continue
            state = (float(cpuss_c[i]), float(skin_c[i]), float(quiet_c[i]))
            t2, _ = pred._t2_path(sch, state, pc, 0.5, npu_w,
                                  sch.theta, float(horizon), 1.0)
            wins.append((t2, cap[i:i + horizon + 1], quiet[i:i + horizon + 1], pf))
    if not wins:
        return {}
    hs = [5, 15, 30, horizon]
    base = {h: float(np.mean([np.mean((pred.sensor_from_t2(w[0])[:h + 1]
                                       - w[2][:h + 1]) ** 2) for w in wins]))
            for h in hs}
    best, best_score = {}, float("inf")
    for b in np.arange(0.006, 0.0161, 0.001):
        pred.dyn_gain, pred.dyn_gate_cap = float(b), cap_ref
        ratios = []
        for h in hs:
            e = float(np.mean([np.mean((pred._sensor_with_dyn(w[0], w[1], power_frac=w[3])[:h + 1]
                                        - w[2][:h + 1]) ** 2) for w in wins]))
            ratios.append(math.sqrt(e / base[h]) if base[h] > 0 else 1.0)
        score = float(np.mean(ratios))
        if score < best_score:
            best_score = score
            best = {"slope_gain_per_pp": round(float(b), 4),
                    "lead_gate_cap": round(cap_ref, 2),
                    "onset_s": 15.0, "ramp_s": 10.0,
                    "calibrated_npu_w": round(float(gear_w_max), 3),
                    "power_gate_frac": 0.25, "min_elapsed_s": 45.0}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", help="轨迹 perf_sweep_<stamp>.csv (可多条; 按名默认分组)")
    ap.add_argument("--train", nargs="*", default=[], help="显式训练轨迹 (标定只用这些)")
    ap.add_argument("--test", nargs="*", default=[], help="显式测试轨迹 (仅记录划分, 不参与标定)")
    ap.add_argument("--phases", nargs="*", help="对应 _phases.json (默认各训练 csv 同名)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "perf_headroom_params.json"))
    args = ap.parse_args()

    # 按完整轨迹划分: 显式 --train/--test 优先; 其余按轨迹名默认分组
    # (perf_traj_* = 独立测试, perf_sweep_* = 标定训练)。
    train_csv, test_csv = list(args.train), list(args.test)
    for c in args.csv:
        if c in train_csv or c in test_csv:
            continue
        if os.path.basename(c).startswith("perf_traj_"):
            test_csv.append(c)
        else:
            train_csv.append(c)
    if not train_csv:
        ap.error("无训练轨迹 (位置 csv 或 --train); perf_traj_* 默认归测试组")

    phases_paths = args.phases or [c.replace(".csv", "_phases.json") for c in train_csv]
    if len(phases_paths) != len(train_csv):
        ap.error("--phases 数量须与训练 csv 一致")

    trajs_raw, ctxs = [], []
    for csv_path, ph_path in zip(train_csv, phases_paths):
        with open(ph_path) as f:
            meta = json.load(f)
        phases = meta["phases"]
        d = load_sweep(csv_path)
        # 统一到均匀 1s 网格 (与 validate load_traj 同口径, 评审 P1 §四):
        # 采样实际间隔非严格 1s, 重采样后 i+horizon 即真实 h 秒;
        # cap/频率 ZOH (不产生假档位), 温度离线插值 + *_zoh 因果初态。
        d = resample_traj(d, min(p["start"] for p in phases),
                          max(p["end"] for p in phases))
        t = d["uptime"]
        if meta.get("kind") == "alternating":
            # 交替轨迹无 heat/cool 命名: on 段并集作 heat (阈值/映射标定),
            # 末段 cool 作 cool (退出阈值); off 段不参与 (功率非恒定)。
            hm = np.zeros(len(t), dtype=bool)
            for p in phases:
                if p["name"].startswith("on_"):
                    hm |= (t >= p["start"]) & (t <= p["end"])
            cool = next((p for p in phases if p["name"] == "cool"), None)
            cm = ((t >= cool["start"]) & (t <= cool["end"])) if cool else np.zeros(len(t), dtype=bool)
        else:
            heat = next(p for p in phases if p["name"] == "heat")
            cool = next(p for p in phases if p["name"] == "cool")
            hm = (t >= heat["start"]) & (t <= heat["end"])
            cm = (t >= cool["start"]) & (t <= cool["end"])
        trajs_raw.append((d, hm, cm))
        ctxs.append((d, hm, cm, meta))

    # 全局档位发现 (拼接所有训练轨迹 cap)
    all_cap = np.concatenate([d["cap_pct"] for d, _, _ in trajs_raw])
    levels = discover_levels(all_cap)
    trajs = [(d, assign_level(d["cap_pct"], levels), hm, cm) for d, hm, cm in trajs_raw]

    # 阈值/包络标定只用满速持续加热轨迹 (npu_max): 厂商降档进入温度受
    # 升温速率影响 (快扫与慢扫同档 entry 可差 2°C), 低挡冷启动慢扫轨迹
    # 参与中位数合并会拉漂 entry 破坏独立测试集事件匹配; 新标定轨迹
    # (paced/alternating/cpu_load) 只贡献 sensor lead/dyn 与档位发现。
    thr_trajs = [t for t, (d, hm, cm, meta) in zip(trajs, ctxs)
                 if meta.get("kind", "npu_max") == "npu_max"] or trajs
    models = {s: calibrate_sensor(thr_trajs, levels, s) for s in SENSORS}
    # 每模型独立 T2→sensor 映射 (predictor 按 selected_model 取用,
    # 不再共用全局映射); 全局 t2_to_sensor 保留作回退/兼容。
    for s in SENSORS:
        models[s]["t2_to_sensor"] = fit_t2_to_sensor(trajs_raw, s)
    sensor = provisional_select(models)
    sel = models[sensor]
    t2_to_sensor = models[sensor]["t2_to_sensor"]
    # quiet 超前校正: 仅训练轨迹 dyn 资格窗标定 (不泄漏测试集)。
    gear_w = {}
    gears_path = os.path.join(ROOT, "results", "pace_v3_gears_npu_gears.json")
    if os.path.exists(gears_path):
        with open(gears_path) as f:
            gear_w = {g["sleep_ms"]: g["equivalent_W"] for g in json.load(f)["gears"]}
    sensor_lead_s = fit_sensor_lead(
        ctxs, sel["levels"],
        os.path.join(ROOT, "results", "dual_params.json"), gear_w)
    # 快节点传感器动力学: 长窗饱和残差修正 (仅训练资格窗, oracle cap,
    # 分功率上下文: 低挡 paced/长 on 交替参与, 增益按功率比例缩放)。
    sensor_dyn = fit_sensor_dyn(
        ctxs, sel["levels"],
        os.path.join(ROOT, "results", "dual_params.json"), gear_w, sensor_lead_s)
    if sensor_dyn:
        models["quiet"]["sensor_dyn"] = sensor_dyn

    n_heat = int(sum(hm.sum() for _, hm, _ in trajs_raw))
    n_cool = int(sum(cm.sum() for _, _, cm in trajs_raw))
    params = {
        "sensor": sensor,
        "selected_model": sensor,
        "levels": sel["levels"],
        "mapping_points": sel["mapping_points"],
        "models": models,
        "t2_to_sensor": t2_to_sensor,
        "sensor_lead_s": sensor_lead_s,
        "sensor_scores": {s: models[s]["scores"] for s in SENSORS},
        "selection_evidence": {
            "method": "provisional_heat_staircase",
            "note": "无迟滞门槛; 最终 sensor/model 由 validate_perf_models.py 在独立测试轨迹上按预测能力决定 (并写回 selected_model/selection_evidence)",
            "provisional_sensor": sensor,
        },
        "split": {"train": [os.path.basename(c) for c in train_csv],
                  "test": [os.path.basename(c) for c in test_csv]},
        "aggregate_weights": {"cpu0": 0.15, "cpu4": 0.35, "cpu7": 0.50},
        "cpu7_hw_khz": int(trajs_raw[0][0]["cpu7_hw"][0]),
        "cpu4_norm": trajs_raw[0][0]["cpu4_norm"],
        "source_csv": [os.path.basename(c) for c in train_csv],
        "n_heat": n_heat, "n_cool": n_cool,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"[fit_perf] provisional sensor={sensor} (最终由独立验证决定) "
          f"sensor_lead_s={sensor_lead_s}s sensor_dyn={sensor_dyn or '无'}", flush=True)
    print(f"[fit_perf] split: train={params['split']['train']} test={params['split']['test']}",
          flush=True)
    for s in SENSORS:
        sc = models[s]["scores"]
        print(f"  {s:10s} heat_acc={sc['heat_acc']:.3f} rmse={sc['heat_rmse_pp']:.2f}pp "
              f"hyst={sc['mean_hysteresis_C']:.2f}°C corr={sc['corr']:.3f}", flush=True)
    print(f"[fit_perf] {sensor} levels (cap% / entry / exit / hyst):", flush=True)
    for r in sel["levels"]:
        print(f"  {r['cap_pct']:6.2f}%  entry={r.get('entry_C')}  exit={r.get('exit_C')}  "
              f"hyst={r.get('hysteresis_C')}", flush=True)
    print(f"[fit_perf] DONE → {args.out}", flush=True)


if __name__ == "__main__":
    main()