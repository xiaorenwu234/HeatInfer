#!/usr/bin/env python3
"""标定 "温度→性能上限" 映射与厂商温控迟滞阈值。

输入: run_perf_sweep.py 产出的 perf_sweep_<stamp>.csv + _phases.json
  列: uptime,quiet,skin,cpuss_max,cpu0_cap,cpu4_cap,cpu7_cap,cpu7_cur,cpu7_hw
  温度毫摄氏度, 频率 KHz; phases 含 heat/cool 边界 uptime。

方法:
  1. cpu7 cap_pct = cpu7_cap/cpu7_hw, 聚类成离散限频档 (OPP)。
  2. 传感器选择: 对 quiet/skin/cpuss_max, 计算各档切换温度的锐利度
     (同档切换温度方差越小越锐利), 选最锐利者作映射输入。
  3. 迟滞: heat 段首次降到某档的温度=entry_C; cool 段回升离开某档=exit_C;
     迟滞带宽 = entry_C - exit_C (正値证实迟滞)。
  4. 映射点: heat 包络 (sensor_T, cap_pct) 供分段线性插值。

输出: results/perf_headroom_params.json
"""
import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENSORS = ["quiet", "skin", "cpuss_max"]


def load_sweep(csv_path):
    raw = np.genfromtxt(csv_path, delimiter=",", names=True)
    d = {k: raw[k] for k in raw.dtype.names}
    for s in SENSORS:
        d[s] = d[s] / 1000.0  # 毫摄氏度 → °C
    d["cap_pct"] = d["cpu7_cap"] / d["cpu7_hw"] * 100.0
    d["cpu4_pct"] = d["cpu4_cap"] / d["cpu7_hw"] * 100.0  # 相对 prime 硬件上限归一
    return d


def discover_levels(cap_pct, tol=0.5):
    """把 cap_pct 聚类成离散档, 返回降序排列的档中心列表。"""
    vals = np.sort(np.unique(np.round(cap_pct, 1)))[::-1]
    centers = []
    for v in vals:
        if not centers or abs(v - centers[-1]) > tol:
            centers.append(float(v))
    # 合并相近档: 取每簇均值
    merged = []
    for c in centers:
        members = cap_pct[np.abs(cap_pct - c) <= tol]
        merged.append(float(np.mean(members)))
    # 去重并降序
    merged = sorted(set(round(m, 2) for m in merged), reverse=True)
    return merged


def assign_level(cap_pct, levels):
    """每个采样点归属最近的档索引。"""
    lv = np.array(levels)
    return np.argmin(np.abs(cap_pct[:, None] - lv[None, :]), axis=1)


def extract_thresholds(d, lvl_idx, heat_mask, cool_mask, levels, sensor):
    """从真实切换点提取每档 entry/exit 阈值。
    entry_C[k]: heat 段 cap 首次降入档 k 的温度 (升温进入阈值)。
    exit_C[k]: cool 段 cap 确实回升离开档 k (跳到更优档) 瞬间的温度;
               若冷却结束仍停留在档 k (未离开) 则 exit=None, 避免把
               数据末端温度误当退出阈值而产生负迟滞。"""
    T = d[sensor]
    hi = np.where(heat_mask)[0]
    ci = np.where(cool_mask)[0]
    entry = {k: None for k in range(len(levels))}
    exit_ = {k: None for k in range(len(levels))}
    # heat 降档切换: idx 增大
    for a, b in zip(hi[:-1], hi[1:]):
        if lvl_idx[b] > lvl_idx[a]:
            k = int(lvl_idx[b])
            if entry[k] is None:
                entry[k] = float(T[b])
    # cool 回升切换: idx 减小, 离开档 k
    for a, b in zip(ci[:-1], ci[1:]):
        if lvl_idx[b] < lvl_idx[a]:
            k = int(lvl_idx[a])
            exit_[k] = float(T[a])  # 离开前最后一拍温度
    return entry, exit_


def heat_staircase_score(T, lvl_idx, heat_mask, levels, entry):
    """加热段阶梯映射锐利度: 用 entry 阈值按温度预测档位, 返回分类准确率
    与 cap 占比 RMSE。准确率越高表示该传感器越能锐利决定限频档。"""
    caps = np.array([r for r in levels])
    # 阈值表: 档 k (k>=1) 的 entry; 按温度升序构造阶梯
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
    acc = float(np.mean(pred == hm_idx))
    rmse = float(np.sqrt(np.mean((caps[pred] - caps[hm_idx]) ** 2)))
    return acc, rmse


def select_sensor(d, lvl_idx, heat_mask, cool_mask, levels):
    """选最能预测 cap 切换的传感器: 先要求显著正迟滞 (证实厂商迟滞存在),
    再在合格者中选加热段阶梯映射最锐利 (准确率最高 / RMSE 最低) 者。
    quiet 是慢板温传感器, 迟滞近零, 会被正迟滞门槛排除;
    cpuss 迟滞大但受瞬时负载噪声影响, 阶梯锐利度通常不及 skin。"""
    scores, qualified = {}, []
    for s in SENSORS:
        entry, exit_ = extract_thresholds(d, lvl_idx, heat_mask, cool_mask, levels, s)
        hysts = [entry[k] - exit_[k] for k in range(1, len(levels))
                 if entry[k] is not None and exit_[k] is not None]
        mean_hyst = float(np.mean(hysts)) if hysts else 0.0
        acc, rmse = heat_staircase_score(d[s], lvl_idx, heat_mask, levels, entry)
        corr = float(np.corrcoef(d[s][heat_mask], d["cap_pct"][heat_mask])[0, 1])
        scores[s] = {"mean_hysteresis_C": round(mean_hyst, 3),
                     "heat_acc": round(acc, 4), "heat_rmse_pp": round(rmse, 3),
                     "corr": round(corr, 4)}
        if mean_hyst >= 0.5:  # 显著正迟滞门槛
            qualified.append((s, acc, rmse, mean_hyst))
    if qualified:
        # 准确率降序, RMSE 升序
        qualified.sort(key=lambda r: (-r[1], r[2]))
        best = qualified[0][0]
    else:
        # 无合格者: 退回加热段最锐利
        best = max(SENSORS, key=lambda s: (scores[s]["heat_acc"], -scores[s]["heat_rmse_pp"]))
    return best, scores


def fit_thresholds(d, lvl_idx, heat_mask, cool_mask, levels, sensor):
    """每档 entry_C (heat 首次降入) / exit_C (cool 确实回升离开)。"""
    entry, exit_ = extract_thresholds(d, lvl_idx, heat_mask, cool_mask, levels, sensor)
    out = []
    for k, cap in enumerate(levels):
        rec = {"cap_pct": round(cap, 2),
               "freq_khz": int(round(cap / 100.0 * d["cpu7_hw"][0]))}
        rec["entry_C"] = round(entry[k], 2) if entry[k] is not None else None
        rec["exit_C"] = round(exit_[k], 2) if exit_[k] is not None else None
        if rec["entry_C"] is not None and rec["exit_C"] is not None:
            rec["hysteresis_C"] = round(rec["entry_C"] - rec["exit_C"], 2)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="perf_sweep_<stamp>.csv")
    ap.add_argument("--phases", help="对应 _phases.json (默认同名)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "perf_headroom_params.json"))
    args = ap.parse_args()

    phases_path = args.phases or args.csv.replace(".csv", "_phases.json")
    with open(phases_path) as f:
        phases = json.load(f)["phases"]
    heat = next(p for p in phases if p["name"] == "heat")
    cool = next(p for p in phases if p["name"] == "cool")

    d = load_sweep(args.csv)
    t = d["uptime"]
    heat_mask = (t >= heat["start"]) & (t <= heat["end"])
    cool_mask = (t >= cool["start"]) & (t <= cool["end"])

    levels = discover_levels(d["cap_pct"])
    lvl_idx = assign_level(d["cap_pct"], levels)
    sensor, scores = select_sensor(d, lvl_idx, heat_mask, cool_mask, levels)
    thresholds = fit_thresholds(d, lvl_idx, heat_mask, cool_mask, levels, sensor)

    # heat 包络映射点: 按 sensor 温度排序的 (T, cap) 用于分段线性
    hs = np.argsort(d[sensor][heat_mask])
    map_T = d[sensor][heat_mask][hs]
    map_cap = d["cap_pct"][heat_mask][hs]
    # 单调化: cap 随 T 升而非增, 取累积最小
    map_cap = np.minimum.accumulate(map_cap)
    mapping_points = [[round(float(a), 2), round(float(b), 2)]
                      for a, b in zip(map_T[::5], map_cap[::5])]

    # T2(quiet) → 选定传感器 的线性标定: 供 PerformanceLossEstimator 把 RC
    # 预测的 quiet 轨迹映射到限频驱动传感器。sensor==quiet 时为恒等。
    if sensor == "quiet":
        t2_to_sensor = {"slope": 1.0, "intercept": 0.0}
    else:
        slope, intercept = np.polyfit(d["quiet"], d[sensor], 1)
        t2_to_sensor = {"slope": round(float(slope), 4),
                        "intercept": round(float(intercept), 4)}

    params = {
        "sensor": sensor,
        "sensor_scores": scores,
        "t2_to_sensor": t2_to_sensor,
        "levels": thresholds,
        "mapping_points": mapping_points,
        "aggregate_weights": {"cpu0": 0.15, "cpu4": 0.35, "cpu7": 0.50},
        "cpu7_hw_khz": int(d["cpu7_hw"][0]),
        "source_csv": os.path.basename(args.csv),
        "n_heat": int(heat_mask.sum()), "n_cool": int(cool_mask.sum()),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"[fit_perf] sensor={sensor} scores={scores}", flush=True)
    print(f"[fit_perf] levels (cap% / entry / exit / hysteresis):", flush=True)
    for r in thresholds:
        print(f"  {r['cap_pct']:6.2f}%  entry={r.get('entry_C')}  "
              f"exit={r.get('exit_C')}  hyst={r.get('hysteresis_C')}", flush=True)
    print(f"[fit_perf] DONE → {args.out}", flush=True)


if __name__ == "__main__":
    main()