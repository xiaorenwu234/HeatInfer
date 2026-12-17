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
    # cpu4 归一化: 优先用 cpu4 自身硬件上限; 旧 CSV 缺列时回退 prime 上限并标注。
    if "cpu4_hw" in d:
        d["cpu4_pct"] = d["cpu4_cap"] / d["cpu4_hw"] * 100.0
        d["cpu4_norm"] = "cpu4_hw"
    else:
        d["cpu4_pct"] = d["cpu4_cap"] / d["cpu7_hw"] * 100.0
        d["cpu4_norm"] = "cpu7_hw_fallback"
    return d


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

    trajs_raw = []
    for csv_path, ph_path in zip(train_csv, phases_paths):
        with open(ph_path) as f:
            phases = json.load(f)["phases"]
        heat = next(p for p in phases if p["name"] == "heat")
        cool = next(p for p in phases if p["name"] == "cool")
        d = load_sweep(csv_path)
        t = d["uptime"]
        hm = (t >= heat["start"]) & (t <= heat["end"])
        cm = (t >= cool["start"]) & (t <= cool["end"])
        trajs_raw.append((d, hm, cm))

    # 全局档位发现 (拼接所有训练轨迹 cap)
    all_cap = np.concatenate([d["cap_pct"] for d, _, _ in trajs_raw])
    levels = discover_levels(all_cap)
    trajs = [(d, assign_level(d["cap_pct"], levels), hm, cm) for d, hm, cm in trajs_raw]

    models = {s: calibrate_sensor(trajs, levels, s) for s in SENSORS}
    sensor = provisional_select(models)
    sel = models[sensor]

    if sensor == "quiet":
        t2_to_sensor = {"slope": 1.0, "intercept": 0.0}
    else:
        d0 = trajs_raw[0][0]
        slope, intercept = np.polyfit(d0["quiet"], d0[sensor], 1)
        t2_to_sensor = {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4)}
        # 静态 quiet→sensor 线性映射已降级为可选; 若需 skin, 记录升温/降温
        # 分段映射残差诊断 (动态映射 f(T_quiet,T_skin,dT/dt,P) 列为后续可选)。
        pred = slope * d0["quiet"] + intercept
        for tag, m in (("heat", trajs_raw[0][1]), ("cool", trajs_raw[0][2])):
            if m.sum() > 2:
                t2_to_sensor[f"{tag}_rmse_C"] = round(
                    float(np.sqrt(np.mean((pred[m] - d0[sensor][m]) ** 2))), 3)

    n_heat = int(sum(hm.sum() for _, hm, _ in trajs_raw))
    n_cool = int(sum(cm.sum() for _, _, cm in trajs_raw))
    params = {
        "sensor": sensor,
        "selected_model": sensor,
        "levels": sel["levels"],
        "mapping_points": sel["mapping_points"],
        "models": models,
        "t2_to_sensor": t2_to_sensor,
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

    print(f"[fit_perf] provisional sensor={sensor} (最终由独立验证决定)", flush=True)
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