#!/usr/bin/env python3
"""第六轮评审 §八 事件预测分类报告 (离线, 不触设备)。

整体平均 F1 掩盖关键动作失效: T2_10/T2_40 低挡位各 horizon 零匹配,
而 C3 能效调度主要工作在低挡位附近。按场景类型分别报告事件匹配:
  满速推理 (T1 npu_max) / 低功率持续推理 (T2_10/T2_40 paced) /
  动作切换 (T3 alternating) / 非推理前台负载 (T4 cpu_load)。
h1 (多轮查看, 开发) 与 v2 (held-out) 分离; 低挡位零匹配显式告警。
输出: results/perf_r6_event_classification.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "heatinfer"))
import perf_headroom as ph  # noqa: E402
import validate_perf_models as vpm  # noqa: E402
from scheduler import Scheduler  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
HORIZONS = vpm.HORIZONS

CATEGORY = {"T1": "full_speed_inference",
            "T2_10": "low_power_sustained", "T2_40": "low_power_sustained",
            "T3": "action_switching", "T4": "foreground_cpu_load"}


def main():
    base = ph.load_params(os.path.join(RES, "perf_headroom_params.json"))
    dp = json.load(open(os.path.join(RES, "dual_params.json")))
    sch = Scheduler(dp, 45.0, horizon=float(max(HORIZONS)))
    predictor = ph.CpuPerformanceCeilingPredictor(base)
    gw = {g["sleep_ms"]: float(g["equivalent_W"])
          for g in json.load(open(os.path.join(RES, "pace_v3_gears_npu_gears.json")))["gears"]}

    out = {"experiment": "r6 event prediction classification",
           "horizons_s": HORIZONS, "by_batch": {}}
    for batch, pattern in (("h1", "perf_traj_*_h1_phases.json"),
                           ("v2", "perf_traj_*_v2_phases.json")):
        trajs = vpm.discover_test_trajs(os.path.join(DATA, pattern))
        cats = {}
        for csv_path, ph_path in trajs:
            d, mask, meta = vpm.load_traj(csv_path, ph_path)
            mc = d["cap_pct"][mask]
            rb, _ = vpm.eval_model_b(predictor, sch, d, mask, mc,
                                     predictor.levels, meta, gw)
            name = meta.get("name", os.path.basename(csv_path))
            cat = CATEGORY.get(name, "other")
            ev = rb["throttle_event_by_horizon"]
            entry = cats.setdefault(cat, {"trajectories": [], "by_horizon": {}})
            entry["trajectories"].append(name)
            for h in HORIZONS:
                e = ev[str(h)]
                bh = entry["by_horizon"].setdefault(
                    str(h), {"n_pred": 0, "n_meas": 0, "n_matched": 0})
                bh["n_pred"] += e["n_pred"]
                bh["n_meas"] += e["n_meas"]
                bh["n_matched"] += e["n_matched"]
        # 汇总 micro P/R/F1 + 低挡位告警。
        for cat, entry in cats.items():
            for h, bh in entry["by_horizon"].items():
                p = bh["n_matched"] / bh["n_pred"] if bh["n_pred"] else (
                    1.0 if bh["n_meas"] == 0 else 0.0)
                r = bh["n_matched"] / bh["n_meas"] if bh["n_meas"] else (
                    1.0 if bh["n_pred"] == 0 else 0.0)
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                bh.update({"precision": round(p, 4), "recall": round(r, 4),
                           "f1": round(f1, 4)})
            entry["low_gear_zero_match_alert"] = (
                cat == "low_power_sustained"
                and all(bh["n_matched"] == 0 and bh["n_meas"] > 0
                        for bh in entry["by_horizon"].values()))
        out["by_batch"][batch] = cats
        print(f"\n[r6-class] === {batch} ===", flush=True)
        for cat, entry in sorted(cats.items()):
            f1s = {h: bh["f1"] for h, bh in entry["by_horizon"].items()}
            mm = {h: f"{bh['n_matched']}/{bh['n_meas']}"
                  for h, bh in entry["by_horizon"].items()}
            alert = " [低挡位零匹配告警]" if entry["low_gear_zero_match_alert"] else ""
            print(f"  {cat:24s} {entry['trajectories']} F1={f1s} "
                  f"matched={mm}{alert}", flush=True)
    out["note"] = ("整体平均 F1 掩盖低挡位失效; C3 能效调度主要在低挡位附近, "
                   "低功率持续推理事件预测须单独列为 C2 核心验收; "
                   "h1 已多轮查看 (开发), v2 held-out; 最终论文需全新 h2 批次。")
    op = os.path.join(RES, "perf_r6_event_classification.json")
    with open(op, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[r6-class] DONE → {op}", flush=True)


if __name__ == "__main__":
    main()