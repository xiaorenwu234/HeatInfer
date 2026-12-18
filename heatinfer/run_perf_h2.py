#!/usr/bin/env python3
"""h2 冻结独立真机采集编排 (最终攻关计划 Phase 5.2)。

前提: 模型/参数/风险阈值/评价脚本全部冻结后采集 (本脚本不拟合任何
参数, 只采集; 评价走 eval_c2.py --split heldout --freeze)。
d2 判定: h1+v2 10 轨迹 + hist23 25 trials + rank_r1 9 trials 已覆盖
低挡/临界/暂停条件, 且 h2 实验 B 本身即独立临界初态动作试验 →
跳过 d2 (计划: "如果已有足够原始轨迹, 直接跳过 d2")。

实验 A 完整轨迹泛化 (7 条, --stamp h2 → perf_traj_*_h2 被 heldout glob 拾取):
  T1/T2_10/T2_20/T2_40/T3/T4/T5 (T5 多挡位切换 0→10→20→40→20→10→0, 每段60s)。
实验 B 临界初态动作选择 (45 trials, perf_h2rank_* 前缀隔离开发集):
  40.2/40.7/40.9°C × {5,10,20,40,-1} × 3 轮; act 60s + 停载观察 15s
  (cool 段前 15s); 每轮挡位顺序随机化 (seed 记录); 初态匹配 ±0.1-0.15°C
  由 settle_to_start 控制, 实际未达标试验 meta 审计单列。
实验 C 前台负载变化 (6 trials, perf_h2cpu_*):
  CPU 满载前台 (cpus 4-7) + {10ms,20ms,暂停} × 2 轮, t_start 40.9°C;
  act+observe 段前台负载持续 (fg_load 标记), 验证前台自身降频风险
  与后台增量风险的区分。

补采规则 (预注册): 执行失败 (安全停载/设备异常) 的 trial 按原参数补采
一次; 不根据模型预测好坏选择性删除数据。
用法: python3 run_perf_h2.py --dry-run          # 打印采集计划, 不触设备
      python3 run_perf_h2.py --only A           # 只跑实验 A
      python3 run_perf_h2.py                    # A→B→C 全量 (~6-8h 设备)
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import device
import perf_sweep_common as psc
from run_perf_trajectories import (start_npu_max, stop_heat_obj, guarded_wait,
                                   heat_to_target, cool_to_target)
from run_perf_ranking import run_action, settle_to_start

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
REMOTE = "/data/local/tmp"
B_TEMPS = (40.2, 40.7, 40.9)
B_GEARS = (5, 10, 20, 40, -1)
C_GEARS = (10, 20, -1)
ACT_S = 60
OBSERVE_S = 15
A_ORDER = ["T1", "T2_10", "T2_20", "T2_40", "T3", "T4", "T5"]


def run_cpu_trial(round_i, gear, args, limits, stamp):
    """实验 C: CPU 前台负载 + 推理动作 (act+observe 段负载持续)。"""
    name = f"C{round_i}_g{gear}"
    tag = f"perf_h2cpu_{name}_{stamp}"
    remote_csv = f"{REMOTE}/heatinfer_{tag}.csv"
    print(f"\n[h2c] === {name} (gear={gear}ms + CPU 前台) ===", flush=True)
    device.keep_awake()
    pre_cool = cool_to_target(limits, args.baseline, args.cool_timeout,
                              name="pre_cool")
    proc = psc.start_probe(remote_csv, interval=1)
    phases = [pre_cool]
    heat_obj = act_obj = None
    load_proc = None
    act_start_temps = None
    try:
        ph, heat_obj = heat_to_target(lambda: start_npu_max(args.heat_timeout + 30),
                                      limits, args.t_start_c - args.heat_margin,
                                      args.heat_timeout)
        phases.append(ph)
        stop_heat_obj(heat_obj); heat_obj = None
        t_settle0 = device.device_uptime()
        settle_to_start(limits, args.t_start_c)
        phases.append({"name": "settle", "start": t_settle0,
                       "end": device.device_uptime()})
        act_start_temps = psc.read_temps()
        print(f"    act 起始 T={act_start_temps['quiet']:.2f}°C "
              f"(目标 {args.t_start_c}°C)", flush=True)
        device.push_scripts()
        load_proc = device.start_load(args.cpus)
        ph, act_obj = run_action(gear, ACT_S, limits, f"h2c_{name}_{stamp}")
        ph["fg_load"] = True
        phases.append(ph)
        if act_obj is not None:
            ex = stop_heat_obj(act_obj); act_obj = None
            if ex is not None:
                ph["execution"] = ex
        t_obs = device.device_uptime()
        guarded_wait(OBSERVE_S, limits)  # 停载观察, 前台负载持续
        phases.append({"name": "observe", "start": t_obs,
                       "end": device.device_uptime(), "fg_load": True})
        psc.stop_load(); load_proc = None
        phases.append(cool_to_target(limits, args.baseline, args.cool_timeout))
    except RuntimeError as e:
        print(f"  [h2c] {name} 安全停载: {e}", flush=True)
        psc.stop_inference()
        psc.stop_load()
        if phases:
            phases[-1]["end"] = device.device_uptime()
        raise
    finally:
        if heat_obj is not None:
            stop_heat_obj(heat_obj)
        if act_obj is not None:
            stop_heat_obj(act_obj)
        if load_proc is not None:
            psc.stop_load()
        psc.cleanup(proc)
        os.makedirs(DATA, exist_ok=True)
        local_csv = os.path.join(DATA, f"{tag}.csv")
        device.read_file(remote_csv, local_csv)
        meta = {"tag": tag, "name": name, "kind": "cpu_paced",
                "params": {"sleep_ms": gear, "round": round_i,
                           "act_s": ACT_S, "observe_s": OBSERVE_S,
                           "cpus": args.cpus},
                "t_start_target_C": args.t_start_c,
                "act_start_temp_C": (round(act_start_temps["quiet"], 3)
                                     if act_start_temps else None),
                "act_start_temps": ({k: round(float(v), 3)
                                     for k, v in act_start_temps.items()}
                                    if act_start_temps else None),
                "baseline_target_C": args.baseline,
                "baseline_reached": pre_cool["reached"],
                "phases": phases}
        with open(os.path.join(DATA, f"{tag}_phases.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"  [h2c] {name} DONE → {local_csv}", flush=True)
    return meta


def run_sub(cmd, dry):
    print(f"[h2] >>> {' '.join(cmd)}", flush=True)
    if dry:
        return 0
    r = subprocess.run(cmd, cwd=HERE)
    print(f"[h2] <<< exit={r.returncode}", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=["A", "B", "C"],
                    default=["A", "B", "C"])
    ap.add_argument("--seed", type=int, default=20261218,
                    help="B/C 动作顺序随机化种子 (逐温度偏移, 记录于协议)")
    ap.add_argument("--t-start-c", type=float, default=40.9)
    ap.add_argument("--heat-margin", type=float, default=0.2)
    ap.add_argument("--baseline", type=float, default=40.0)
    ap.add_argument("--heat-timeout", type=int, default=300)
    ap.add_argument("--cool-timeout", type=int, default=600)
    ap.add_argument("--cpus", nargs="*", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    protocol = {
        "experiment": "h2 frozen held-out collection (C2 Phase 5.2)",
        "preregistered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "freeze_precondition": "模型/参数/阈值/评价脚本已冻结; 本脚本只采集",
        "d2_skipped_reason": "h1+v2+hist23+rank_r1 已覆盖低挡/临界/暂停; "
                             "h2-B 即独立临界初态动作试验",
        "A": {"trajectories": A_ORDER, "stamp": "h2",
              "T5_sequence": [0, 10, 20, 40, 20, 10, 0], "T5_seg_s": 60},
        "B": {"temps_C": list(B_TEMPS), "gears": list(B_GEARS), "rounds": 3,
              "act_s": ACT_S, "observe_s": OBSERVE_S, "prefix": "perf_h2rank",
              "match_tol_C": [0.1, 0.15],
              "seeds": {str(t): args.seed + i
                        for i, t in enumerate(B_TEMPS)}},
        "C": {"gears": list(C_GEARS), "rounds": 2, "t_start_C": args.t_start_c,
              "cpus": args.cpus, "act_s": ACT_S, "observe_s": OBSERVE_S,
              "prefix": "perf_h2cpu", "seed": args.seed + 100},
        "retry_rule": "执行失败 trial 按原参数补采一次; 禁按模型预测好坏删数据",
        "n_trials_planned": {"A": len(A_ORDER), "B": 45, "C": 6},
    }
    print(json.dumps(protocol, ensure_ascii=False, indent=1), flush=True)
    if args.dry_run:
        print("[h2] dry-run 结束 (未触设备)", flush=True)
        return
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "perf_h2_protocol.json"), "w") as f:
        json.dump(protocol, f, ensure_ascii=False, indent=2)

    py = sys.executable
    if "A" in args.only:
        run_sub([py, os.path.join(HERE, "run_perf_trajectories.py"),
                 "--only", *A_ORDER, "--stamp", "h2"], args.dry_run)
    if "B" in args.only:
        for i, t in enumerate(B_TEMPS):
            stamp = f"h2b{str(t).replace('.', '')}"
            run_sub([py, os.path.join(HERE, "run_perf_ranking.py"),
                     "--gears", *[str(g) for g in B_GEARS],
                     "--rounds", "3", "--t-start", str(t),
                     "--act-s", str(ACT_S), "--prefix", "perf_h2rank",
                     "--seed", str(args.seed + i), "--stamp", stamp,
                     "--baseline", str(args.baseline),
                     "--heat-margin", str(args.heat_margin),
                     "--heat-timeout", str(args.heat_timeout),
                     "--cool-timeout", str(args.cool_timeout)], args.dry_run)
    if "C" in args.only:
        rng = random.Random(args.seed + 100)
        limits = {"quiet": args.t_start_c + 4.0}
        device.keep_awake()
        manifest = {"stamp": "h2c", "gears": list(C_GEARS), "rounds": 2,
                    "seed": args.seed + 100, "t_start_target_C": args.t_start_c,
                    "plan": [], "trials": []}
        try:
            for r in range(2):
                order = list(C_GEARS)
                rng.shuffle(order)
                manifest["plan"].append({"round": r, "order": order})
                for gear in order:
                    try:
                        meta = run_cpu_trial(r, gear, args, limits, "h2c")
                        manifest["trials"].append(meta)
                    except Exception as e:
                        print(f"[h2c] C{r}_g{gear} 失败 (跳过): {e}", flush=True)
                        psc.stop_inference()
                        psc.stop_load()
        finally:
            psc.stop_inference()
            psc.stop_load()
            with open(os.path.join(DATA, "perf_h2cpu_h2c_manifest.json"), "w") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("[h2] 采集完成; 评价: python3 eval_c2.py --split heldout --freeze",
          flush=True)


if __name__ == "__main__":
    main()