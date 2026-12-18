#!/usr/bin/env python3
"""阈值附近多挡位动作排序实验 (第四轮评审 §6.3 / P1)。

回应评审: T3 交替轨迹只有 1 个有效动作对 (MAX vs 暂停), 无法回答
"当前温度 40.8°C 时选 5ms/10ms/20ms 哪个挡位"。本脚本采集匹配初始
热状态、随机化动作顺序、多挡位重复的对照试验:

  每 trial: pre_cool 到统一基线 → npu_max 加热到 T_start (阈值附近,
  默认 40.9°C, 略低于 51.74 档 entry) → 候选挡位动作 act_s 秒 → 冷却。
  挡位顺序每轮随机化 (seed 记录于 manifest), 重复 rounds 轮。

输出: data/perf_rank_R<round>_g<gear>_<stamp>.csv + _phases.json
  kind="ranking"; phases 含 pre_cool/heat/act_<gear>/cool;
  meta 记录 act 起始温度/传感器 (初态匹配判据) 与目标 T_start。
  perf_rank_* 不被 validate 默认 perf_traj_* glob 拾取, 排序评估单独读。

安全: 复用 perf_sweep_common 守卫与 run_perf_trajectories 的加热/冷却
助手; 异常上抛停载 (评审 §9.2 纪律)。
用法: python3 run_perf_ranking.py --dry-run
      python3 run_perf_ranking.py --gears 5 10 20 --rounds 3
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import device
import perf_sweep_common as psc
from scheduler import PacedQnn
from run_perf_trajectories import (start_npu_max, stop_heat_obj, guarded_wait,
                                   heat_to_target, cool_to_target)

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
REMOTE = "/data/local/tmp"


def run_action(gear, act_s, limits, tag):
    """执行候选动作 act_s 秒: -1=暂停, 0=MAX, >0=paced sleep_ms。
    返回 (phase_dict, obj_to_stop)。"""
    t0 = device.device_uptime()
    obj = None
    if gear == -1:
        guarded_wait(act_s, limits)
    elif gear == 0:
        obj = start_npu_max(act_s + 15)
        guarded_wait(act_s, limits)
    else:
        pq = PacedQnn(device, tag)
        pq.start(act_s + 30, gear)
        obj = pq
        while device.device_uptime() - t0 < act_s:
            pq.publish(gear)  # 续租 (12s 租约)
            psc.safety_guard(psc.read_temps(), limits)
            time.sleep(3)
    return {"name": f"act_{gear}", "start": t0, "end": device.device_uptime()}, obj


def settle_to_start(limits, t_start, timeout_s=300):
    """停载后等待热惯性峰值过去, 回落并稳定在 t_start (初态匹配控制)。

    npu_max 停载后 NPU 余热仍向板传导, quiet 会继续上冲 (实测 ~0.3°C);
    若直接以加热达标时刻作 act 初态, 各 trial 实际起始温度不一致且可能
    已越过降档 entry (评审 §6.3 匹配初态要求)。本段:
      1) 等斜率转负 (峰值已过), 期间持续安全守卫;
      2) 回落到 t_start 即返回 (各 trial 统一精确初态);
      3) 若峰值低于 t_start, 温度稳定 (|斜率|<=0.01°C/s) 后接受实际值。
    超时不抛异常, 返回实际温度供 meta 审计 (配对按实测初态判据)。"""
    t0 = time.time()
    prev = psc.quiet_temp()
    peaked = False
    while time.time() - t0 < timeout_s:
        time.sleep(3)
        temps = psc.read_temps()
        psc.safety_guard(temps, limits)
        cur = temps["quiet"]
        slope = (cur - prev) / 3.0
        prev = cur
        if cur <= t_start:
            print(f"    settle 回落达标 {cur:.2f}°C", flush=True)
            return cur
        if slope < 0:
            peaked = True
        if peaked and abs(slope) <= 0.01 and cur < t_start + 0.15:
            print(f"    settle 稳定接受 {cur:.2f}°C (峰值低于目标)", flush=True)
            return cur
    cur = psc.quiet_temp()
    print(f"    settle 超时 {cur:.2f}°C (目标 {t_start}°C)", flush=True)
    return cur


def run_trial(round_i, gear, args, limits, stamp):
    name = f"R{round_i}_g{gear}"
    tag = f"{args.prefix}_{name}_{stamp}"
    remote_csv = f"{REMOTE}/heatinfer_{tag}.csv"
    print(f"\n[rank] === {name} (gear={gear}ms) ===", flush=True)
    device.keep_awake()
    pre_cool = cool_to_target(limits, args.baseline, args.cool_timeout,
                              name="pre_cool")
    proc = psc.start_probe(remote_csv, interval=1)
    phases = [pre_cool]
    heat_obj = act_obj = None
    act_start_temps = None
    try:
        # 匹配初态: 统一用 npu_max 加热到 T_start-heat_margin (补偿停载
        # 余热过冲), 停载后 settle 回落并稳定在 T_start —— 各 trial 从
        # 同一精确温度起跑; 实际 act 起始温度记入 meta 供配对审计。
        ph, heat_obj = heat_to_target(lambda: start_npu_max(args.heat_timeout + 30),
                                      limits, args.t_start - args.heat_margin,
                                      args.heat_timeout)
        phases.append(ph)
        stop_heat_obj(heat_obj); heat_obj = None
        t_settle0 = device.device_uptime()
        settle_to_start(limits, args.t_start)
        phases.append({"name": "settle", "start": t_settle0,
                       "end": device.device_uptime()})
        act_start_temps = psc.read_temps()
        print(f"    act 起始 T={act_start_temps['quiet']:.2f}°C "
              f"(目标 {args.t_start}°C)", flush=True)
        ph, act_obj = run_action(gear, args.act_s, limits, f"rank_{name}_{stamp}")
        phases.append(ph)
        if act_obj is not None:
            ex = stop_heat_obj(act_obj); act_obj = None
            if ex is not None:
                ph["execution"] = ex  # 实际 tokens/租约/退出审计 (评审 §9.1)
        phases.append(cool_to_target(limits, args.baseline, args.cool_timeout))
    except RuntimeError as e:
        print(f"  [rank] {name} 安全停载: {e}", flush=True)
        psc.stop_inference()
        if phases:
            phases[-1]["end"] = device.device_uptime()
        raise
    finally:
        if heat_obj is not None:
            stop_heat_obj(heat_obj)
        if act_obj is not None:
            stop_heat_obj(act_obj)
        psc.cleanup(proc)
        os.makedirs(DATA, exist_ok=True)
        local_csv = os.path.join(DATA, f"{tag}.csv")
        device.read_file(remote_csv, local_csv)
        meta = {"tag": tag, "name": name, "kind": "ranking",
                "params": {"sleep_ms": gear, "round": round_i,
                           "act_s": args.act_s},
                "t_start_target_C": args.t_start,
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
        print(f"  [rank] {name} DONE → {local_csv}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gears", nargs="*", type=int, default=[5, 10, 20],
                    help="候选挡位 sleep_ms (-1=暂停, 0=MAX)")
    ap.add_argument("--rounds", type=int, default=3, help="重复轮数")
    ap.add_argument("--seed", type=int, default=20261217,
                    help="动作顺序随机化种子 (记录于 manifest)")
    ap.add_argument("--t-start", type=float, default=40.9,
                    help="act 起始目标 quiet °C (阈值附近, 略低于 51.74 entry)")
    ap.add_argument("--heat-margin", type=float, default=0.2,
                    help="加热目标下调量 °C (补偿停载余热过冲, settle 回落到 t-start)")
    ap.add_argument("--act-s", type=int, default=60, help="动作持续秒")
    ap.add_argument("--baseline", type=float, default=40.0)
    ap.add_argument("--heat-timeout", type=int, default=300)
    ap.add_argument("--cool-timeout", type=int, default=600)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--prefix", default="perf_rank",
                    help="文件名前缀 (h2 独立集用 perf_h2rank, 避免被开发集 "
                         "perf_rank_* glob 拾取)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    plan = []
    for r in range(args.rounds):
        order = list(args.gears)
        rng.shuffle(order)
        plan.append((r, order))
    print(f"[rank] stamp={args.stamp} gears={args.gears} rounds={args.rounds} "
          f"seed={args.seed} T_start={args.t_start}°C act={args.act_s}s", flush=True)
    for r, order in plan:
        print(f"  [plan] round{r}: {order}", flush=True)
    if args.dry_run:
        print("[rank] dry-run 结束 (未触设备)", flush=True)
        return

    limits = {"quiet": args.t_start + 4.0}
    device.keep_awake()
    manifest = {"stamp": args.stamp, "gears": args.gears, "rounds": args.rounds,
                "seed": args.seed, "t_start_target_C": args.t_start,
                "act_s": args.act_s, "baseline_C": args.baseline,
                "plan": [{"round": r, "order": o} for r, o in plan],
                "trials": []}
    try:
        for r, order in plan:
            for gear in order:
                try:
                    meta = run_trial(r, gear, args, limits, args.stamp)
                    manifest["trials"].append(meta)
                except Exception as e:
                    print(f"[rank] R{r}_g{gear} 失败 (跳过): {e}", flush=True)
                    psc.stop_inference()
    finally:
        psc.stop_inference()
        os.makedirs(DATA, exist_ok=True)
        mpath = os.path.join(DATA, f"{args.prefix}_{args.stamp}_manifest.json")
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"\n[rank] DONE manifest → {mpath}", flush=True)
        for t in manifest["trials"]:
            print(f"  {t['name']:10s} act_start={t['act_start_temp_C']}°C",
                  flush=True)


if __name__ == "__main__":
    main()