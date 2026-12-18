#!/usr/bin/env python3
"""Exp 2.1 同板温不同热历史实验 (第五轮评审 §七)。

研究问题: 板温 (quiet) 匹配到同一 T_start 时, 不同前序热历史是否导致
后续相同动作的温升/降档分叉? 已有 rank r1 证据 (同挡位板温差 0.012°C
温升差 5.73 倍) 但历史未受控; 本实验显式构造 5 种历史分支:

  A_heat_up     从低温 npu_max 升温至 T_start (升温分支, 热节点滞后板温)
  B_cool_down   加热至 T_start+2.5 并 soak 60s, 停载冷却回 T_start
                (深热浸泡后冷却分支, 热节点高于板温)
  C_hold        A 路径到达后 T_start±0.1 bang-bang 维持 180s (准稳态)
  D_pulse       短时 npu_max 过冲至 T_start+0.8, 停载回落 T_start
                (浅过冲冷却分支, 近期高功率)
  E_intermittent 10ms 交替 30s on/30s off ×4 后补热至 T_start (间歇历史)

每条件 reps 次重复, (条件,重复) 全局随机化顺序 (seed 记录 manifest)。
每 trial 前 pre_cool 到统一 baseline 并稳定 60s (消除前序遗留历史)。
历史制备完成后统一探针: 10ms 动作 act_s 秒 + 停载观察 15s, 记录
act 起始全传感器/cap (初态审计), 随后冷却回 baseline。

输出: data/perf_hist_<COND>_r<rep>_<stamp>.csv + _phases.json
  kind="history"; perf_hist_* 不被 validate 默认 glob 拾取。
安全: 复用 perf_sweep_common 守卫; 异常上抛停载。
用法: python3 run_perf_history.py --dry-run
      python3 run_perf_history.py --reps 5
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
from run_perf_ranking import run_action, settle_to_start

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
REMOTE = "/data/local/tmp"
CONDITIONS = ["A_heat_up", "B_cool_down", "C_hold", "D_pulse", "E_intermittent"]


def current_cap():
    """实时 cpu7 限频 cap% (与 perf_probe.sh 离线口径一致)。"""
    cf = "/sys/devices/system/cpu/cpufreq/policy7"
    cap = int(device.sh(f"cat {cf}/scaling_max_freq").strip())
    hw = int(device.sh(f"cat {cf}/cpuinfo_max_freq").strip())
    return cap / hw * 100.0


def heat_and_settle(args, limits, phases, target_offset=-0.2):
    """npu_max 加热到 T_start+offset, 停载 settle 回落/稳定到 T_start。"""
    ph, obj = heat_to_target(lambda: start_npu_max(args.heat_timeout + 30),
                             limits, args.t_start + target_offset,
                             args.heat_timeout)
    phases.append(ph)
    stop_heat_obj(obj)
    t0 = device.device_uptime()
    settle_to_start(limits, args.t_start)
    phases.append({"name": "settle", "start": t0, "end": device.device_uptime()})


def hold_near_target(args, limits, phases, target=None, name="hold"):
    """bang-bang 维持 target±0.1 hold_s 秒 (C 准稳态 / B 高温浸泡)。"""
    target = args.t_start if target is None else target
    hold_s = args.hold_s if name == "hold" else args.soak_s
    t0 = device.device_uptime()
    end = t0 + hold_s
    obj = None
    try:
        while device.device_uptime() < end:
            temps = psc.read_temps()
            psc.safety_guard(temps, limits)
            if temps["quiet"] < target - 0.1:
                obj = start_npu_max(8)
                guarded_wait(4, limits)
                stop_heat_obj(obj); obj = None
            else:
                guarded_wait(5, limits)
    finally:
        if obj is not None:
            stop_heat_obj(obj)
    phases.append({"name": name, "start": t0, "end": device.device_uptime()})


def prepare_history(cond, args, limits, phases):
    """按条件制备热历史, 终点 quiet≈T_start (settle 保证)。"""
    if cond == "A_heat_up":
        heat_and_settle(args, limits, phases)
    elif cond == "B_cool_down":
        ph, obj = heat_to_target(lambda: start_npu_max(args.heat_timeout + 30),
                                 limits, args.t_start + 2.5, args.heat_timeout)
        phases.append(ph)
        stop_heat_obj(obj)
        # 高温浸泡: bang-bang 维持 T_start+2.3 (持续 MAX 会超安全守卫)。
        hold_near_target(args, limits, phases, target=args.t_start + 2.3,
                         name="soak")
        t0 = device.device_uptime()
        settle_to_start(limits, args.t_start, timeout_s=600)
        phases.append({"name": "settle", "start": t0, "end": device.device_uptime()})
    elif cond == "C_hold":
        heat_and_settle(args, limits, phases)
        hold_near_target(args, limits, phases)
        t0 = device.device_uptime()
        settle_to_start(limits, args.t_start)
        phases.append({"name": "settle2", "start": t0, "end": device.device_uptime()})
    elif cond == "D_pulse":
        heat_and_settle(args, limits, phases, target_offset=0.8)
    elif cond == "E_intermittent":
        pq = PacedQnn(device, "hist_alt")
        t0 = device.device_uptime()
        try:
            for k in range(4):
                pq.start(45, 10)
                tk = device.device_uptime()
                while device.device_uptime() - tk < 30:
                    pq.publish(10)
                    psc.safety_guard(psc.read_temps(), limits)
                    time.sleep(3)
                phases.append({"name": f"on_{k}", "start": tk,
                               "end": device.device_uptime()})
                stop_heat_obj(pq)
                tk = device.device_uptime()
                guarded_wait(30, limits)
                phases.append({"name": f"off_{k}", "start": tk,
                               "end": device.device_uptime()})
        finally:
            stop_heat_obj(pq)
        # 交替后温度可能低于/高于目标: 低则补热, 高则直接 settle。
        if psc.quiet_temp() < args.t_start - 0.2:
            heat_and_settle(args, limits, phases)
        else:
            t0 = device.device_uptime()
            settle_to_start(limits, args.t_start, timeout_s=600)
            phases.append({"name": "settle", "start": t0,
                           "end": device.device_uptime()})
    else:
        raise ValueError(cond)


def stabilize_at_start(args, limits, phases):
    """初态补稳: 历史制备后把 quiet 带到 T_start±0.1。低于目标用
    MAX 短脉冲补热 (加热到 T_start-0.05 即停, 等余热峰值过后回落
    ≤T_start+0.05); 不复用 settle_to_start — 其对低于目标立即返回,
    补热循环不收敛反而随冷却漂移 (hist22 A_r3 教训)。高于目标等
    自然冷却回落。补热上限 20s/次 防越过 51.74 entry 41.11。"""
    t0 = device.device_uptime()
    deadline = time.time() + 300
    stable = False
    while time.time() < deadline:
        temps = psc.read_temps()
        psc.safety_guard(temps, limits)
        q = temps["quiet"]
        if q >= args.t_start - 0.1:
            if q <= args.t_start + 0.15:
                stable = True
                break
            time.sleep(3)  # 高于目标: 等冷却回落
            continue
        obj = start_npu_max(25)
        try:
            tk = time.time()
            while time.time() - tk < 20:
                time.sleep(2)
                tt = psc.read_temps()
                psc.safety_guard(tt, limits)
                if tt["quiet"] >= args.t_start - 0.05:
                    break
        finally:
            stop_heat_obj(obj)
        # 等余热峰值过去: 斜率转负后回落到 ≤T_start+0.05。
        prev = psc.quiet_temp()
        peaked = False
        tk = time.time()
        while time.time() - tk < 90:
            time.sleep(3)
            tt = psc.read_temps()
            psc.safety_guard(tt, limits)
            cur = tt["quiet"]
            slope = (cur - prev) / 3.0
            prev = cur
            if slope < 0:
                peaked = True
            if peaked and cur <= args.t_start + 0.05:
                break
    phases.append({"name": "stabilize", "start": t0,
                   "end": device.device_uptime()})
    # 补稳结果审计 (评审 §9.3): 超时未入窗不等于失败, 但须显式记录。
    return {"stabilize_ok": stable, "stabilize_end_C": round(psc.quiet_temp(), 3)}


def wait_cap_recovery(limits, target_cap=58.72, timeout_s=180):
    """B/D 冷却分支可能已降档: 等 cap 恢复到目标档 (T<exit 后逐级恢复)。"""
    t0 = time.time()
    cap = None
    while time.time() - t0 < timeout_s:
        temps = psc.read_temps()
        psc.safety_guard(temps, limits)
        cap = current_cap()
        if abs(cap - target_cap) < 0.5:
            return cap
        time.sleep(3)
    return cap


def run_trial(cond, rep, args, limits, stamp):
    name = f"{cond}_r{rep}"
    tag = f"perf_hist_{name}_{stamp}"
    remote_csv = f"{REMOTE}/heatinfer_{tag}.csv"
    print(f"\n[hist] === {name} ===", flush=True)
    device.keep_awake()
    pre_cool = cool_to_target(limits, args.baseline, args.cool_timeout,
                              name="pre_cool")
    guarded_wait(60, limits)  # 基线稳定, 消除前序 trial 遗留热历史
    proc = psc.start_probe(remote_csv, interval=1)
    phases = [pre_cool]
    act_obj = None
    act_start_temps = None
    cap0 = None
    cap_rec = None  # 提前初始化: prepare_history 异常时 finally 不致 UnboundLocal
    stab = {}
    trial_status = "ok"
    err_msg = None
    try:
        prepare_history(cond, args, limits, phases)
        # 冷却分支 (B/D) 可能已经降档: 先等恢复到探针初始档,
        # 再补稳温度 (避免 cap_wait 期间冷却漂移破坏初态匹配)。
        t0 = device.device_uptime()
        cap_rec = wait_cap_recovery(limits)
        phases.append({"name": "cap_wait", "start": t0,
                       "end": device.device_uptime()})
        stab = stabilize_at_start(args, limits, phases)
        act_start_temps = psc.read_temps()
        cap0 = current_cap()
        mismatch = (abs(act_start_temps["quiet"] - args.t_start) > 0.25)
        print(f"    probe 起始 T={act_start_temps['quiet']:.2f}°C "
              f"cap={cap0} (目标 {args.t_start}°C, mismatch={mismatch})",
              flush=True)
        ph, act_obj = run_action(args.probe_gear, args.act_s, limits,
                                 f"hist_{name}_{stamp}")
        phases.append(ph)
        if act_obj is not None:
            ex = stop_heat_obj(act_obj); act_obj = None
            if ex is not None:
                ph["execution"] = ex  # 实际 tokens/租约/退出审计 (评审 §9.1)
        t0 = device.device_uptime()
        guarded_wait(15, limits)  # 停载观察段 (热传播滞后)
        phases.append({"name": "obs", "start": t0, "end": device.device_uptime()})
        phases.append(cool_to_target(limits, args.baseline, args.cool_timeout))
    except RuntimeError as e:
        print(f"  [hist] {name} 安全停载: {e}", flush=True)
        trial_status, err_msg = "incomplete", f"safety_stop: {e}"
        psc.stop_inference()
        if phases:
            phases[-1]["end"] = device.device_uptime()
        raise
    except Exception as e:
        trial_status, err_msg = "incomplete", f"{type(e).__name__}: {e}"
        raise
    finally:
        if act_obj is not None:
            ex = stop_heat_obj(act_obj)
            if ex is not None:
                for ph in reversed(phases):
                    if ph["name"].startswith("act_"):
                        ph["execution"] = ex
                        break
        psc.cleanup(proc)
        os.makedirs(DATA, exist_ok=True)
        local_csv = os.path.join(DATA, f"{tag}.csv")
        device.read_file(remote_csv, local_csv)
        meta = {"tag": tag, "name": name, "kind": "history",
                "condition": cond, "rep": rep,
                "params": {"sleep_ms": args.probe_gear, "act_s": args.act_s},
                "t_start_target_C": args.t_start,
                "act_start_temp_C": (round(act_start_temps["quiet"], 3)
                                     if act_start_temps else None),
                "act_start_temps": ({k: round(float(v), 3)
                                     for k, v in act_start_temps.items()}
                                    if act_start_temps else None),
                "act_start_cap": cap0,
                "cap_recovery": (round(cap_rec, 2) if cap_rec else None),
                "cap_recovery_ok": (cap_rec is not None
                                    and abs(cap_rec - 58.72) < 0.5),
                "stabilize_ok": stab.get("stabilize_ok"),
                "stabilize_end_C": stab.get("stabilize_end_C"),
                "trial_status": trial_status,
                "error": err_msg,
                "start_mismatch": bool(act_start_temps and
                                       abs(act_start_temps["quiet"]
                                           - args.t_start) > 0.25),
                "baseline_target_C": args.baseline,
                "baseline_reached": pre_cool["reached"],
                "phases": phases}
        with open(os.path.join(DATA, f"{tag}_phases.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"  [hist] {name} DONE → {local_csv}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--t-start", type=float, default=40.7,
                    help="探针起始目标 quiet °C (51.74 entry 41.11 下方 0.4)")
    ap.add_argument("--baseline", type=float, default=38.5)
    ap.add_argument("--probe-gear", type=int, default=10)
    ap.add_argument("--act-s", type=int, default=60)
    ap.add_argument("--hold-s", type=int, default=180, help="C 准稳态维持秒")
    ap.add_argument("--soak-s", type=int, default=60, help="B 高温浸泡秒")
    ap.add_argument("--heat-timeout", type=int, default=300)
    ap.add_argument("--cool-timeout", type=int, default=900)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    plan = [(c, r) for c in args.conditions for r in range(args.reps)]
    rng.shuffle(plan)
    print(f"[hist] stamp={args.stamp} conditions={args.conditions} "
          f"reps={args.reps} seed={args.seed} T_start={args.t_start}°C "
          f"probe={args.probe_gear}ms×{args.act_s}s", flush=True)
    for i, (c, r) in enumerate(plan):
        print(f"  [plan] {i+1:2d}. {c} r{r}", flush=True)
    if args.dry_run:
        print("[hist] dry-run 结束 (未触设备)", flush=True)
        return

    limits = {"quiet": args.t_start + 4.0}
    device.keep_awake()
    manifest = {"stamp": args.stamp, "experiment": "Exp2.1 thermal history",
                "conditions": args.conditions, "reps": args.reps,
                "seed": args.seed, "t_start_target_C": args.t_start,
                "baseline_C": args.baseline, "probe_gear": args.probe_gear,
                "act_s": args.act_s, "hold_s": args.hold_s,
                "soak_s": args.soak_s,
                "plan": [{"condition": c, "rep": r} for c, r in plan],
                "trials": []}
    try:
        for c, r in plan:
            try:
                meta = run_trial(c, r, args, limits, args.stamp)
                manifest["trials"].append(meta)
            except Exception as e:
                print(f"[hist] {c}_r{r} 失败 (跳过): {e}", flush=True)
                psc.stop_inference()
    finally:
        psc.stop_inference()
        os.makedirs(DATA, exist_ok=True)
        mpath = os.path.join(DATA, f"perf_hist_{args.stamp}_manifest.json")
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"\n[hist] DONE manifest → {mpath}", flush=True)
        for t in manifest["trials"]:
            print(f"  {t['name']:22s} act_start={t['act_start_temp_C']}°C "
                  f"cap={t['act_start_cap']} mismatch={t['start_mismatch']}",
                  flush=True)


if __name__ == "__main__":
    main()