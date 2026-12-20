#!/usr/bin/env python3
"""C3 第三步六臂单周期真机 runner (计划 v2 §2.3/§3)。

只设一个每 4 s 运行的调度器; 所有策略关闭快环 (PacedQnn fast_loop=False),
不根据触摸或全局 CPU 利用率异步改挡。前台动作由 c3_fg_script.sh 独立进程
按设备时钟发出 (禁用旧周期末自动滑动)。独立保留设备热保护 (quiet>=41.5°C
暂停)、失联暂停、合作终止 (-2) 与系统/电池/CPU/GPU 实验中止条件。

六臂 (§3.1):
  fg_only   前台独占, 无后台推理 (保留同等记录开销)
  fixed10   请求固定 10 ms (每 4s 续租 12s 租约)
  fixed20   请求固定 20 ms
  current   原 15 s 的 select_npu_gear (工程替换基线, 用 C3 挡位表排除 0)
  m3        30 s 最低 cap 不低于当前实测档 (严格不降档对照)
  headroom  30 s 最低 cap 满足前台 R+B (主方案, 需求表给定)

m3/headroom 每拍调 c3_policy.predict (C2 evaluate_actions, M3 逐挡路径,
risk_model=None/tps_map=None 关内部选挡与 P2) + c3_policy.decide (转移规则)。
RLS theta2 自适应与换挡后 15 s 暂停更新在 env["sch"] 上推进 (observe_pace_row)。

每拍记录 (§3.4): 请求/生效时间、60s 历史摘要、前台估计、所有挡位预测、
R/B/H、可行集、原因、退让/OOD 标记、计算与通信时延、守卫。原始日志只追加。

用法:
  python3 -B heatinfer/run_c3.py --pilot --stamp pilot1   # 12 轮预试 (2组×6臂)
  python3 -B heatinfer/run_c3.py --arms headroom m3 --temps 40.0 --blocks 1 \
      --scene read --duration 60 --demand results/c3_demand_table_v1.json --stamp dev1
"""
import argparse
import csv as _csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import device  # noqa: E402
import c3_calibrate_fg as cal  # noqa: E402
import c3_state as cs  # noqa: E402
import c3_policy as cp  # noqa: E402
import freeze_c2  # noqa: E402
from collector import Collector  # noqa: E402
from power_model import load_csv, load_npu_gears  # noqa: E402
from scheduler import PacedQnn, Scheduler  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
GEARS_FILE = os.path.join(RESULTS, "pace_v3_gears_npu_gears.json")
DUAL_PARAMS = os.path.join(RESULTS, "dual_params.json")
PERIOD_S = cp.CONTROL_PERIOD_S        # 4.0 单周期
CURRENT_PERIOD_S = 15.0               # current 臂原 15s select_npu_gear
REDLINE_C = cp.QUIET_PAUSE_C          # 41.5 独立热保护
# 实验中止硬限 (与 scheduler.run_experiment 同口径): 机身/batt/CPU/GPU。
HARD_LIMITS = (45.0, 42.0, 92.0, 90.0)
ARMS = cp.ARMS


def c3_gear_table():
    """C3 挡位表 (排除 0 ms, §2.3 0 不上线), 供 current 臂 select_npu_gear。"""
    full = load_npu_gears(GEARS_FILE)
    return tuple((ms, w) for ms, w in full if ms in cp.ONLINE_GEARS)


def _read_fg_rows(fg_local):
    if not os.path.exists(fg_local):
        return []
    with open(fg_local) as f:
        return list(_csv.DictReader(f))


def _snapshot(col):
    snap = os.path.join(DATA, "_c3_live.csv")
    device.read_file(col.remote_csv, snap)
    return snap


def calibrate_floor(col, power_est, seconds=8):
    """前台独占基线分位数 → 前台功率下界 (scheduler 同口径, paced 取 0.1)。"""
    t0 = device.device_uptime()
    last_power = None
    while device.device_uptime() - t0 < seconds:
        snap = _snapshot(col)
        data = load_csv(snap)
        if data["n"] >= 2:
            _, _, power = power_est.observe(data)
            last_power = power
        time.sleep(1)
    if last_power is None:
        return 0.0
    return float(np.quantile(last_power[1:], 0.1))


def _safety_check(data):
    """独立硬保护: 返回 (pause_quiet, abort_reason)。quiet 红线→暂停;
    机身/电池/CPU/GPU 硬限或传感器缺失→中止本轮 (计失败, 不可删)。"""
    temps = [data[k] for k in ("T2", "batt", "T1", "T1g")]
    if any(not np.isfinite(v).all() for v in temps):
        return False, "sensor_missing"
    for v, lim in zip(temps, HARD_LIMITS):
        if np.any(v >= lim):
            return False, f"hard_limit:{[round(float(x.max()), 2) for x in temps]}"
    pause = bool(data["T2"][-1] >= REDLINE_C)
    return pause, None


def run_round_c3(arm, init_temp, scene, duration, offset, tag, demand, env,
                 recovery_s=30, swipe_t=None, block_id=None, repeat=None):
    """单轮六臂单周期引擎。返回报告 dict (含逐拍 ticks)。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂 {arm}")
    fixed_ms = {"fixed10": 10, "fixed20": 20}.get(arm)
    for name in ("sampler.sh", "c3_fg_probe.sh", "c3_fg_script.sh",
                 "load.sh", "stop_load.sh"):
        device.write_file(os.path.join(HERE, name), f"{device.REMOTE_DIR}/{name}")
    cal.lock_refresh()
    col = Collector(tag, outdir=DATA)
    col.start(interval=1, battery=False)
    start_quiet = cal.condition_to(col, init_temp)
    focus = cal.launch_fg()
    device.sh(f"dumpsys gfxinfo {cal.FG_PKG} reset >/dev/null")
    fg_proc, fg_remote, fg_local = cal.start_fg_probe(tag, 1)
    # 前台功率下界标定 (前台独占短基线, 控制段前)。
    power_est = cs.PowerEstimator(floor_W=0.0)
    floor = calibrate_floor(col, power_est, seconds=8)
    power_est.floor = floor
    gear_table = c3_gear_table()
    sch_current = Scheduler(json.load(open(DUAL_PARAMS)), REDLINE_C,
                            horizon=CURRENT_PERIOD_S)
    npu = None
    npu_result = None
    control_start = device.device_uptime()
    col.begin_phase("control")
    # 初始挡: 固定臂=request; 动态/current 从最慢运行挡 80 起步 (§2.3 恢复语义)。
    init_gear = fixed_ms if fixed_ms is not None else (
        None if arm == "fg_only" else gear_table[-1][0])
    current_gear = init_gear if init_gear is not None else -1
    if arm != "fg_only":
        npu = PacedQnn(device, tag, fast_loop=False)
        # 设备兑底时限留足余量: 控制环按设备 uptime 计时, 但主机/设备
        # 走时差约 4% (h2 教训: 210s 主机≈219s 设备), 180s 轮 + 停载遥测
        # 可能超 seconds+10 兑底→rc=124 失验收资格; +30 不放宽热保护。
        npu.start(duration + 20, init_gear)
    fg_script, act_remote, act_local = cal.start_fg_script(
        scene, control_start, duration, offset, tag, swipe_t)
    # 生效挡历史 (请求≈生效, 无快环; QNN 采用事件 stop 时核对)。
    gear_segments = []
    seg_start = control_start
    seg_gear = init_gear if init_gear is not None else -1
    ticks = []
    prev_current_ms = init_gear
    last_current_change = control_start
    next_tick = control_start + PERIOD_S
    last_uptime = -np.inf
    abort_reason = None
    compute_ms_list, comm_ms_list, interval_list = [], [], []
    prev_tick_now = control_start
    while device.device_uptime() - control_start < duration:
        now = device.device_uptime()
        if now < next_tick - 0.05:
            # host 单调映射睡眠: 避免 0.5s adb 轮询粒度叠加 adb 延迟
            # 撑大周期 (pilot1 tick p95≈5s 根因)。时钟速率差~4%/4s≈0.16s
            # 由绝对 deadline 网格吸收, 不累积。
            time.sleep(max(0.0, next_tick - 0.05 - now))
            continue
        tick_t0 = time.perf_counter()
        snap = _snapshot(col)
        data = load_csv(snap)
        if data["n"] < 2:
            time.sleep(0.5)
            continue
        t = data["uptime"]
        if t[-1] <= last_uptime:
            time.sleep(0.2)
            continue
        last_uptime = float(t[-1])
        # 拍间隔用触发时刻新鲜 uptime (非 1Hz CSV 行量化) 计。
        interval_list.append(now - prev_tick_now)
        prev_tick_now = now
        power_est.observe(data)
        pause_quiet, abort = _safety_check(data)
        if abort:
            abort_reason = abort
            break
        # 生效挡段推进 (上一拍到当前)。
        gear_segments.append({"start": seg_start, "end": last_uptime,
                              "gear": seg_gear})
        seg_start = last_uptime
        feat = cs.assemble(snap, gear_segments, env["gear_w"], power_est,
                           last_uptime)
        # 探针 CSV 每拍拉取 (fg_local 轮末才同步, 控制环内必须实时读,
        # 否则守卫因空文件恒暂停)。
        device.read_file(fg_remote, fg_local)
        fg_rows = _read_fg_rows(fg_local)
        guards = cs.frame_guards(fg_rows, last_uptime, focus, cal.FG_PKG)
        guards["quiet"] = float(data["T2"][-1])
        guards["quality_ok"] = True  # 在线质量检查: 帧采集有效即通过 (绝对上限离线判)
        if pause_quiet:
            guards["quiet"] = REDLINE_C  # 触发 quiet_redline 暂停
        tick = {"t": last_uptime, "tick_uptime": round(now, 3),
                "rel_t": round(last_uptime - control_start, 3),
                "quiet": round(float(data["T2"][-1]), 3),
                "cap": round(feat["cap"], 3) if feat and feat["cap"] else None,
                "fg_pc": round(power_est.foreground[0], 3) if power_est.foreground else None,
                "fg_pg": round(power_est.foreground[1], 3) if power_est.foreground else None,
                "floor_W": round(floor, 3), "guards": guards,
                "arm": arm}
        action = -1
        reason = "fg_only"
        per_gear = {}
        feasible = []
        fallback = accelerated = ood = False
        comp_ms = comm_ms = 0.0
        if arm == "fg_only":
            action = -1
            reason = "fg_only_no_background"
        elif fixed_ms is not None:
            if pause_quiet:
                action = -1
                reason = "fixed_thermal_pause"
            else:
                action = fixed_ms
                reason = "fixed_request"
        elif arm == "current":
            # 原 15s select_npu_gear: 仅在 15s 边界改挡, 其间保持。
            # 保真复现原调度器: 每拍 observe_body + observe_pace_row (RLS theta2
            # 漂移, 换挡后 15s 暂停更新), 与 scheduler.run_experiment 同口径。
            pc, pg = power_est.foreground or (1.0, 0.5)
            temp = tuple(float(data[k][-1]) for k in ("T1", "T1g", "T2"))
            sch_current.observe_body(last_uptime, temp[-1], pc + pg)
            eff_ms = prev_current_ms if prev_current_ms is not None else gear_table[-1][0]
            npu_w = dict(gear_table).get(eff_ms, 0.0) if eff_ms != -1 else 0.0
            sch_current.observe_pace_row(data, len(data["uptime"]) - 1,
                                         pc, pg, npu_w, eff_ms if eff_ms != -1 else 80)
            if last_uptime - last_current_change >= CURRENT_PERIOD_S or prev_current_ms is None:
                c0 = time.perf_counter()
                ms, _ = sch_current.select_npu_gear(temp, pc, pg, gear_table,
                                                    prev_current_ms)
                comp_ms = (time.perf_counter() - c0) * 1000
                if ms != prev_current_ms:
                    last_current_change = last_uptime
                    sch_current.pace_last_gear_change = last_uptime
                    prev_current_ms = ms
                action = ms
                reason = "current_select_npu_gear_15s"
            else:
                action = prev_current_ms if prev_current_ms is not None else -1
                reason = "current_hold_15s"
        else:  # m3 / headroom
            if feat is None or feat["foreground"] is None or feat["init_cap"] is None:
                action = -1
                reason = "features_unavailable"
            else:
                c0 = time.perf_counter()
                preds = cp.predict(env, feat["state"], feat["history"],
                                   feat["foreground"], feat["init_cap"],
                                   candidates=cp.ONLINE_GEARS)
                d = cp.decide(arm, preds, current_gear, feat["cap"], demand,
                              guards, horizon=cp.HORIZON_S)
                comp_ms = (time.perf_counter() - c0) * 1000
                action = d["action"]
                reason = d["reason"]
                feasible = d["feasible"]
                fallback = d["fallback"]
                accelerated = d["accelerated"]
                ood = d["ood"]
                per_gear = {g: {"F": d["per_gear"][g]["F"],
                                "H": d["per_gear"][g]["H"],
                                "min_cap": d["per_gear"][g]["min_cap"],
                                "feasible": d["per_gear"][g]["feasible"],
                                "reason": d["per_gear"][g]["reason"]}
                            for g in cp.ONLINE_GEARS}
                # RLS theta2 自适应 (换挡后 15s 暂停更新由 observe_pace_row 内部判)。
                if action != current_gear:
                    env["sch"].pace_last_gear_change = last_uptime
                npu_w = dict(gear_table).get(action, 0.0) if action != -1 else 0.0
                pc, pg = power_est.foreground
                i_now = len(data["uptime"]) - 1
                env["sch"].observe_pace_row(data, i_now, pc, pg, npu_w,
                                            action if action != -1 else 80)
                tick["history"] = {k: round(feat["history"][k], 4)
                                   for k in ("slope30", "pmean30", "heat60",
                                             "z60", "t_since_stop")}
                tick["state"] = [round(x, 3) for x in feat["state"]]
        # 发布控制 (续租 12s 租约; -1 暂停)。
        if npu is not None:
            c1 = time.perf_counter()
            npu.publish(action if action != -1 else -1)
            comm_ms = (time.perf_counter() - c1) * 1000
        if action != seg_gear:
            seg_gear = action
        current_gear = action
        tick.update({"request_ms": action, "effective_ms": action,
                   "effective_source": "request_no_fastloop",
                   "reason": reason, "feasible": feasible,
                   "per_gear": per_gear, "fallback": fallback,
                   "accelerated": accelerated, "ood": ood,
                   "compute_ms": round(comp_ms, 2), "comm_ms": round(comm_ms, 2),
                   "rls_theta2": round(float(env["sch"].theta[1]), 4)})
        ticks.append(tick)
        compute_ms_list.append(comp_ms)
        comm_ms_list.append(comm_ms)
        if npu is not None and npu.process.poll() is not None:
            abort_reason = "powerserve_early_exit"
            break
        next_tick += PERIOD_S
    # 控制段结束: 暂停 → 合作终止。
    gear_segments.append({"start": seg_start, "end": device.device_uptime(),
                          "gear": seg_gear})
    if npu is not None:
        npu.publish(-1)
        time.sleep(0.5)
        npu_result = npu.stop()
    fg_script.wait(timeout=30)
    col.end_phase()
    col.begin_phase("recovery")
    rec_start = device.device_uptime()
    while device.device_uptime() - rec_start < recovery_s:
        time.sleep(1)
    col.end_phase()
    device.sh(f"rm -f {cal.FG_RUNFLAG}")
    time.sleep(1.5)
    fg_proc.terminate()
    try:
        fg_proc.wait(timeout=5)
    except Exception:
        fg_proc.kill()
    csv_path, meta = col.stop()
    device.read_file(fg_remote, fg_local)
    device.read_file(act_remote, act_local)
    report = {"tag": tag, "arm": arm, "fixed_ms": fixed_ms, "scene": scene,
              "block_id": block_id, "repeat": repeat,
              "init_temp_target": init_temp, "start_quiet": round(start_quiet, 3),
              "duration_s": duration, "phase_offset_s": offset, "swipe_t": swipe_t,
              "foreground": cal.FG_PKG, "refresh_hz": cal.REFRESH_HZ, "focus": focus,
              "control_start_uptime": control_start, "foreground_floor_W": round(floor, 3),
              "sampler_csv": str(csv_path), "fg_csv": fg_local,
              "actions_csv": act_local, "phases": meta["phases"],
              "npu": npu_result, "abort_reason": abort_reason,
              "gear_segments": gear_segments,
              "timing": {"tick_interval_median_s": round(float(np.median(interval_list)), 3) if interval_list else None,
                         "compute_ms_p95": round(float(np.percentile(compute_ms_list, 95)), 2) if compute_ms_list else None,
                         "comm_ms_p95": round(float(np.percentile(comm_ms_list, 95)), 2) if comm_ms_list else None,
                         "n_ticks": len(ticks)}}
    report["metrics"] = cal.round_metrics(report)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{tag}_round.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RESULTS, f"{tag}_ticks.json"), "w") as f:
        json.dump(ticks, f, indent=2, ensure_ascii=False)
    print(f"[c3_run] {tag} arm={arm} quiet0={start_quiet:.2f} "
          f"jank={report['metrics'].get('jank_pct')} "
          f"tps={report['metrics'].get('effective_tps')} "
          f"ticks={len(ticks)} abort={abort_reason}", flush=True)
    return report


def load_demand(path):
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))
    # §2.2.5: 无"允许降档且转场达标"组合先报告可用性瓶颈, 不直接跑正式轮。
    if d.get("premise_met") is False:
        raise RuntimeError("需求表 §2.2.5 前提未满足 (无允许降档且转场达标组合), "
                           "先报告可用性瓶颈")
    table = d.get("demand_per_gear", d)
    out = {}
    for g, v in table.items():
        # §2.3 未标定组合逐挡排除: verified=False 或 R/B 缺失不上线。
        if v.get("verified") is False:
            continue
        if v.get("R") is None or v.get("B") is None:
            continue
        e = {"R": v["R"], "B": v["B"]}
        if v.get("B_low") is not None:
            e["B_low"] = v["B_low"]
        out[int(g)] = e
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--temps", nargs="*", type=float, default=None)
    ap.add_argument("--scene", default="read")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--duration", type=int, default=120)
    ap.add_argument("--recovery", type=int, default=30)
    ap.add_argument("--demand", default=os.path.join(RESULTS, "c3_demand_table_v2.json"))
    ap.add_argument("--pilot", action="store_true", help="12 轮预试 (驱动协议 pilot 区组)")
    ap.add_argument("--protocol", default=os.path.join(ROOT, "experiments", "c3_protocol_v2.json"))
    ap.add_argument("--kind", choices=["pilot", "formal"], default=None,
                    help="驱动协议区组 (pilot/formal); 与 --pilot 等价于 --kind pilot")
    ap.add_argument("--block-filter", nargs="*", default=None,
                    help="只跑指定 block_id (预试后分夜执行/补跑)")
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    args = ap.parse_args()
    env = freeze_c2.load_all()
    demand = load_demand(args.demand)
    if demand is None:
        print("[c3_run] 警告: 无需求表, headroom 将逐挡排除 (未标定)", flush=True)
    kind = args.kind or ("pilot" if args.pilot else None)
    if kind is not None:
        # 驱动预注册协议区组 (§3.3): 每区组固定场景/温度/重复, 组内六臂拉丁方顺序。
        proto = json.load(open(args.protocol))
        blocks = [b for b in proto["blocks"] if b["kind"] == kind]
        if args.block_filter:
            blocks = [b for b in blocks if b["block_id"] in args.block_filter]
        rounds = []
        for b in blocks:
            for arm in b["order"]:
                rounds.append({"arm": arm, "temp": b["init_temp_C"],
                               "scene": b["scene"], "duration": b["duration_s"],
                               "offset": b["phase_offset_s"],
                               "block_id": b["block_id"], "repeat": b["repeat"]})
    else:
        arms = args.arms or ["headroom"]
        temps = args.temps or [40.0]
        scenes = args.scenes or [args.scene]
        rounds = [{"arm": arm, "temp": t, "scene": sc, "duration": args.duration,
                   "offset": b % 4, "block_id": f"dev_{sc}_{t}_{b}", "repeat": b}
                  for t in temps for b in range(args.blocks)
                  for sc in scenes for arm in arms]
    reports = []
    for i, rd in enumerate(rounds):
        arm = rd["arm"]
        tag = f"c3run_{args.stamp}_{i:02d}_{arm}"
        try:
            rep = run_round_c3(arm, rd["temp"], rd["scene"], rd["duration"],
                               rd["offset"], tag, demand, env, args.recovery,
                               block_id=rd["block_id"], repeat=rd["repeat"])
            reports.append(rep)
        except RuntimeError as e:
            print(f"[c3_run] {tag} 失败: {e}", flush=True)
            reports.append({"tag": tag, "arm": arm, "block_id": rd["block_id"],
                            "error": str(e)})
            device.stop_load()
    out = os.path.join(RESULTS, f"c3run_{args.stamp}_summary.json")
    with open(out, "w") as f:
        json.dump({"stamp": args.stamp, "demand_file": args.demand,
                   "rounds": [{"tag": r["tag"], "arm": r["arm"],
                               "error": r.get("error"),
                               "abort_reason": r.get("abort_reason"),
                               "metrics": r.get("metrics")} for r in reports]},
                  f, indent=2, ensure_ascii=False)
    print(f"[c3_run] 完成 {len(reports)} 轮 → {out}", flush=True)


if __name__ == "__main__":
    main()