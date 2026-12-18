#!/usr/bin/env python3
"""独立轨迹采集驱动 (实验 1.7 泛化验证数据源)。

用 perf_probe.sh 1Hz 记录, 采集多条独立轨迹 (每条独立冷却起跑, 记录起始温度),
供 validate_perf_models.py 在独立测试轨迹上做事件级泛化验证。区别于标定用的
run_perf_sweep.py 单条轨迹。

轨迹类型:
  T1     满速 NPU 加热 + 自然冷却 (独立重复)
  T2_10  固定 sleep=10ms 挡位加热段 + 冷却 (PacedQnn)
  T2_40  固定 sleep=40ms 挡位加热段 + 冷却 (PacedQnn)
  T3     推理交替启停 (on_s on / off_s off × rounds) + 冷却
  T4     非推理 CPU 满载 (load.sh taskset busy-loop) 加热 + 冷却

输出: data/perf_traj_<name>_<stamp>.csv + data/perf_traj_<stamp>_manifest.json
  manifest 含每条轨迹的 phases (设备 uptime 边界)、负载标签、起始温度。

--calib 标定模式: 长加热段饱和标定轨迹 (低挡 paced / 长 on 交替 / pure CPU),
  输出命名 perf_sweep_cal_<name>_<stamp>.* → fit_perf_model 默认归训练组;
  常规 perf_traj_* 保持独立测试集不泄漏。

安全: 复用 perf_sweep_common 的多传感器守卫与 try/finally 清理; 动态 zone 解析。
用法: python3 run_perf_trajectories.py --dry-run        # 只打印计划, 不触设备
      python3 run_perf_trajectories.py --only T1 T3     # 采集指定轨迹
      python3 run_perf_trajectories.py                  # 采集全部
      python3 run_perf_trajectories.py --calib          # 标定轨迹 (训练组)
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import device
import perf_sweep_common as psc
from scheduler import QNN_ROOT, PACED_BINARY, QNN_PACE_MODEL, PACED_PROMPT, PacedQnn

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
REMOTE = "/data/local/tmp"

# 轨迹规格: name → (kind, params)。kind 决定加热方式。
TRAJ_SPECS = {
    "T1": ("npu_max", {}),
    "T2_10": ("paced", {"sleep_ms": 10}),
    "T2_20": ("paced", {"sleep_ms": 20}),
    "T2_40": ("paced", {"sleep_ms": 40}),
    "T3": ("alternating", {"on_s": 30, "off_s": 30, "rounds": 5}),
    "T4": ("cpu_load", {"cpus": [4, 5, 6, 7]}),
    # T5 多挡位切换序列 (h2 实验 A, 最终计划 §9.2): 逐段独立会话,
    # phase 显式 gear 字段供 phase_gear 逐段识别 (0=MAX 走 npu_max)。
    "T5": ("gear_switch", {"sequence": [0, 10, 20, 40, 20, 10, 0],
                            "seg_s": 60}),
}
DEFAULT_ORDER = ["T1", "T2_10", "T2_40", "T3", "T4"]

# --calib 标定规格: 长加热段覆盖饱和动力学 (sensor_dyn 门控盲区补盲)。
# C2_10/C2_40: 低挡长热段 (900s 上限, 平台即饱和, 不要求达标);
# C3: on 90s > min_elapsed_s=45s, 使交替时序进入 dyn 标定范围;
# C4: pure CPU 长热段 (入热斜率与 NPU 不同, 供功率门控边界标定)。
CALIB_SPECS = {
    "C2_10": ("paced", {"sleep_ms": 10}),
    "C2_40": ("paced", {"sleep_ms": 40}),
    "C3": ("alternating", {"on_s": 90, "off_s": 60, "rounds": 4}),
    "C4": ("cpu_load", {"cpus": [4, 5, 6, 7]}),
}
CALIB_ORDER = ["C2_10", "C2_40", "C3", "C4"]


def start_npu_max(timeout_s):
    cmd = (f"export LD_LIBRARY_PATH={QNN_ROOT}/qnn_libs HEATINFER_NPU_CORNER=MAX; "
           f"while :; do {PACED_BINARY} -d {QNN_ROOT} --lib-folder {QNN_ROOT}/qnn_libs "
           f"-m {QNN_PACE_MODEL} -n 240 -p {shlex.quote(PACED_PROMPT)} || exit $?; done")
    run = f"timeout -k 3s {timeout_s}s sh -c {shlex.quote(cmd)} > {REMOTE}/perf_traj_heat.log 2>&1"
    return subprocess.Popen([device.ADB, "-s", device.SERIAL, "shell", run],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def guarded_wait(seconds, limits, poll=3):
    """分段 sleep 并每拍做多传感器安全守卫; 触限抛 RuntimeError 由上层清理。"""
    t0 = time.time()
    while time.time() - t0 < seconds:
        psc.safety_guard(psc.read_temps(), limits)
        remaining = seconds - (time.time() - t0)
        if remaining <= 0:
            break
        time.sleep(min(poll, remaining))


def heat_to_target(start_heat, limits, heat_target, heat_timeout, refresh=None):
    """启动加热 (start_heat 返回 proc 或 PacedQnn), polled 到 target/超时, 停加热。
    refresh: 每拍调用以续租 (paced 挡位需定期刷新 pace 文件租约, 否则 12s 后暂停)。
    返回 (phase_dict, stopped_obj)。"""
    t0 = device.device_uptime()
    obj = start_heat()
    print(f"    heat 开始 T={psc.quiet_temp():.1f}°C", flush=True)
    while True:
        if refresh is not None:
            refresh()
        temps = psc.read_temps()
        psc.safety_guard(temps, limits)
        if temps["quiet"] >= heat_target:
            print(f"    heat 达标 {temps['quiet']:.1f}°C", flush=True)
            break
        if device.device_uptime() - t0 >= heat_timeout:
            print(f"    heat 超时 {temps['quiet']:.1f}°C", flush=True)
            break
        time.sleep(3)
    return {"name": "heat", "start": t0, "end": device.device_uptime()}, obj


def cool_to_target(limits, cool_target, cool_timeout, name="cool"):
    """冷却到目标/超时。超时不抛异常 (返回 phase 带 reached=False 供审计);
    安全守卫/设备异常抛 RuntimeError —— 调用方不得吞掉继续实验 (评审 §9.2)。"""
    t0 = device.device_uptime()
    print(f"    {name} 开始 T={psc.quiet_temp():.1f}°C", flush=True)
    reached = False
    while True:
        temps = psc.read_temps()
        psc.safety_guard(temps, limits)
        if temps["quiet"] <= cool_target:
            print(f"    {name} 达标 {temps['quiet']:.1f}°C", flush=True)
            reached = True
            break
        if device.device_uptime() - t0 >= cool_timeout:
            print(f"    {name} 超时 {temps['quiet']:.1f}°C", flush=True)
            break
        time.sleep(5)
    return {"name": name, "start": t0, "end": device.device_uptime(),
            "reached": reached}


def stop_heat_obj(obj):
    """停载并返回执行摘要 (第六轮评审 §9.1): PacedQnn.stop() 的
    tokens/租约事件/提前退出/RPC 错误不再丢弃 — 锁定热历史为主因前
    须排除实际计算量差异/启动延迟/租约失效/提前退出。非 PacedQnn
    (npu_max subprocess) 返回 None; 合作停载超时返回 stop_error。"""
    if isinstance(obj, PacedQnn):
        try:
            r = obj.stop()
        except RuntimeError as e:
            psc.stop_inference()
            return {"stop_error": str(e)}
        if r is None:
            return None
        return {"completed_decode_tokens": r["completed_decode_tokens"],
                "returncode": r["returncode"],
                "exited_early": r["exited_early"],
                "n_pace_events": len(r["events"]),
                "rpc_errors": len(r["rpc_errors"]),
                "signed_htp_runs": r["signed_htp_runs"],
                "prefill_s": r["prefill_s"]}
    psc.stop_inference()
    try:
        obj.wait(timeout=10)
    except subprocess.TimeoutExpired:
        obj.terminate()
    return None


def run_trajectory(name, spec, args, limits):
    """采集单条轨迹: 冷却起跑 → 启探针 → 加热/冷却 phases → 清理拉取。"""
    kind, params = spec
    stamp = args.stamp
    prefix = "perf_sweep_cal" if args.calib else "perf_traj"
    tag = f"{prefix}_{name}_{stamp}"
    remote_csv = f"{REMOTE}/heatinfer_{tag}.csv"
    print(f"\n[traj] === {name} ({kind}) ===", flush=True)

    # 独立冷却起跑: 冷却到统一基线, 记录起始温度 (同批次一致性判据)。
    # 安全守卫/设备异常 (RuntimeError) 不吞掉: 直接上抛由 main 停载并跳过
    # 本轨迹 —— 传感器缺失/超保护限/通信异常不允许带险继续 (评审 §9.2)。
    # 普通预冷超时不抛异常, 以 pre_cool.reached=False 记录带温起跑供审计。
    device.keep_awake()
    pre_cool = cool_to_target(limits, args.baseline, args.cool_timeout, name="pre_cool")
    start_temp = psc.quiet_temp()
    print(f"  起始温度 {start_temp:.2f}°C (基线目标 {args.baseline}°C, "
          f"达标={pre_cool['reached']})", flush=True)

    proc = psc.start_probe(remote_csv, interval=1)
    phases = []
    heat_obj = None
    load_proc = None
    try:
        if kind == "npu_max":
            ph, heat_obj = heat_to_target(lambda: start_npu_max(args.heat_timeout + 30),
                                          limits, args.heat_target, args.heat_timeout)
            phases.append(ph)
            stop_heat_obj(heat_obj); heat_obj = None
            phases.append(cool_to_target(limits, args.cool_target, args.cool_timeout))

        elif kind == "paced":
            sleep_ms = params["sleep_ms"]
            pq = PacedQnn(device, f"traj_{name}_{stamp}")

            def start_paced():
                pq.start(args.heat_timeout + 30, sleep_ms)
                return pq
            ph, heat_obj = heat_to_target(start_paced, limits, args.heat_target, args.heat_timeout,
                                          refresh=lambda: pq.publish(sleep_ms))
            phases.append(ph)
            ex = stop_heat_obj(heat_obj); heat_obj = None
            if ex is not None:
                ph["execution"] = ex  # 实际 tokens/租约/退出审计 (评审 §9.1)
            phases.append(cool_to_target(limits, args.cool_target, args.cool_timeout))

        elif kind == "alternating":
            on_s, off_s, rounds = params["on_s"], params["off_s"], params["rounds"]
            for r in range(rounds):
                t_on = device.device_uptime()
                heat_obj = start_npu_max(on_s + 15)
                guarded_wait(on_s, limits)
                psc.stop_inference()
                try:
                    heat_obj.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    heat_obj.terminate()
                heat_obj = None
                phases.append({"name": f"on_{r}", "start": t_on, "end": device.device_uptime()})
                t_off = device.device_uptime()
                guarded_wait(off_s, limits)
                phases.append({"name": f"off_{r}", "start": t_off, "end": device.device_uptime()})
            phases.append(cool_to_target(limits, args.cool_target, args.cool_timeout))

        elif kind == "gear_switch":
            seq, seg_s = params["sequence"], params["seg_s"]
            for i, g in enumerate(seq):
                t0 = device.device_uptime()
                if g == 0:
                    heat_obj = start_npu_max(seg_s + 15)
                    guarded_wait(seg_s, limits)
                    ex = stop_heat_obj(heat_obj); heat_obj = None
                else:
                    pq = PacedQnn(device, f"traj_{name}_{stamp}_s{i}")
                    pq.start(seg_s + 30, g)
                    heat_obj = pq
                    while device.device_uptime() - t0 < seg_s:
                        pq.publish(g)  # 续租 (12s 租约)
                        psc.safety_guard(psc.read_temps(), limits)
                        time.sleep(3)
                    ex = stop_heat_obj(heat_obj); heat_obj = None
                ph = {"name": f"act_{i}_g{g}", "gear": int(g),
                      "start": t0, "end": device.device_uptime()}
                if ex is not None:
                    ph["execution"] = ex
                phases.append(ph)
            phases.append(cool_to_target(limits, args.cool_target, args.cool_timeout))

        elif kind == "cpu_load":
            cpus = params["cpus"]
            device.push_scripts()  # 确保 load.sh/stop_load.sh 在设备
            t0 = device.device_uptime()
            load_proc = device.start_load(cpus)
            print(f"    cpu_load 开始 cpus={cpus} T={psc.quiet_temp():.1f}°C", flush=True)
            while True:
                temps = psc.read_temps()
                psc.safety_guard(temps, limits)
                if temps["quiet"] >= args.heat_target:
                    print(f"    cpu_load 达标 {temps['quiet']:.1f}°C", flush=True)
                    break
                if device.device_uptime() - t0 >= args.heat_timeout:
                    print(f"    cpu_load 超时 {temps['quiet']:.1f}°C", flush=True)
                    break
                time.sleep(3)
            psc.stop_load()
            load_proc = None
            phases.append({"name": "heat", "start": t0, "end": device.device_uptime()})
            phases.append(cool_to_target(limits, args.cool_target, args.cool_timeout))
        else:
            raise ValueError(f"未知轨迹类型 {kind}")
    except RuntimeError as e:
        print(f"  [traj] {name} 安全停载: {e}", flush=True)
        psc.stop_inference()
        psc.stop_load()
        if phases:
            phases[-1]["end"] = device.device_uptime()
    finally:
        if heat_obj is not None:
            stop_heat_obj(heat_obj)
        psc.cleanup(proc)
        os.makedirs(DATA, exist_ok=True)
        local_csv = os.path.join(DATA, f"{tag}.csv")
        device.read_file(remote_csv, local_csv)
        with open(os.path.join(DATA, f"{tag}_phases.json"), "w") as f:
            json.dump({"tag": tag, "name": name, "kind": kind, "params": params,
                       "start_temp_C": round(start_temp, 2),
                       "baseline_target_C": args.baseline,
                       "baseline_reached": pre_cool["reached"],
                       "phases": phases}, f, indent=2)
        print(f"  [traj] {name} DONE → {local_csv}", flush=True)
    return {"name": name, "kind": kind, "params": params, "csv": f"{tag}.csv",
            "start_temp_C": round(start_temp, 2),
            "baseline_reached": pre_cool["reached"], "phases": phases}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*",
                    help="只采集指定轨迹 (默认全部; --calib 时可选 C2_10/C2_40/C3/C4)")
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--heat-target", type=float, default=47.0,
                    help="加热目标 quiet °C (跨越 quiet L1/L2/L3 与 skin L1/L2)")
    ap.add_argument("--heat-timeout", type=int, default=600)
    ap.add_argument("--cool-target", type=float, default=40.0)
    ap.add_argument("--cool-timeout", type=int, default=600)
    ap.add_argument("--baseline", type=float, default=40.0,
                    help="每条轨迹起跑前的统一冷却基线 quiet °C")
    ap.add_argument("--dry-run", action="store_true", help="只打印采集计划, 不触设备")
    ap.add_argument("--calib", action="store_true",
                    help="标定模式: 长加热段饱和轨迹, 输出 perf_sweep_cal_* (训练组)")
    args = ap.parse_args()

    specs = CALIB_SPECS if args.calib else TRAJ_SPECS
    default_order = CALIB_ORDER if args.calib else DEFAULT_ORDER
    order = args.only or default_order
    bad = [n for n in order if n not in specs]
    if bad:
        ap.error(f"--only 含未知轨迹 {bad} (可选 {list(specs)})")
    if args.calib:
        # 低挡升温慢: 放宽 heat 上限; 平台即饱和, 超时退出仍有效。
        args.heat_timeout = max(args.heat_timeout, 900)
    print(f"[traj] stamp={args.stamp} 轨迹={order} calib={args.calib}", flush=True)
    print(f"[traj] heat→{args.heat_target}°C(≤{args.heat_timeout}s) "
          f"cool→{args.cool_target}°C(≤{args.cool_timeout}s) 基线={args.baseline}°C", flush=True)
    if args.dry_run:
        for name in order:
            kind, params = specs[name]
            print(f"  [dry-run] {name}: kind={kind} params={params}", flush=True)
        print("[traj] dry-run 结束 (未触设备)", flush=True)
        return

    # 标定扫描刻意加热 quiet 到 heat_target, quiet 守卫=目标+3; 其余硬件硬上限。
    limits = {"quiet": args.heat_target + 3.0}
    device.keep_awake()
    manifest = {"stamp": args.stamp, "heat_target_C": args.heat_target,
                "cool_target_C": args.cool_target, "baseline_C": args.baseline,
                "trajectories": []}
    try:
        for name in order:
            try:
                rec = run_trajectory(name, specs[name], args, limits)
                manifest["trajectories"].append(rec)
            except Exception as e:
                print(f"[traj] {name} 失败 (跳过, 继续下一条): {e}", flush=True)
                psc.stop_inference()
                psc.stop_load()
    finally:
        psc.stop_inference()
        psc.stop_load()
        os.makedirs(DATA, exist_ok=True)
        prefix = "perf_sweep_cal" if args.calib else "perf_traj"
        mpath = os.path.join(DATA, f"{prefix}_{args.stamp}_manifest.json")
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"\n[traj] DONE manifest → {mpath}", flush=True)
        for r in manifest["trajectories"]:
            print(f"  {r['name']:8s} start={r['start_temp_C']:.2f}°C phases={len(r['phases'])}",
                  flush=True)


if __name__ == "__main__":
    main()