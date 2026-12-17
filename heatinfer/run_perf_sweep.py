#!/usr/bin/env python3
"""性能余量标定扫描: 加热+冷却全程记录温度节点与 CPU 频率上限。

升温段定厂商限频档的进入阈值, 冷却段定退出(迟滞释放)阈值。
 perf_probe.sh 独立 1Hz 记录, 不改 sampler.sh 列序契约。

流程:
  1. 推送并启动 perf_probe.sh
  2. heat: NPU MAX corner 满速加热到 T2≈HEAT_TARGET 或超时
  3. 停推理
  4. cool: 自然冷却到 T2≈COOL_TARGET 或超时 (继续记录)
  5. 停探针, 拉取 CSV + phases.json

输出: data/perf_sweep_<stamp>.csv, data/perf_sweep_<stamp>_phases.json
用法: python3 run_perf_sweep.py --help    # 查看参数 (不触设备)
      python3 run_perf_sweep.py           # 默认目标执行标定扫描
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
from scheduler import QNN_ROOT, PACED_BINARY, QNN_PACE_MODEL, PACED_PROMPT

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
REMOTE = "/data/local/tmp"
PROBE = f"{REMOTE}/perf_probe.sh"
RUNFLAG = f"{REMOTE}/heatinfer.perf.run"

HEAT_TARGET = 50.0
HEAT_TIMEOUT = 600
COOL_TARGET = 38.0
COOL_TIMEOUT = 900


def quiet_temp():
    # 动态按 type 解析 quiet_therm, 不写死 thermal_zone56。
    return psc.quiet_temp()


def start_probe(remote_csv):
    return psc.start_probe(remote_csv, interval=1)


def start_npu_max(timeout_s):
    cmd = (f"export LD_LIBRARY_PATH={QNN_ROOT}/qnn_libs HEATINFER_NPU_CORNER=MAX; "
           f"while :; do {PACED_BINARY} -d {QNN_ROOT} --lib-folder {QNN_ROOT}/qnn_libs "
           f"-m {QNN_PACE_MODEL} -n 240 -p {shlex.quote(PACED_PROMPT)} || exit $?; done")
    run = f"timeout -k 3s {timeout_s}s sh -c {shlex.quote(cmd)} > {REMOTE}/perf_heat.log 2>&1"
    return subprocess.Popen([device.ADB, "-s", device.SERIAL, "shell", run],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_npu():
    psc.stop_inference()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--heat-target", type=float, default=HEAT_TARGET,
                    help="加热目标 quiet °C")
    ap.add_argument("--heat-timeout", type=int, default=HEAT_TIMEOUT)
    ap.add_argument("--cool-target", type=float, default=COOL_TARGET)
    ap.add_argument("--cool-timeout", type=int, default=COOL_TIMEOUT)
    args = ap.parse_args()
    stamp = args.stamp
    tag = f"perf_sweep_{stamp}"
    remote_csv = f"{REMOTE}/heatinfer_{tag}.csv"
    print(f"[perf_sweep] 性能余量标定扫描 stamp={stamp}", flush=True)
    print(f"[perf_sweep] heat→{args.heat_target}°C (≤{args.heat_timeout}s), "
          f"cool→{args.cool_target}°C (≤{args.cool_timeout}s)", flush=True)

    device.sh("input keyevent KEYCODE_WAKEUP")
    device.sh("svc power stayon true")
    proc = start_probe(remote_csv)
    phases = []
    # 标定扫描刻意加热 quiet 到 HEAT_TARGET, 故 quiet 守卫上限=目标+3°C;
    # safety_guard 内部会钳制到独立设备边界 QUIET_DEVICE_MAX_C (与实验目标
    # 解耦); skin/cpuss/batt 用硬件硬上限 (DEFAULT_LIMITS) 防 runaway。
    limits = {"quiet": args.heat_target + 3.0}
    npu = None
    try:
        # --- heat ---
        t0 = device.device_uptime()
        print(f"[perf_sweep] heat 开始 T={quiet_temp():.1f}°C", flush=True)
        npu = start_npu_max(args.heat_timeout + 30)
        while True:
            temps = psc.read_temps()
            psc.safety_guard(temps, limits)
            t = temps["quiet"]
            if t >= args.heat_target:
                print(f"[perf_sweep] heat 达标 {t:.1f}°C", flush=True)
                break
            if device.device_uptime() - t0 >= args.heat_timeout:
                print(f"[perf_sweep] heat 超时 {t:.1f}°C", flush=True)
                break
            time.sleep(3)
        stop_npu()
        try:
            npu.wait(timeout=10)
        except subprocess.TimeoutExpired:
            npu.terminate()
        npu = None
        phases.append({"name": "heat", "start": t0, "end": device.device_uptime()})

        # --- cool ---
        t1 = device.device_uptime()
        print(f"[perf_sweep] cool 开始 T={quiet_temp():.1f}°C", flush=True)
        while True:
            temps = psc.read_temps()
            psc.safety_guard(temps, limits)
            t = temps["quiet"]
            if t <= args.cool_target:
                print(f"[perf_sweep] cool 达标 {t:.1f}°C", flush=True)
                break
            if device.device_uptime() - t1 >= args.cool_timeout:
                print(f"[perf_sweep] cool 超时 {t:.1f}°C", flush=True)
                break
            time.sleep(5)
        phases.append({"name": "cool", "start": t1, "end": device.device_uptime()})
    except RuntimeError as e:
        print(f"[perf_sweep] 安全停载: {e}", flush=True)
        stop_npu()
        if phases and phases[-1]["name"] == "heat":
            phases[-1]["end"] = device.device_uptime()
    finally:
        # --- stop & pull (无论是否触限都清理并拉取已记录数据) ---
        psc.cleanup(proc)
        os.makedirs(DATA, exist_ok=True)
        local_csv = os.path.join(DATA, f"{tag}.csv")
        device.read_file(remote_csv, local_csv)
        with open(os.path.join(DATA, f"{tag}_phases.json"), "w") as f:
            json.dump({"tag": tag, "phases": phases}, f, indent=2)
        print(f"[perf_sweep] DONE → {local_csv}, phases={phases}", flush=True)


if __name__ == "__main__":
    main()