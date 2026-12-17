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
"""
import json
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import device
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
    return int(device.sh("cat /sys/class/thermal/thermal_zone56/temp").strip()) / 1000.0


def start_probe(remote_csv):
    device.write_file(os.path.join(HERE, "perf_probe.sh"), PROBE)
    device.sh(f"rm -f {RUNFLAG}")
    proc = subprocess.Popen(
        [device.ADB, "-s", device.SERIAL, "shell", f"sh {PROBE} {remote_csv} 1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(80):
        time.sleep(0.5)
        if "uptime" in device.sh(f"head -1 {remote_csv} 2>/dev/null"):
            return proc
    raise RuntimeError("perf_probe did not start")


def start_npu_max(timeout_s):
    cmd = (f"export LD_LIBRARY_PATH={QNN_ROOT}/qnn_libs HEATINFER_NPU_CORNER=MAX; "
           f"while :; do {PACED_BINARY} -d {QNN_ROOT} --lib-folder {QNN_ROOT}/qnn_libs "
           f"-m {QNN_PACE_MODEL} -n 240 -p {shlex.quote(PACED_PROMPT)} || exit $?; done")
    run = f"timeout -k 3s {timeout_s}s sh -c {shlex.quote(cmd)} > {REMOTE}/perf_heat.log 2>&1"
    return subprocess.Popen([device.ADB, "-s", device.SERIAL, "shell", run],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_npu():
    device.sh("pkill -f powerserve-heat-pacing 2>/dev/null || true")


def main():
    stamp = time.strftime("%H%M%S")
    tag = f"perf_sweep_{stamp}"
    remote_csv = f"{REMOTE}/heatinfer_{tag}.csv"
    print(f"[perf_sweep] 性能余量标定扫描 stamp={stamp}", flush=True)
    print(f"[perf_sweep] heat→{HEAT_TARGET}°C (≤{HEAT_TIMEOUT}s), cool→{COOL_TARGET}°C (≤{COOL_TIMEOUT}s)",
          flush=True)

    device.sh("input keyevent KEYCODE_WAKEUP")
    device.sh("svc power stayon true")
    proc = start_probe(remote_csv)
    phases = []

    # --- heat ---
    t0 = device.device_uptime()
    print(f"[perf_sweep] heat 开始 T={quiet_temp():.1f}°C", flush=True)
    npu = start_npu_max(HEAT_TIMEOUT + 30)
    while True:
        t = quiet_temp()
        if t >= HEAT_TARGET:
            print(f"[perf_sweep] heat 达标 {t:.1f}°C", flush=True)
            break
        if device.device_uptime() - t0 >= HEAT_TIMEOUT:
            print(f"[perf_sweep] heat 超时 {t:.1f}°C", flush=True)
            break
        time.sleep(3)
    stop_npu()
    try:
        npu.wait(timeout=10)
    except subprocess.TimeoutExpired:
        npu.terminate()
    phases.append({"name": "heat", "start": t0, "end": device.device_uptime()})

    # --- cool ---
    t1 = device.device_uptime()
    print(f"[perf_sweep] cool 开始 T={quiet_temp():.1f}°C", flush=True)
    while True:
        t = quiet_temp()
        if t <= COOL_TARGET:
            print(f"[perf_sweep] cool 达标 {t:.1f}°C", flush=True)
            break
        if device.device_uptime() - t1 >= COOL_TIMEOUT:
            print(f"[perf_sweep] cool 超时 {t:.1f}°C", flush=True)
            break
        time.sleep(5)
    phases.append({"name": "cool", "start": t1, "end": device.device_uptime()})

    # --- stop & pull ---
    device.sh(f"rm -f {RUNFLAG}")
    time.sleep(2.5)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    os.makedirs(DATA, exist_ok=True)
    local_csv = os.path.join(DATA, f"{tag}.csv")
    device.read_file(remote_csv, local_csv)
    with open(os.path.join(DATA, f"{tag}_phases.json"), "w") as f:
        json.dump({"tag": tag, "phases": phases}, f, indent=2)
    print(f"[perf_sweep] DONE → {local_csv}, phases={phases}", flush=True)


if __name__ == "__main__":
    main()