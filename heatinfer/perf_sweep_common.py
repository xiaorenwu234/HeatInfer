"""性能扫描/轨迹采集共享工具: 动态 thermal zone 解析 + 多传感器安全守卫 + 清理。

主机端经 adb 按 type 解析 thermal zone (复用 perf_probe.sh/sampler.sh 的 zone_path
逻辑), 不再写死 thermal_zone56。安全守卫参照 scheduler.py 的实验停载阈值
(机身/电池/CPU 热点/GPU), 触限即停推理, 防止开环扫描 runaway。
"""
import os
import subprocess
import time

import device

REMOTE = "/data/local/tmp"
RUNFLAG = f"{REMOTE}/heatinfer.perf.run"

# 默认硬安全上限 (°C)。quiet 为虚拟 quiet_therm, 标定扫描会刻意加热到较高温度,
# 故 quiet 上限由调用方按实验目标传入 (见 run_perf_sweep); skin/cpuss 为硬件保护
# 硬上限 (参照 scheduler.py#L773 T1=92)。batt: 闭环前台实验用 42°C 舒适限,
# 但开环标定扫描刻意加热会使电池达 42+, 故用 45°C 作 runaway 背停 (锂离子
# 电池安全边界远高于此, 危险阈 >60°C), 避免正常加热被误停。
DEFAULT_LIMITS = {"quiet": 45.0, "skin": 57.0, "cpuss_max": 92.0, "batt": 45.0}

# quiet 独立设备保护边界 (°C): 与实验目标 heat_target 解耦。调用方传入的
# quiet 上限 (如 heat_target+3) 会被钳制到不超过此值, 避免高 heat_target
# 实验把设备保护边界一并抬高。quiet 为虚拟节流传感器, 55°C 远高于标定
# 最深档进入阈值 (46°C), 仅作 runaway 背停。
QUIET_DEVICE_MAX_C = 55.0

# 必要安全传感器: 缺失 (None) 时终止扫描而非跳过 (盲跑失去保护);
# batt 非必需 (部分轨迹电池节点不可读, 缺失跳过)。
REQUIRED_SENSORS = ("quiet", "skin", "cpuss_max")

_ZONE_CACHE = {}


def _zone_map():
    """一次 adb 调用读取所有 thermal zone 的 type→temp(毫摄氏度) 映射。
    容忍 WSL adb.exe 瞬时 interop 错误 (Bad file descriptor), 重试几次。"""
    cmd = ('for d in /sys/class/thermal/thermal_zone*; do '
           'echo "$(cat $d/type 2>/dev/null) $(cat $d/temp 2>/dev/null)"; done')
    out = None
    for attempt in range(5):
        try:
            out = device.sh(cmd, timeout=15)
            break
        except RuntimeError:
            time.sleep(1.0 + attempt)
    if out is None:
        raise RuntimeError("thermal zone 读取连续失败")
    m = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            m[parts[0]] = int(parts[1])
    return m


def read_temps():
    """返回 {quiet, skin, cpuss_max, batt} (°C); 缺失节点为 None。
    cpuss_max 取 cpuss-0..3 最大 (厂商热点)。"""
    m = _zone_map()

    def g(name):
        v = m.get(name)
        return v / 1000.0 if v is not None else None

    cpuss = [m.get(f"cpuss-{i}") for i in range(4)]
    cpuss = [v for v in cpuss if v is not None]
    return {
        "quiet": g("quiet_therm"),
        "skin": g("skin-msm-therm"),
        "cpuss_max": max(cpuss) / 1000.0 if cpuss else None,
        "batt": g("battery"),
    }


def quiet_temp():
    return read_temps()["quiet"]


def safety_guard(temps, limits=None):
    """多传感器守卫: 任一可用传感器达到上限即抛 RuntimeError (触限停推理)。
    必要传感器 (REQUIRED_SENSORS) 缺失时同样抛错终止扫描; 非必需传感器
    (batt) 缺失跳过。quiet 上限钳制到独立设备边界 QUIET_DEVICE_MAX_C。"""
    lim = dict(DEFAULT_LIMITS)
    if limits:
        lim.update(limits)
    lim["quiet"] = min(lim["quiet"], QUIET_DEVICE_MAX_C)
    missing = [k for k in REQUIRED_SENSORS if temps.get(k) is None]
    if missing:
        raise RuntimeError("必要安全传感器缺失, 终止扫描: " + ", ".join(missing))
    bad = []
    for k, limit in lim.items():
        v = temps.get(k)
        if v is not None and v >= limit:
            bad.append(f"{k}={v:.1f}>={limit}")
    if bad:
        raise RuntimeError("触发扫描安全停载: " + ", ".join(bad))


def stop_inference():
    try:
        device.sh("pkill -f powerserve-heat-pacing 2>/dev/null || true")
    except RuntimeError:
        pass


def stop_load():
    try:
        device.sh(f"sh {REMOTE}/stop_load.sh 2>/dev/null || true")
    except RuntimeError:
        pass
    try:
        device.sh("pkill -f 'while :; do :; done' 2>/dev/null || true")
    except RuntimeError:
        pass


def stop_probe(proc):
    """删 runflag 让探针自然退出, 再收尸 adb 会话。"""
    try:
        device.sh(f"rm -f {RUNFLAG}")
    except RuntimeError:
        pass
    time.sleep(2.0)
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def start_probe(remote_csv, interval=1):
    """推送并启动 perf_probe.sh, 等待 CSV 表头出现确认启动。"""
    probe = f"{REMOTE}/perf_probe.sh"
    device.write_file(os.path.join(os.path.dirname(__file__), "perf_probe.sh"), probe)
    device.sh(f"rm -f {RUNFLAG}")
    proc = subprocess.Popen(
        [device.ADB, "-s", device.SERIAL, "shell", f"sh {probe} {remote_csv} {interval}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(80):
        time.sleep(0.5)
        try:
            head = device.sh(f"head -1 {remote_csv} 2>/dev/null")
        except RuntimeError:
            continue  # 容忍 WSL adb.exe 瞬时 interop 错误 (Bad file descriptor)
        if "uptime" in head:
            return proc
    raise RuntimeError("perf_probe did not start")


def cleanup(proc):
    """统一清理: 停推理 + 停 CPU 负载 + 停探针。供 try/finally 使用。"""
    stop_inference()
    stop_load()
    stop_probe(proc)