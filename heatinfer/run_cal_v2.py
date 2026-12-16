"""新梯度挡位标定驱动: 0/5/10/20/40/80ms 各一条固定挡位轨迹, 统一起始板温 30.0±0.25°C.

按发热降序排列; 首条前用双核 busy-loop 预热, 之后各条由 scheduler 的
condition 阶段被动冷却回同一起始点 (paced 模式 condition 只冷却)。
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import device

ROOT = Path(__file__).resolve().parents[1]
START_TEMP = 30.0
GEARS = (0, 5, 10, 20, 40, 80)


def quiet_c():
    out = device.sh("for d in /sys/class/thermal/thermal_zone*; do "
                    "[ \"$(cat $d/type)\" = quiet_therm ] && cat $d/temp; done")
    return int(out.strip()) / 1000.


def prewarm():
    device.push_scripts()
    device.keep_awake()
    device.sh("wm dismiss-keyguard")
    proc = device.start_load([5, 6])
    due = time.monotonic() + 300
    try:
        while time.monotonic() < due:
            temp = quiet_c()
            print(f"[prewarm] T2={temp:.2f}", flush=True)
            if temp >= START_TEMP + 0.4:
                return
            time.sleep(4)
        raise RuntimeError("预热超时")
    finally:
        device.stop_load()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def done_gear(ms):
    """断点续跑: 已有完整报告的挡位直接复用。"""
    for path in sorted(ROOT.glob(f"results/pace_v2_cal{ms}_*_report.json")):
        report = json.loads(path.read_text())
        if "interrupted" not in report and report.get("config", {}).get("npu_fixed_ms") == ms:
            return path.name.removesuffix("_report.json")
    return None


def main():
    print(f"[cal] 当前 T2={quiet_c():.2f}, 目标起始 {START_TEMP}±0.25°C", flush=True)
    pending = [ms for ms in GEARS if done_gear(ms) is None]
    for ms in GEARS:
        tag = done_gear(ms)
        if tag:
            print(f"[cal] 跳过已完成 {tag}", flush=True)
    if not pending:
        print("[cal] ALL DONE", flush=True)
        return
    prewarm()
    for ms in pending:
        tag = f"pace_v2_cal{ms}_{time.strftime('%H%M%S')}"
        cmd = [sys.executable, "scheduler.py", "--tag", tag, "--mode", "npu-pace",
               "--npu-fixed-ms", str(ms), "--duration", "90", "--redline", "41.5",
               "--start-temp", str(START_TEMP), "--start-tol", "0.25",
               "--condition-timeout", "1800"]
        print(f"[cal] === {tag} ===", flush=True)
        with open(ROOT / "data" / f"{tag}_run.log", "w") as log:
            rc = subprocess.call(cmd, cwd=str(Path(__file__).resolve().parent),
                                 stdout=log, stderr=subprocess.STDOUT)
        report_path = ROOT / "results" / f"{tag}_report.json"
        if not report_path.exists():
            raise RuntimeError(f"{tag} 无报告, 运行日志:\n"
                               + (ROOT / "data" / f"{tag}_run.log").read_text()[-2000:])
        report = json.loads(report_path.read_text())
        if rc != 0 or "interrupted" in report:
            raise RuntimeError(f"{tag} 失败: rc={rc} {report.get('interrupted')}")
        qnn = report["qnn"]
        print(f"[cal] {tag} OK tokens={qnn['completed_decode_tokens']} "
              f"rpc_errors={qnn['rpc_errors']} maxT2={report['metrics']['max_T2_C']:.2f}", flush=True)
    print("[cal] ALL DONE", flush=True)


if __name__ == "__main__":
    main()