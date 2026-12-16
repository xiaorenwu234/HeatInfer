"""挡位表拟合: 从固定挡位标定轨迹辨识各挡等效入热功率.

用法: python3 fit_gears.py --out pace_gears --traces pace_cal0_xxx pace_cal5_xxx ...
每条轨迹须由 scheduler.py --mode npu-pace --npu-fixed-ms <ms> 完整采得
(report 无 interrupted、qnn 事件齐全)。对每个起报点, 用录制时的 theta 与
CPU/GPU EMA 功率算零 NPU 基线路径, 把 15s 末温残差投影到 NPU 单位响应上,
最小二乘解出该挡等效功率; 发布前用 load_npu_gears 校验单调性与覆盖度。
"""
import argparse
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from power_model import QNN_PACE_MODEL, load_csv, load_npu_gears
from scheduler import PACED_MODE, Scheduler, npu_path_bases

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text())


def fit_paced_gears(output_tag, tags):
    measurements = {}
    for tag in tags:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError("无效的固定挡位轨迹标签")
        report = read_json(ROOT / "results" / f"{tag}_report.json")
        qnn = report.get("qnn")
        cfg = report["config"]
        delay = cfg.get("npu_fixed_ms")
        if ("interrupted" in report or cfg.get("mode") != PACED_MODE or delay is None or not qnn
                or report.get("pace_model") != QNN_PACE_MODEL or not qnn["events"]):
            raise ValueError(f"{tag} 不是完整且已验证的固定挡位实验")
        trace = load_csv(ROOT / "data" / f"{tag}.csv")
        rows = read_json(ROOT / "results" / f"{tag}_log.json")
        phase = next(p for p in read_json(ROOT / "data" / f"{tag}_phases.json")["phases"] if p["name"] == "control")
        sch = Scheduler(read_json(ROOT / "results/dual_params.json"), cfg["redline"])
        # 用录制时的增益, 不受常量更新影响。
        sch.source_gains = np.array(report["source_gains"])
        sch.paced_cpu_gain = sch.source_gains[1]
        t, temp = trace["uptime"], trace["T2"]
        starts = [ts for ts, ms in qnn["events"] if ms == delay]
        if not starts:
            raise ValueError(f"{tag} 未观测到 QNN 执行目标挡位")
        invalid = [r["t"] for r in rows if r["pace_ms"] != delay] + [ts for ts, ms in qnn["events"] if ms != delay]
        for row in rows:
            ts = row["t"]
            end = ts + sch.horizon
            if (ts < min(starts) + 10 or end > min(phase["end"], t[-1])
                    or any(ts - 10 <= stamp <= end for stamp in invalid)):
                continue
            i, j = np.searchsorted(t, [ts, end])
            if i >= len(t) or t[i] != ts or np.any(np.diff(t[i:j + 1]) > 6):
                continue
            theta = [row["theta1"], row["theta2"]]
            state = tuple(trace[k][i] for k in ("T1", "T1g", "T2"))
            base = sch.paced_path(state, row["p_cpu_ema_W"], row["p_gpu_ema_W"], 0., theta)
            basis = npu_path_bases(sch.C2, theta[0], int(sch.horizon))
            measurements.setdefault(delay, []).append((float(np.interp(end, t, temp) - base[-1]), basis[-1, 1]))
    gears = []
    for delay, stats in sorted(measurements.items()):
        if len(stats) < 8:
            raise ValueError(f"{delay} ms 的有效标定窗口不足")
        residual, response = np.asarray(stats).T
        power = float(np.clip(residual @ response / (response @ response), 0., 24.))
        gears.append({"sleep_ms": delay, "equivalent_W": power, "n": len(stats)})
    model = {"schema": 1, "model": QNN_PACE_MODEL, "calibration_traces": tags, "gears": gears}
    path = ROOT / "results" / f"{output_tag}_npu_gears.json"
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "gears.json"
        candidate.write_text(json.dumps(model, allow_nan=False))
        load_npu_gears(candidate)
    with path.open("x") as out:
        json.dump(model, out, indent=2, allow_nan=False)
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="输出挡位表标签 (results/<out>_npu_gears.json)")
    ap.add_argument("--traces", nargs="+", required=True, help="固定挡位标定轨迹标签列表")
    args = ap.parse_args()
    fit_paced_gears(args.out, args.traces)


if __name__ == "__main__":
    main()