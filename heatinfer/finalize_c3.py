#!/usr/bin/env python3
"""C3 正式运行收尾流水线 (计划 v2 §4.3/§5 第四步交付物, 非冻结)。

监督器 supervise_c3 退出 (全部区组完成或达最大接力) 后运行:
  1. merge_c3: 按 canonical 槽位合并 base+各续跑 stamp → 单一 base stamp 108 轮;
  2. eval_c3 --stamp base: §4.3 判定 (前台质量/主假设/工程比较/实时);
  3. report_c3 --stamp base: markdown 报告 + 逐轮/配对 CSV;
  4. 三场景 (read/burst/cpu_ui) 首个完整区组 headroom+m3 代表轨迹:
     按 round.json npu.device_log 拉设备 decode 日志 → plot_c3_trajectory。

用法:
  python3 -B heatinfer/finalize_c3.py --base formal1
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
PY = sys.executable
ADB = "/mnt/c/Android/platform-tools/adb.exe"
SERIAL = "10ADB3295N000B3"


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip()[-2000:], flush=True)
    if r.returncode != 0:
        print("STDERR:", r.stderr.strip()[-1500:], flush=True)
    return r.returncode


def resume_stamps(base):
    stamps = set()
    for p in glob.glob(os.path.join(RESULTS, f"c3run_{base}[a-z]_*_round.json")):
        m = re.match(rf"c3run_({base}[a-z])_", os.path.basename(p))
        if m:
            stamps.add(m.group(1))
    return sorted(stamps)


def first_block_tag(base, scene, arm):
    best = None
    for p in glob.glob(os.path.join(RESULTS, f"c3run_{base}_*_round.json")):
        d = json.load(open(p))
        if d.get("scene") != scene or d["arm"] != arm:
            continue
        bid = d.get("block_id")
        if best is None or bid < best[0]:
            best = (bid, d["tag"], d)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="formal1")
    ap.add_argument("--skip-merge", action="store_true")
    args = ap.parse_args()
    base = args.base
    if not args.skip_merge:
        rs = resume_stamps(base)
        run([PY, "-B", os.path.join(HERE, "merge_c3.py"), "--base", base,
             "--resume"] + rs)
    run([PY, "-B", os.path.join(HERE, "eval_c3.py"), "--stamp", base])
    run([PY, "-B", os.path.join(HERE, "report_c3.py"), "--stamp", base])
    # 三场景首完整区组代表轨迹 (headroom + m3)
    for scene in ("read", "burst", "cpu_ui"):
        for arm in ("headroom", "m3"):
            got = first_block_tag(base, scene, arm)
            if not got:
                print(f"[finalize] {scene}/{arm} 无轮, 跳过", flush=True)
                continue
            bid, tag, d = got
            remote = (d.get("npu") or {}).get("device_log")
            if remote:
                local = os.path.join(RESULTS, f"devlog_{tag}.log")
                subprocess.run([ADB, "-s", SERIAL, "pull", remote, local],
                               capture_output=True, timeout=60)
            run([PY, "-B", os.path.join(HERE, "plot_c3_trajectory.py"),
                 "--stamp", base, "--tag", tag])
    print("[finalize] 收尾完成", flush=True)


if __name__ == "__main__":
    main()