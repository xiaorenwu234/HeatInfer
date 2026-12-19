#!/usr/bin/env python3
"""C3 正式运行外部监督器 (计划 v2 §3.3 外部故障补跑, 不改冻结代码)。

run_c3 对两类外部瞬时故障无容忍 (adb shell 挂起 TimeoutExpired / 采样截断行
parse_tis ValueError), 单次故障即退出整 run。本监督器在 run_c3 之外自动接力:
  1. 由 base+各 attempt stamp 的 round.json 统计每个 formal 区组已完成臂数;
  2. 以 --block-filter 仅跑 **未完成区组** (整块重试, 崩溃块自动补跑), 新 stamp;
  3. 子进程退出后清理设备/本地残留采样 (sampler/probe/fg_script/runflag);
  4. 仍有未完成区组且未达最大接力次数 → 重启; 否则结束。
已完成区组不重跑; 崩溃块整块重试 (原 partial 记录保留, 合并时按槽位取舍)。
子进程经 subprocess.Popen 继承本进程 stdin (工具后台 fd), 保证 WSL adb interop。

用法 (工具后台机制, 禁 nohup):
  python3 -B heatinfer/supervise_c3.py --base formal1 --max-launches 10
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
PROTOCOL = os.path.join(ROOT, "experiments", "c3_protocol_v2.json")
PY = sys.executable
ADB = "/mnt/c/Android/platform-tools/adb.exe"
SERIAL = "10ADB3295N000B3"
LOG = os.path.join(RESULTS, "c3_supervise.log")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def formal_blocks():
    proto = json.load(open(PROTOCOL))
    return [b for b in proto["blocks"] if b["kind"] == "formal"]


def completed_arms(base, stamps):
    have = {}
    pats = [os.path.join(RESULTS, f"c3run_{base}_*_round.json")]
    pats += [os.path.join(RESULTS, f"c3run_{s}_*_round.json") for s in stamps]
    for pat in pats:
        for p in glob.glob(pat):
            d = json.load(open(p))
            have.setdefault(d.get("block_id"), set()).add(d["arm"])
    return have


def cleanup(reset_adb=True):
    """清理崩溃轮残留采样 (设备+本地), 不触碰焦点守护/监督器自身。

    设备 pkill 用括号 trick (sampler[.]sh) 避免匹配 sh -c 包装命令自身
    (旧版 'sh /data/local/tmp/sampler.sh' 会自杀致 rm/echo 不执行)。
    reset_adb: 接力间设备空闲时重启 adb server, 清除 cpu_ui 负载下挂死的
    长连接 (fg_script.wait TimeoutExpired 根因), 稳定下一接力。"""
    dev_cmd = ("pkill -f 'sampler[.]sh'; "
               "pkill -f 'c3_fg_probe[.]sh'; "
               "pkill -f 'c3_fg_script[.]sh'; "
               "pkill -f 'load[.]sh'; "
               "sh /data/local/tmp/stop_load.sh; "
               "rm -f /data/local/tmp/heatinfer.c3fg.run; echo cleaned")
    subprocess.run([ADB, "-s", SERIAL, "shell", dev_cmd],
                   capture_output=True, timeout=30)
    # 本地孤儿 adb shell (精确匹配采样命令行, pkill 默认排除自身)。
    for pat in ("shell sh /data/local/tmp/sampler.sh",
                "shell sh /data/local/tmp/c3_fg_probe.sh",
                "shell sh /data/local/tmp/c3_fg_script.sh"):
        subprocess.run(["pkill", "-f", pat], capture_output=True)
    time.sleep(2)
    if reset_adb:
        subprocess.run([ADB, "kill-server"], capture_output=True, timeout=30)
        time.sleep(1)
        subprocess.run([ADB, "start-server"], capture_output=True, timeout=30)
        subprocess.run([ADB, "-s", SERIAL, "wait-for-device"],
                       capture_output=True, timeout=60)
        log("  adb server 已重启")


def used_letters(base, stamps):
    """已占用的续跑字母 (现有 round 文件 + prior stamps), 避免 stamp 碰撞覆盖。"""
    used = set()
    for p in glob.glob(os.path.join(RESULTS, f"c3run_{base}[a-z]_*_round.json")):
        m = re.match(rf"c3run_{base}([a-z])_", os.path.basename(p))
        if m:
            used.add(m.group(1))
    for s in stamps:
        m = re.match(rf"{base}([a-z])$", s)
        if m:
            used.add(m.group(1))
    return used


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="formal1")
    ap.add_argument("--max-launches", type=int, default=10)
    ap.add_argument("--prior", nargs="*", default=["formal1r"],
                    help="已存在的续跑 stamp (计入已完成臂, 避免重跑)")
    ap.add_argument("--demand", default=os.path.join(RESULTS, "c3_demand_table_v1.json"))
    args = ap.parse_args()
    blocks = formal_blocks()
    stamps = list(args.prior)
    used = used_letters(args.base, stamps)
    letter_cursor = 0  # 从 'a' 起跳过已占用字母, 保证 stamp 唯一不覆盖原轮
    cleanup()  # 起始先清理上一崩溃残留
    for attempt in range(args.max_launches):
        have = completed_arms(args.base, stamps)
        incomplete = [b["block_id"] for b in blocks
                      if len(have.get(b["block_id"], set())) < len(b["order"])]
        if not incomplete:
            log(f"全部 {len(blocks)} 区组完成, 监督结束")
            return
        while chr(ord('a') + letter_cursor) in used:
            letter_cursor += 1
        stamp = f"{args.base}{chr(ord('a') + letter_cursor)}"
        letter_cursor += 1
        used.add(stamp[-1])
        stamps.append(stamp)
        log(f"接力#{attempt} stamp={stamp} 未完成区组={len(incomplete)}: {incomplete}")
        cmd = [PY, "-B", os.path.join(HERE, "run_c3.py"), "--kind", "formal",
               "--stamp", stamp, "--demand", args.demand,
               "--block-filter"] + incomplete
        rlog = os.path.join(RESULTS, f"c3run_{stamp}_run.log")
        with open(rlog, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            log(f"  run_c3 PID={proc.pid} log={rlog}")
            rc = proc.wait()
        tb = 0
        if os.path.exists(rlog):
            tb = open(rlog, errors="ignore").read().count("Traceback")
        n = len(glob.glob(os.path.join(RESULTS, f"c3run_{stamp}_*_round.json")))
        log(f"  run_c3 退出 rc={rc} tracebacks={tb} 本轮落盘={n}")
        cleanup()
    log(f"达最大接力次数 {args.max_launches}, 仍有未完成区组, 需人工检查")


if __name__ == "__main__":
    main()