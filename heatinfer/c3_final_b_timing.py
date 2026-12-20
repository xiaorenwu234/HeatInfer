#!/usr/bin/env python3
"""C3 final 候选 B 真机时序验证 (最终收尾计划 §3B / D2)。

B (短时运行 8s 暂停 4s) 启用的硬性前提, 逐项真机证明:
  1. 设备端按 uptime 强制到期暂停: 发布短租约 (8s, <binary 30s 上限) 后**不再续租**,
     paced binary 须在 deadline 到期后合作停载 (rc=75, 日志 "pacing lease ended")。
  2. 停载延迟有界: 从**设备侧** EXIT_UPTIME 减 deadline 得 overshoot (无 host adb 延迟),
     取实测上界构造保守前缀 (§3B "按开发端实测延迟上界构造保守前缀")。
  3. 旧挡执行延迟有界: 发布挡位切换 → 日志 HEATINFER_PACE 事件时间戳 - 设备侧写入时刻。
  4. 附加模型不超计算预算: 离线测 decide_a 选挡路径 per-call 耗时 P95 (B 短动作热预测
     复用 cp.predict, 与 A 同, 附加计算仅授权/选挡)。

任一不满足 → 禁用 B 回退 A (§3B)。全部满足 → 候选可升级为 A+B。
**须待 P1 批量完成、设备空闲后运行** (独占设备)。WSL 后台务必 < /dev/null。
用法: python3 -B heatinfer/c3_final_b_timing.py [--trials 3] [--stamp bt1]
输出: results/c3_final/b_timing_verification.json
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
sys.path.insert(0, HERE)
import device  # noqa: E402
import c3_final_policy as fp  # noqa: E402
import c3_profile as pf  # noqa: E402
import run_c3_final as rf  # noqa: E402  (复用 LeaseHeartbeat)
from scheduler import (PacedQnn, QNN_ROOT, PACED_BINARY,  # noqa: E402
                       QNN_PACE_MODEL, PACED_PROMPT)

SHORT_RUN_S = 8.0
B_GEARS = (10, 20)
LEASE_MAX_MS = 30000          # binary pace_sample 校验上限 (deadline-now>30000 即过期)
OVERSHOOT_MAX_S = 1.0         # 停载延迟保守上界门槛 (睡眠步<=20ms + 一个 token forward)
GEAR_DELAY_MAX_S = 1.5        # 旧挡执行延迟门槛
COMPUTE_BUDGET_MS = 100.0     # 附加选挡模型 per-call P95 预算 (沿用 C3 模型预算)


def publish_lease(npu, gear, lease_ms):
    """设备时钟计算绝对 deadline 写 ctl, 返回 deadline_s (设备 uptime 秒)。

    deadline 由设备侧 awk 在写入瞬间从 /proc/uptime 计算, 避免 host 时钟偏差。
    写入时刻 = deadline_s - lease_ms/1000 (同一设备时钟瞬间)。
    """
    if lease_ms > LEASE_MAX_MS:
        raise ValueError(f"lease_ms {lease_ms} 超 binary 上限 {LEASE_MAX_MS}")
    out = device.sh(
        f'dl=$(awk \'{{printf "%.0f", $1*1000+{lease_ms}}}\' /proc/uptime); '
        f'printf "%d %s\\n" {gear} "$dl" > {npu.path}.tmp && '
        f'mv {npu.path}.tmp {npu.path}; echo "$dl"', timeout=6)
    return int(out.strip()) / 1000.0


def start_capture(npu, seconds, gear):
    """循环启动 binary (同生产 PacedQnn.start), 设备侧记录退出 uptime 与 rc。

    单会话 -n 240 会在 ~6s 内正常完成 (rc=0) 早于 8s 租约到期, 无法验证
    强制到期; 故用 while 循环持续运行, 租约到期 binary 抛错 rc=75 才 break,
    记录 EXIT_UPTIME (设备时钟) 供测停载过冲。"""
    npu.publish(gear)                       # 初始 12s 租约 (加载期由心跳续租)
    binary = (f'{PACED_BINARY} -d {QNN_ROOT} --lib-folder {QNN_ROOT}/qnn_libs '
              f'-m {QNN_PACE_MODEL} -n 240 -p {shlex.quote(PACED_PROMPT)}')
    inner = (f'while :; do {binary}; rc=$?; [ "$rc" -ne 0 ] && break; done; '
             f'printf "EXIT_UPTIME %s rc=%s\\n" '
             f'"$(awk \'{{print $1}}\' /proc/uptime)" "$rc" >&2; exit $rc')
    run = (f'export HEATINFER_PACE_FILE={npu.path} '
           f'LD_LIBRARY_PATH={QNN_ROOT}/qnn_libs; '
           f'timeout -k 3s {seconds + 10}s sh -c {shlex.quote(inner)} '
           f'> {npu.log} 2>&1')
    npu.process = subprocess.Popen(
        [device.ADB, "-s", device.SERIAL, "shell", run],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_log(npu):
    return device.sh(f'cat {npu.log} 2>/dev/null || true', timeout=12)


def wait_running(npu, gear, timeout=45):
    """轮询日志出现该挡 HEATINFER_PACE 事件 (模型加载完成并开始解码)。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if npu.process.poll() is not None:
            return False                    # 加载期早退
        log = read_log(npu)
        if re.search(rf"HEATINFER_PACE \d+ {gear}\b", log):
            return True
        time.sleep(2.0)
    return False


def forced_expiry_trial(gear, lease_s, tag):
    """短租约强制到期试验: 加载运行后续租停, 发 8s 租约不再续, 测设备侧停载过冲。"""
    npu = PacedQnn(device, tag, fast_loop=False)
    start_capture(npu, lease_s + 45, gear)
    hb = rf.LeaseHeartbeat(npu, gear, period_s=3.0).start()
    rec = {"gear": gear, "lease_s": lease_s, "tag": tag}
    try:
        running = wait_running(npu, gear, timeout=45)
        rec["running_confirmed"] = running
        if not running:
            rec["abort"] = "not_running_before_lease"
            return rec
        time.sleep(3.0)                     # 稳定运行几秒再切断续租
        hb.stop()
        deadline_s = publish_lease(npu, gear, int(lease_s * 1000))
        rec["deadline_s"] = deadline_s
        try:
            npu.process.wait(timeout=lease_s + 25)
        except subprocess.TimeoutExpired:
            npu.process.terminate()
            npu.process.wait(timeout=5)
            rec["abort"] = "no_exit_after_lease"
            return rec
        log = read_log(npu)
        m = re.search(r"EXIT_UPTIME ([\d.]+) rc=(-?\d+)", log)
        rec["lease_ended_log"] = "pacing lease ended" in log
        if m:
            exit_uptime = float(m.group(1))
            rc = int(m.group(2))
            rec["exit_uptime"] = exit_uptime
            rec["rc"] = rc
            rec["overshoot_s"] = round(exit_uptime - deadline_s, 4)
        else:
            rec["abort"] = "no_exit_uptime_marker"
        rec["pace_events"] = re.findall(r"HEATINFER_PACE (\d+) (-?\d+)", log)[-6:]
    finally:
        hb.stop()
        try:
            if npu.process.poll() is None:
                npu.publish(-2)
                npu.process.wait(timeout=17)
        except Exception:
            npu.process.terminate()
    return rec


def gear_change_delay_trial(tag):
    """旧挡执行延迟: 运行 10ms 中切 20ms, 测 PACE 事件时间戳 - 设备侧写入时刻。"""
    npu = PacedQnn(device, tag, fast_loop=False)
    start_capture(npu, 70, 10)
    hb = rf.LeaseHeartbeat(npu, 10, period_s=3.0).start()
    rec = {"tag": tag, "from": 10, "to": 20}
    try:
        if not wait_running(npu, 10, timeout=45):
            rec["abort"] = "not_running"
            return rec
        time.sleep(2.0)
        hb.stop()                           # 停心跳, 单次受控发布
        dl = publish_lease(npu, 20, 12000)
        write_uptime = dl - 12.0            # 设备侧写入时刻
        rec["write_uptime"] = write_uptime
        time.sleep(3.0)
        log = read_log(npu)
        evts = [(int(t) / 1000.0, int(g))
                for t, g in re.findall(r"HEATINFER_PACE (\d+) (-?\d+)", log)]
        after = [t for t, g in evts if g == 20 and t >= write_uptime - 0.5]
        if after:
            rec["change_event_uptime"] = after[0]
            rec["gear_delay_s"] = round(after[0] - write_uptime, 4)
        else:
            rec["abort"] = "no_gear20_event"
        rec["pace_events"] = evts[-6:]
    finally:
        hb.stop()
        try:
            if npu.process.poll() is None:
                npu.publish(-2)
                npu.process.wait(timeout=17)
        except Exception:
            npu.process.terminate()
    return rec


def measure_compute_budget(profile, n=200):
    """离线测 decide_a 选挡路径 per-call 耗时 (附加授权/选挡模型计算预算)。"""
    import c3_final_replay as rp
    rounds = rp.load_ticks("c3run_v3pilot_*_headroom_ticks.json")
    ticks = [t for _, ts in rounds for t in ts if "state" in t]
    if not ticks:
        return {"n": 0, "p95_ms": None}
    import c3_final_ab as ab
    times = []
    for i in range(n):
        t = ticks[i % len(ticks)]
        preds = ab.reconstruct_preds_final(t)
        guards = t.get("guards", {})
        t0 = time.perf_counter()
        fp.decide_a("headroom_final", preds, 10, t.get("cap"), profile,
                    guards, horizon=rp.HORIZON)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p95 = times[int(0.95 * (len(times) - 1))]
    return {"n": len(times), "p95_ms": round(p95, 4),
            "max_ms": round(times[-1], 4), "budget_ms": COMPUTE_BUDGET_MS,
            "within_budget": p95 <= COMPUTE_BUDGET_MS}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=3, help="每挡强制到期试验次数")
    ap.add_argument("--lease-s", type=float, default=SHORT_RUN_S)
    ap.add_argument("--stamp", default="bt1")
    ap.add_argument("--out", default=os.path.join(FINAL_DIR,
                                                  "b_timing_verification.json"))
    args = ap.parse_args()
    os.makedirs(FINAL_DIR, exist_ok=True)
    device.keep_awake()
    profile = pf.load_profile(os.path.join(RESULTS, "c3_demand_table_v2.json"))

    expiry = []
    for g in B_GEARS:
        for i in range(args.trials):
            tag = f"btiming_{args.stamp}_g{g}_t{i+1}"
            print(f"[b_timing] 强制到期 gear={g} trial={i+1} lease={args.lease_s}s",
                  flush=True)
            rec = forced_expiry_trial(g, args.lease_s, tag)
            print(f"  -> {rec}", flush=True)
            expiry.append(rec)
            time.sleep(5.0)                 # 散热间隔

    gear_delay = []
    for i in range(2):
        tag = f"btiming_{args.stamp}_gd{i+1}"
        print(f"[b_timing] 旧挡延迟 trial={i+1}", flush=True)
        rec = gear_change_delay_trial(tag)
        print(f"  -> {rec}", flush=True)
        gear_delay.append(rec)
        time.sleep(5.0)

    compute = measure_compute_budget(profile)

    # 判定 (§3B): 全部强制到期试验 rc=75 + 过期日志 + overshoot 有界; 旧挡延迟有界; 计算预算内。
    ok_expiry = [r for r in expiry if r.get("rc") == 75
                 and r.get("lease_ended_log") and "overshoot_s" in r]
    overshoots = [r["overshoot_s"] for r in ok_expiry]
    delays = [r["gear_delay_s"] for r in gear_delay if "gear_delay_s" in r]
    all_expiry_ok = (len(ok_expiry) == len(expiry) and len(expiry) > 0
                     and max(overshoots) <= OVERSHOOT_MAX_S)
    gear_delay_ok = bool(delays) and max(delays) <= GEAR_DELAY_MAX_S
    compute_ok = bool(compute.get("within_budget"))
    b_enabled = all_expiry_ok and gear_delay_ok and compute_ok
    result = {
        "stamp": args.stamp, "lease_s": args.lease_s,
        "short_run_s": SHORT_RUN_S, "short_pause_s": 4.0,
        "forced_expiry": expiry,
        "gear_change_delay": gear_delay,
        "compute_budget": compute,
        "gates": {
            "forced_expiry_all_rc75_log_verified": len(ok_expiry) == len(expiry),
            "overshoot_max_s": max(overshoots) if overshoots else None,
            "overshoot_bound_s": OVERSHOOT_MAX_S,
            "overshoot_bounded": all_expiry_ok,
            "gear_delay_max_s": max(delays) if delays else None,
            "gear_delay_bound_s": GEAR_DELAY_MAX_S,
            "gear_delay_bounded": gear_delay_ok,
            "compute_within_budget": compute_ok,
        },
        "decision": {
            "b_enabled": b_enabled,
            "selected_candidate": "A+B" if b_enabled else "A",
            "rationale": ("全部 §3B 时序门槛满足, B 可启用 (8s 运行/4s 暂停, "
                          f"停载延迟上界 {max(overshoots) if overshoots else None}s)"
                          if b_enabled else
                          "任一 §3B 时序门槛未满足, 禁用 B 回退 A; "
                          "唯一候选在 P2 筛选前固定, 不在同批挑最高分版本。"),
            "conservative_prefix_overshoot_s": max(overshoots) if overshoots else None,
        },
    }
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"[b_timing] 强制到期 ok={len(ok_expiry)}/{len(expiry)} "
          f"overshoot_max={result['gates']['overshoot_max_s']}s "
          f"gear_delay_max={result['gates']['gear_delay_max_s']}s "
          f"compute_p95={compute.get('p95_ms')}ms", flush=True)
    print(f"[b_timing] B enabled={b_enabled} → 候选 "
          f"{result['decision']['selected_candidate']}; → {args.out}", flush=True)


if __name__ == "__main__":
    main()