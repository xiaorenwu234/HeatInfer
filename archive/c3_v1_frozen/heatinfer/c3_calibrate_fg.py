"""C3 第二步前台需求标定 runner (计划 v2 §2.2)。

前台: 闲鱼信息流 (com.taobao.idlefish, 淘宝系图片重负载) + 锁定 120Hz。
控制路径: PacedQnn(fast_loop=False) 直接发布控制文件 (§2.3), 无快环/无触摸监听。
前台动作: c3_fg_script.sh 独立进程按设备时钟发出 (禁用旧周期末自动滑动)。

首批 (§2.2.2): fg_only/fixed20/fixed10 × 2 初温 (40.0/40.6°C) × 3 配对区组
  = 18 轮, 每轮 120s (60s read + 60s cpu_ui, 记录切换)。
候选: 追加 80/40/5ms 覆盖其余挡 (优先恢复挡)。
质量参照: 同脚本同初态 fg_only; 按挡位/cap/阶段汇总有效帧/卡顿率/完成动作/
  首交互及其后首秒卡顿。需求 R/B 由 eval_c3_calibration 离线汇总 (本脚本只采集)。

内容可重放性限制: 网络信息流内容随时间变化, 用每区组 fg_only 基线匹配控制;
  锁定包名/页面/刷新率/脚本/坐标, 记录数据哈希供溯源。

用法 (带 argparse, 安全):
  python3 -B heatinfer/c3_calibrate_fg.py --smoke           # 单轮短 smoke 验证
  python3 -B heatinfer/c3_calibrate_fg.py --first-batch     # 首批 18 轮
  python3 -B heatinfer/c3_calibrate_fg.py --arms fg_only fixed10 --temps 40.0 --blocks 1
"""
import argparse
import csv as _csv
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import device  # noqa: E402
from collector import Collector  # noqa: E402
from power_model import load_csv  # noqa: E402
from scheduler import PacedQnn, gfx_stats  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
FG_PKG = "com.taobao.idlefish"
FG_ACTIVITY = "com.taobao.idlefish/.maincontainer.activity.MainActivity"
REFRESH_HZ = 120.0
FG_RUNFLAG = f"{device.REMOTE_DIR}/heatinfer.c3fg.run"
INIT_CAP_PCT = 58.72


def lock_refresh():
    device.sh(f"settings put system peak_refresh_rate {REFRESH_HZ}; "
              f"settings put system min_refresh_rate {REFRESH_HZ}; "
              "settings put secure refresh_rate_mode 1")


def launch_fg():
    device.keep_awake()
    device.sh("wm dismiss-keyguard")
    # 确定性落地原生主页: force-stop 清促销状态, 直接启 MainActivity (跳过 InitActivity 路由)。
    device.sh(f"am force-stop {FG_PKG}")
    time.sleep(1.5)
    device.sh(f"am start -n {FG_ACTIVITY}", timeout=20)
    time.sleep(7)
    # dismiss 启动促销 webview 叠加层 (WebHybridActivity): BACK 回 MainActivity。
    focus = ""
    for _ in range(4):
        focus = device.sh("dumpsys window | grep 'mCurrentFocus=Window' || true").strip()
        if "MainActivity" in focus:
            break
        if FG_PKG in focus:
            device.sh("input keyevent KEYCODE_BACK")
            time.sleep(1.8)
        else:
            break
    if "MainActivity" not in focus:
        raise RuntimeError(f"前台 {FG_PKG} 未锁定 MainActivity 主页: {focus}")
    return focus


def read_state(col, wait_s=30):
    # col.start 只等表头落盘, 首行数据可能尚未写入; 轮询直到有有效 quiet。
    # 返回 (quiet°C, uptime, cpu7_cap_pct)。
    snap = os.path.join(DATA, "_c3_condition_snap.csv")
    due = time.monotonic() + wait_s
    while True:
        device.read_file(col.remote_csv, snap)
        d = load_csv(snap)
        if d["n"] > 0 and np.isfinite(d["quiet"][-1]):
            with open(snap) as f:
                r = list(_csv.DictReader(f))[-1]
            cp = (float(r["cpu7_cap"]) / float(r["cpu7_hw"]) * 100
                  if r.get("cpu7_cap") and r.get("cpu7_hw") else float("nan"))
            return float(d["quiet"][-1]), float(d["uptime"][-1]), cp
        if time.monotonic() > due:
            raise RuntimeError(f"采样首行数据未在 {wait_s}s 内就绪 (n={d['n']})")
        time.sleep(1)


def condition_to(col, target, tol=0.10, timeout=900, require_cap=INIT_CAP_PCT):
    """预热/回落到目标 quiet 窗口且 CPU7 cap 恢复到起始档 (58.72%)。
    conditioning 期间前台 force-stop: 低于窗口亮屏 + CPU 4-7 核负载加热;
    高于窗口 (或 cap 未恢复) 停载息屏散热。入窗且 cap 恢复返回实际 quiet;
    超时抛 RuntimeError (记录后排到队尾, §3.3)。"""
    col.begin_phase("condition")
    device.sh(f"am force-stop {FG_PKG}")
    device.keep_awake()
    device.sh("wm dismiss-keyguard")
    load = None
    screen_on = True
    due = time.monotonic() + timeout
    last_awake = time.monotonic()
    try:
        while True:
            q, _, cp = read_state(col)
            in_win = target - tol <= q <= target + tol
            if in_win:
                # cap 恢复只在亮屏态校验 (息屏态设备另有激进 cap 策略, 不代表控制态)。
                if not screen_on:
                    device.keep_awake()
                    device.sh("wm dismiss-keyguard")
                    screen_on = True
                    time.sleep(3)  # 等亮屏 cap 策略 settling
                    continue
                if abs(cp - require_cap) < 0.5:
                    return q
                # 亮屏入窗但 cap 未恢复: 停载等待 cap 回落 (q<41.0 应回 58.72)。
                device.stop_load()
                if load is not None and load.poll() is None:
                    load.terminate()
                load = None
                if time.monotonic() > due:
                    raise RuntimeError(
                        f"预热未在 {timeout}s 内入窗: quiet={q:.2f} cap={cp:.2f} "
                        f"目标 {target}/{require_cap}")
                time.sleep(2)
                continue
            if q < target - 0.20:
                if not screen_on:
                    device.keep_awake()
                    device.sh("wm dismiss-keyguard")
                    screen_on = True
                if load is None or load.poll() is None:
                    load = device.start_load([4, 5, 6, 7])
            else:
                # 停载息屏散热 (stayon false 确保屏灭, 加速回落)。
                device.stop_load()
                if load is not None and load.poll() is None:
                    load.terminate()
                load = None
                if screen_on:
                    pass  # 全程亮屏: 不息屏, cap 遵循亮屏 C2 表
                    screen_on = True
            if time.monotonic() - last_awake > 30:
                device.keep_awake()
                last_awake = time.monotonic()
            if time.monotonic() > due:
                raise RuntimeError(
                    f"预热未在 {timeout}s 内入窗: quiet={q:.2f} cap={cp:.2f} "
                    f"目标 {target}/{require_cap}")
            time.sleep(2)
    finally:
        device.stop_load()
        if load is not None and load.poll() is None:
            load.terminate()
        device.keep_awake()
        device.sh("wm dismiss-keyguard")
        col.end_phase()


def start_fg_probe(tag, interval=1):
    remote = f"{device.REMOTE_DIR}/heatinfer_{tag}_fg.csv"
    local = os.path.join(DATA, f"{tag}_fg.csv")
    device.sh(f"rm -f {FG_RUNFLAG}")
    proc = subprocess.Popen(
        [device.ADB, "-s", device.SERIAL, "shell",
         f"sh {device.REMOTE_DIR}/c3_fg_probe.sh {remote} {FG_PKG} {interval}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, remote, local


def start_fg_script(scene, start_uptime, duration, offset, tag, swipe_t=None):
    remote_log = f"{device.REMOTE_DIR}/heatinfer_{tag}_actions.csv"
    local_log = os.path.join(DATA, f"{tag}_actions.csv")
    # 等待 probe 就绪: 确保首滑前 gfxinfo 已有有效采样 (修复 burst 首交互帧 1/6 有效率)。
    # probe 启动后首次 dumpsys 需 1-2s, 若 fg_script 先于 probe 执行则首滑窗口无数据。
    fg_remote = f"{device.REMOTE_DIR}/heatinfer_{tag}_fg.csv"
    for _ in range(10):  # 最多等 5s
        chk = device.sh(f"test -f {FG_RUNFLAG} && "
                        f"awk -F, 'NR>1 && $5!=\"\" {{n++}} END{{print n+0}}' "
                        f"{fg_remote} 2>/dev/null || echo 0", timeout=3)
        try:
            if int(chk.strip()) >= 1:
                break
        except (ValueError, AttributeError):
            pass
        time.sleep(0.5)
    cmd = (f"sh {device.REMOTE_DIR}/c3_fg_script.sh {scene} {start_uptime:.3f} "
           f"{duration} {offset} {remote_log}")
    if swipe_t is not None:
        cmd += f" {swipe_t}"
    proc = subprocess.Popen(
        [device.ADB, "-s", device.SERIAL, "shell", cmd],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, remote_log, local_log


def run_round(arm, init_temp, scene, duration, offset, tag, recovery_s=30,
              swipe_t=None):
    """单轮引擎 (第二步标定与第三步正式共用基础)。返回报告 dict。
    arm: fg_only/fixed5/fixed10/fixed20/fixed40/fixed80。"""
    fixed_ms = {"fg_only": None, "fixed5": 5, "fixed10": 10,
                "fixed20": 20, "fixed40": 40, "fixed80": 80}[arm]
    for name in ("sampler.sh", "c3_fg_probe.sh", "c3_fg_script.sh",
                 "load.sh", "stop_load.sh"):
        device.write_file(os.path.join(HERE, name), f"{device.REMOTE_DIR}/{name}")
    lock_refresh()
    col = Collector(tag, outdir=DATA)
    col.start(interval=1, battery=False)
    # conditioning 期间前台 force-stop + 息屏散热, 避免前台自热顶高温度;
    # 入窗且 cap 恢复后再新鲜启动前台 (§3.3 起始 cap 58.72%)。
    start_quiet = condition_to(col, init_temp)
    focus = launch_fg()
    # 控制段: 重置 gfxinfo, 起前台探针 + NPU + 前台脚本。
    device.sh(f"dumpsys gfxinfo {FG_PKG} reset >/dev/null")
    # trans 场景首滑早 (1–4s), 1Hz 探针首秒窗样本不足; 用快探针 (0.2s) 保证差分。
    fg_interval = 0.2 if scene == "trans" else 1
    fg_proc, fg_remote, fg_local = start_fg_probe(tag, fg_interval)
    npu = None
    npu_result = None
    control_start = device.device_uptime()
    col.begin_phase("control")
    if fixed_ms is not None:
        npu = PacedQnn(device, tag, fast_loop=False)
        npu.start(duration, fixed_ms)
    fg_script, act_remote, act_local = start_fg_script(
        scene, control_start, duration, offset, tag, swipe_t)
    # 等待控制段结束 (按设备时钟); 固定臂每 4s 续租 12s 控制租约,
    # 否则租约到期 binary 合作停载 (rc=75), 吞吐被截断 (§2.3 单周期续租语义)。
    next_renew = control_start + 4.0
    while device.device_uptime() - control_start < duration:
        if npu is not None and device.device_uptime() >= next_renew:
            npu.publish(fixed_ms)
            next_renew += 4.0
        time.sleep(0.5)
    if npu is not None:
        npu.publish(-1)  # 先暂停, 再合作终止
        time.sleep(0.5)
        npu_result = npu.stop()
    fg_script.wait(timeout=30)
    col.end_phase()
    # 恢复观察: 前台静态 30s (不算吞吐分母)。
    col.begin_phase("recovery")
    rec_start = device.device_uptime()
    while device.device_uptime() - rec_start < recovery_s:
        time.sleep(1)
    col.end_phase()
    device.sh(f"rm -f {FG_RUNFLAG}")
    time.sleep(1.5)
    fg_proc.terminate()
    try:
        fg_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        fg_proc.kill()
    csv_path, meta = col.stop()
    device.read_file(fg_remote, fg_local)
    device.read_file(act_remote, act_local)
    report = {"tag": tag, "arm": arm, "fixed_ms": fixed_ms, "scene": scene,
              "init_temp_target": init_temp, "start_quiet": round(start_quiet, 3),
              "duration_s": duration, "phase_offset_s": offset,
              "swipe_t": swipe_t,
              "foreground": FG_PKG, "refresh_hz": REFRESH_HZ, "focus": focus,
              "control_start_uptime": control_start,
              "sampler_csv": str(csv_path), "fg_csv": fg_local,
              "actions_csv": act_local, "phases": meta["phases"],
              "npu": npu_result}
    report["metrics"] = round_metrics(report)
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"{tag}_round.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[c3_cal] {tag} arm={arm} start_quiet={start_quiet:.2f} "
          f"jank={report['metrics'].get('jank_pct')} "
          f"tps={report['metrics'].get('effective_tps')}", flush=True)
    return report


def _phase_window(phases, name):
    for p in phases:
        if p["name"] == name:
            return p["start"], p["end"]
    return None, None


def round_metrics(report):
    """按阶段汇总帧/卡顿/完成动作/首交互首秒/cap 分布/吞吐。"""
    phases = report["phases"]
    cs, ce = _phase_window(phases, "control")
    m = {}
    # 前台帧: fg probe 累计 gfx, 控制段首末差分。
    with open(report["fg_csv"]) as f:
        fg = list(_csv.DictReader(f))
    fg_ctrl = [r for r in fg if r["gfx_total"] and cs <= float(r["uptime"]) <= ce]
    if len(fg_ctrl) >= 2:
        gt0, gt1 = int(fg_ctrl[0]["gfx_total"]), int(fg_ctrl[-1]["gfx_total"])
        gj0, gj1 = int(fg_ctrl[0]["gfx_janky"]), int(fg_ctrl[-1]["gfx_janky"])
        frames, janky = gt1 - gt0, gj1 - gj0
        m["frames"] = frames
        m["janky"] = janky
        m["jank_pct"] = round(100 * janky / frames, 3) if frames > 0 else None
    else:
        m["frames"] = m["janky"] = m["jank_pct"] = None
    # 完成动作: 动作日志 swipe 计数 (计划 vs 实际)。
    with open(report["actions_csv"]) as f:
        acts = list(_csv.DictReader(f))
    swipes = [a for a in acts if a["type"] == "swipe"]
    m["swipes_completed"] = len(swipes)
    if swipes:
        first = float(swipes[0]["uptime"])
        m["first_swipe_uptime"] = first
        m["first_swipe_offset_s"] = round(first - cs, 3)
        # 首交互卡顿窗 (C3v3 Phase 5.2 修正): 探针实际间隔≈1.2s (dumpsys 开销),
        # 旧版"[first, first+1.0/1.5] 内≥2 样本"在 1Hz 下几乎总只有 1 样本→首交互
        # 帧有效率仅 1/12。改为括住首滑的两侧样本差分: base=首滑前最后一个样本,
        # end=首滑后 ≥1.0s 的第一个样本; 窗长如实记录 (first_window_s), 不假装 1s。
        pre = [r for r in fg_ctrl if float(r["uptime"]) <= first]
        post = [r for r in fg_ctrl if float(r["uptime"]) >= first + 1.0]
        base = pre[-1] if pre else (fg_ctrl[0] if fg_ctrl else None)
        end = post[0] if post else (fg_ctrl[-1] if fg_ctrl else None)
        if base is not None and end is not None and base is not end:
            df = int(end["gfx_total"]) - int(base["gfx_total"])
            dj = int(end["gfx_janky"]) - int(base["gfx_janky"])
            win = float(end["uptime"]) - float(base["uptime"])
            m["first_window_s"] = round(win, 3)
            m["first_window_n"] = sum(
                1 for r in fg_ctrl
                if float(base["uptime"]) < float(r["uptime"]) <= float(end["uptime"]))
            m["first_second_jank_pct"] = round(100 * dj / df, 3) if df > 0 else None
        else:
            m["first_window_s"] = None
            m["first_window_n"] = 0
            m["first_second_jank_pct"] = None
        # 切换时刻 (read→cpu_ui)。
        sw = [a for a in acts if a["type"] == "switch"]
        if sw:
            m["switch_uptime"] = float(sw[0]["uptime"])
            m["switch_offset_s"] = round(float(sw[0]["uptime"]) - cs, 3)
        # 动作时刻偏移误差 (实际 - 计划)。
        errs = [float(a["actual_rel_t"]) - float(a["planned_rel_t"]) for a in swipes]
        m["action_timing_err_median_s"] = round(float(np.median(errs)), 3)
        m["action_timing_err_p95_s"] = round(float(np.percentile(errs, 95)), 3)
    # cap 分布 + quiet (sampler)。
    d = load_csv(report["sampler_csv"])
    up = d["uptime"]
    ctrl_mask = (up >= cs) & (up <= ce)
    with open(report["sampler_csv"]) as f:
        raw = list(_csv.DictReader(f))
    cap = np.array([float(r["cpu7_cap"]) / float(r["cpu7_hw"]) * 100
                    for r in raw if r["cpu7_cap"] and r["cpu7_hw"]])
    cap_ctrl = cap[ctrl_mask[:len(cap)]] if len(cap) == len(up) else cap
    m["cap_pct_min"] = round(float(np.min(cap_ctrl)), 2)
    m["cap_pct_max"] = round(float(np.max(cap_ctrl)), 2)
    m["cap_pct_mean"] = round(float(np.mean(cap_ctrl)), 2)
    m["quiet_max_C"] = round(float(d["quiet"][ctrl_mask].max()), 3)
    m["quiet_start_C"] = round(float(d["quiet"][ctrl_mask][0]), 3)
    # 吞吐: 控制期完成 decode tokens / 控制期墙钟秒。
    # effective_tps 含暂停期 (公平配对比较口径: 同等时间预算内的产出)。
    # running_tps 仅计运行期 (辅助诊断: 排除暂停稀释, 反映真实解码速率)。
    npu = report.get("npu")
    if npu and ce and cs:
        toks = npu.get("completed_decode_tokens", 0)
        m["completed_tokens"] = toks
        m["effective_tps"] = round(toks / (ce - cs), 3)
        # 运行期时长: gear_segments 中 gear != -1 的段合计。
        segs = report.get("gear_segments", [])
        run_s = sum(max(0.0, min(s["end"], ce) - max(s["start"], cs))
                    for s in segs if s.get("gear", -1) != -1)
        m["running_seconds"] = round(run_s, 2)
        m["running_tps"] = round(toks / run_s, 3) if run_s > 1.0 else None
        m["npu_returncode"] = npu.get("returncode")
        m["npu_exited_early"] = npu.get("exited_early")
        m["signed_htp_runs"] = npu.get("signed_htp_runs")
        m["rpc_errors"] = npu.get("rpc_errors")
    else:
        m["completed_tokens"] = 0
        m["effective_tps"] = 0.0 if arm_is_fg_only(report) else None
        m["running_seconds"] = 0.0
        m["running_tps"] = None
    return m


def arm_is_fg_only(report):
    return report["arm"] == "fg_only"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="单轮短 smoke (60s read)")
    ap.add_argument("--first-batch", action="store_true",
                    help="首批 18 轮: fg_only/fixed20/fixed10 × 2 初温 × 3 区组")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--temps", nargs="*", type=float, default=None)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--scene", default="read_cpu_ui")
    ap.add_argument("--duration", type=int, default=120)
    ap.add_argument("--recovery", type=int, default=30)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    args = ap.parse_args()

    if args.smoke:
        rounds = [("fg_only", 40.0, "read", 60, 0)]
    elif args.first_batch:
        rounds = []
        for temp in (40.0, 40.6):
            for b in range(3):
                for arm in ("fg_only", "fixed20", "fixed10"):
                    rounds.append((arm, temp, "read_cpu_ui", 120, b % 4))
    else:
        arms = args.arms or ["fg_only"]
        temps = args.temps or [40.0]
        rounds = [(arm, t, args.scene, args.duration, b % 4)
                  for t in temps for b in range(args.blocks) for arm in arms]

    reports = []
    for i, (arm, temp, scene, dur, offset) in enumerate(rounds):
        tag = f"c3cal_{args.stamp}_{i:02d}_{arm}"
        try:
            rep = run_round(arm, temp, scene, dur, offset, tag, args.recovery)
            reports.append(rep)
        except RuntimeError as e:
            print(f"[c3_cal] {tag} 失败: {e}", flush=True)
            reports.append({"tag": tag, "arm": arm, "error": str(e)})
            device.stop_load()
    out = os.path.join(RESULTS, f"c3cal_{args.stamp}_summary.json")
    with open(out, "w") as f:
        json.dump({"rounds": reports, "n": len(reports)}, f,
                  indent=2, ensure_ascii=False)
    print(f"[c3_cal] 汇总 -> {out} ({len(reports)} 轮)")


if __name__ == "__main__":
    main()