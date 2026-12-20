#!/usr/bin/env python3
"""C3 final P1 低档授权与测量标定 runner (最终收尾计划 §4 P1)。

12 轮 = 2 场景(read/burst) × 3 独立重复 × 2 臂(fg_only/probe20), 初温 40.6°C,
每轮 90 s 测量。方法论 (与通用 run_c3_final 的区别在于预处理序列):
  1. condition_to 40.6°C (高 cap 58.72%)。
  2. 预处理: 已验证 10 ms NPU + 前台滚动加热, 自然进入 51.74% 低档
     (quiet 跨 41.11°C 转档阈值)。quiet>=41.5 红线或超时 → 放弃 (不强制锁频/
     加压/放宽保护制造低档)。
  3. 以两臂**相同的预处理退出时刻**为比较起点, 90 s 计时:
       fg_only  停推理 (publish -1 → 合作停载), 计时内不运行推理。
       probe20  受监控标定模式请求 20 ms (每 4s 续租 12s 租约)。
     probe20 只用于取得证据, 不直接加入调度白名单。
  4. 切换与实际滑动时记 cap/quiet/采用事件/帧数; 覆盖静读后首滑 + 连续滚动。
  5. 预处理不计入 90 s 测量时间。恢复观察另计。

质量规则 (§4 P1): 每场景至少 3 有效独立配对, 日志须证明动作时确处目标档;
整轮增量卡顿<=1pp、动作完成率>=99%、无新增停载。绝对流畅度目标以开发数据
锁定 (先写规则再看候选结果)。缺测维持禁用, 不重复补跑直到通过。

产物写 results/c3_final/, 标签 c3final_P1_<scene>_40.6C_r<repeat>_<arm>_<stamp>。
用法: python3 -B heatinfer/run_c3_p1.py --scene read --arm probe20 --repeat 1 --stamp cal1
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import device  # noqa: E402
import c3_calibrate_fg as cal  # noqa: E402
import c3_state as cs  # noqa: E402
import c3_policy as cp  # noqa: E402
import c3_profile as pf  # noqa: E402
import c3_final_guards as fg  # noqa: E402
import run_c3 as r3  # noqa: E402
import run_c3_final as rf  # noqa: E402
from collector import Collector  # noqa: E402
from power_model import load_csv  # noqa: E402
from scheduler import PacedQnn  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
DATA = os.path.join(ROOT, "data")
PERIOD_S = cp.CONTROL_PERIOD_S
REDLINE_C = cp.QUIET_PAUSE_C
P1_TEMP = 40.6
P1_DURATION = 90
PREPROCESS_TIMEOUT_S = 300
PREPROCESS_GEAR = 10            # 已验证预处理挡


def preprocess_to_low(col, npu, tag, scene, timeout=PREPROCESS_TIMEOUT_S):
    """10 ms NPU + 前台滚动加热, 自然进入 51.74% 低档。返回退出 uptime。

    quiet>=41.5 或超时 → RuntimeError (放弃, 不制造低档)。入低档且 quiet<41.5
    返回 (exit_uptime, exit_quiet, exit_cap)。预处理 fg 脚本独立短滚动。
    """
    col.begin_phase("preprocess")
    start = device.device_uptime()
    npu.start(timeout + 20, PREPROCESS_GEAR)
    # 后台心跳续租: 与 read_state 的阻塞 adb pull 解耦, 防偶发停滞>12s 租约到期。
    hb = rf.LeaseHeartbeat(npu, PREPROCESS_GEAR).start()
    # 预处理前台连续滚动 (加热 + 真实前台负载), 时长覆盖 timeout。
    pp_script, pp_remote, pp_local = cal.start_fg_script(
        scene, start, int(timeout), 0, tag + "_pp")
    exit_info = None
    try:
        while device.device_uptime() - start < timeout:
            q, up, cap = cal.read_state(col)
            if q >= REDLINE_C:
                raise RuntimeError(f"预处理触 quiet 红线 {q:.2f}>=41.5, 放弃")
            if pf.cap_tier(cap) == "low" and q < REDLINE_C:
                exit_info = (float(up), float(q), float(cap))
                break
            if npu.process.poll() is not None:
                raise RuntimeError("预处理 NPU 早退")
            time.sleep(1)
        if exit_info is None:
            raise RuntimeError(f"预处理未在 {timeout}s 内自然进入低档 (不制造低档)")
        return exit_info
    finally:
        hb.stop()
        # 停预处理 fg 脚本 (测量段另起新脚本)。
        try:
            pp_script.terminate()
            pp_script.wait(timeout=5)
        except Exception:
            pp_script.kill()
        col.end_phase()


def run_round_p1(arm, scene, repeat, tag, *, recovery_s=30,
                 demand_path=None):
    """单轮 P1 标定 (预处理 + 90s 配对测量)。"""
    if arm not in ("fg_only", "probe20"):
        raise ValueError(f"P1 仅 fg_only/probe20, 收到 {arm}")
    env = rf.freeze_c2.load_all()
    for name in ("sampler.sh", "c3_fg_probe.sh", "c3_fg_script.sh",
                 "load.sh", "stop_load.sh"):
        device.write_file(os.path.join(HERE, name), f"{device.REMOTE_DIR}/{name}")
    cal.lock_refresh()
    col = Collector(tag, outdir=DATA)
    col.start(interval=1, battery=False)
    start_quiet = cal.condition_to(col, P1_TEMP)
    focus = cal.launch_fg()
    fg_proc, fg_remote, fg_local = cal.start_fg_probe(tag, 1)
    power_est = cs.PowerEstimator(floor_W=0.0)
    npu = PacedQnn(device, tag, fast_loop=False)
    # 预处理: 10ms 自然进低档 (两臂相同)。
    exit_up, exit_q, exit_cap = preprocess_to_low(col, npu, tag, scene)
    # 过渡桥接续租: 预处理退出后立即续租, 避免 setup 间隙 12s 租约到期
    # (真机冒烟曾因此 pacing lease ended 早退, 记忆 0d092e89)。
    npu.publish(PREPROCESS_GEAR)
    # 测量起点 = 预处理退出时刻 (两臂相同口径)。
    device.sh(f"dumpsys gfxinfo {cal.FG_PKG} reset >/dev/null")
    control_start = device.device_uptime()
    col.begin_phase("control")
    publish_journal = []
    req_seq = 0
    if arm == "fg_only":
        npu.publish(-1)
        time.sleep(0.5)
        npu_pre_result = npu.stop()      # 停推理, 计时内无后台
        npu = None
        publish_journal.append({"seq": 0, "publish_uptime": control_start,
                                "request_ms": -1, "kind": "fg_only_stop"})
    else:  # probe20 受监控请求 20ms
        npu.publish(20)
        publish_journal.append({"seq": 0, "publish_uptime": control_start,
                                "request_ms": 20, "kind": "probe20_start"})
    # 测量段后台心跳续租 (probe20): 与 tick 的阻塞 adb 读解耦, 防租约到期早退。
    hb = rf.LeaseHeartbeat(npu, 20).start() if arm == "probe20" else None
    fg_script, act_remote, act_local = cal.start_fg_script(
        scene, control_start, P1_DURATION, 0, tag)
    gear_segments = [{"start": control_start, "end": control_start,
                      "gear": 20 if arm == "probe20" else -1}]
    seg_start = control_start
    seg_gear = 20 if arm == "probe20" else -1
    ticks = []
    next_tick = control_start + PERIOD_S
    last_uptime = -np.inf
    abort_reason = None
    interval_list = []
    prev_tick_now = control_start
    quality_mon = fg.QualityMonitor()
    npu_result = None
    cleanup_wait_s = 0.0
    control_end_uptime = control_start
    try:
        while device.device_uptime() - control_start < P1_DURATION:
            now = device.device_uptime()
            if now < next_tick - 0.05:
                time.sleep(max(0.0, next_tick - 0.05 - now))
                continue
            snap = r3._snapshot(col)
            data = load_csv(snap)
            if data["n"] < 2:
                time.sleep(0.5)
                continue
            t = data["uptime"]
            if t[-1] <= last_uptime:
                time.sleep(0.2)
                continue
            last_uptime = float(t[-1])
            interval_list.append(now - prev_tick_now)
            prev_tick_now = now
            power_est.observe(data)
            pause_quiet, abort = r3._safety_check(data)
            if abort:
                abort_reason = abort
                break
            gear_segments.append({"start": seg_start, "end": last_uptime,
                                  "gear": seg_gear})
            seg_start = last_uptime
            device.read_file(fg_remote, fg_local)
            fg_rows = r3._read_fg_rows(fg_local)
            quiet = float(data["T2"][-1])
            guards = fg.assemble_guards(fg_rows, now, last_uptime, focus,
                                        cal.FG_PKG, quiet, quality_monitor=quality_mon)
            if pause_quiet:
                guards["quiet"] = REDLINE_C
            cap_now = None
            feat = cs.assemble(snap, gear_segments, env["gear_w"], power_est, now)
            if feat:
                cap_now = feat["cap"]
            # P1 测量臂固定: fg_only=-1, probe20=20 (受监控, 统一实测保护)。
            if arm == "fg_only":
                action, reason = -1, "fg_only_no_background"
            elif pause_quiet or not guards["quality_ok"] or not guards["frame_ok"]:
                action, reason = -1, "probe20_protective_pause"
                npu.publish(-1)
            else:
                action, reason = 20, "probe20_monitored_request"
                req_seq += 1
                npu.publish(20)
                publish_journal.append({"seq": req_seq, "publish_uptime": now,
                                        "request_ms": 20, "kind": "tick"})
            tick = {"t": last_uptime, "tick_uptime": round(now, 3),
                    "rel_t": round(last_uptime - control_start, 3),
                    "quiet": round(quiet, 3),
                    "cap": round(cap_now, 3) if cap_now else None,
                    "cap_tier": pf.cap_tier(cap_now),
                    "guards": guards, "arm": arm,
                    "request_ms": action, "reason": reason,
                    "sample_age_s": guards.get("sample_age_s")}
            ticks.append(tick)
            if action != seg_gear:
                seg_gear = action
            if hb is not None:
                hb.set_gear(action)
            if npu is not None and npu.process.poll() is not None:
                abort_reason = "powerserve_early_exit"
                break
            next_tick += PERIOD_S
        # 先停心跳再合作停载, 防心跳在 -2 后又 publish 当前挡干扰 stop。
        if hb is not None:
            hb.stop()
        gear_segments.append({"start": seg_start, "end": device.device_uptime(),
                              "gear": seg_gear})
        control_end_uptime = device.device_uptime()
        if npu is not None:
            npu.publish(-1)
            time.sleep(0.5)
            npu_result = npu.stop()
            cleanup_wait_s = max(0.0, device.device_uptime() - control_end_uptime)
            if npu_result:
                npu_result["adoption"] = fg.match_adoption_events(
                    npu_result.get("events", []), publish_journal)
        # fg 脚本健壮等待: 超时不崩溃整轮, 终止并记 abort_reason (§2.2 故障清理)。
        try:
            fg_script.wait(timeout=30)
        except subprocess.TimeoutExpired:
            fg_script.terminate()
            try:
                fg_script.wait(timeout=5)
            except subprocess.TimeoutExpired:
                fg_script.kill()
            abort_reason = abort_reason or "fg_script_timeout"
        col.end_phase()
        col.begin_phase("recovery")
        rec_start = device.device_uptime()
        while device.device_uptime() - rec_start < recovery_s:
            time.sleep(1)
        col.end_phase()
    finally:
        # 任何异常都保证设备清理: 停 NPU / 停前台脚本与探针 / 停采样
        # (防 col.stop 未调用致采样器 runaway, 真机冒烟曾跑 14 分钟)。
        if hb is not None:
            hb.stop()
        device.sh(f"rm -f {cal.FG_RUNFLAG}")
        if npu is not None and npu.process is not None and npu.process.poll() is None:
            try:
                npu.publish(-2)
                npu.process.wait(timeout=17)
            except Exception:
                npu.process.terminate()
        try:
            fg_script.terminate()
            fg_script.wait(timeout=5)
        except Exception:
            try:
                fg_script.kill()
            except Exception:
                pass
        time.sleep(1.0)
        fg_proc.terminate()
        try:
            fg_proc.wait(timeout=5)
        except Exception:
            fg_proc.kill()
        csv_path, meta = col.stop()
    device.read_file(fg_remote, fg_local)
    device.read_file(act_remote, act_local)
    # 低档证据: 测量期 cap 处低档的时间占比 + 动作时确处目标档。
    low_ticks = [x for x in ticks if x.get("cap_tier") == "low"]
    report = {"tag": tag, "arm": arm, "phase": "P1", "scene": scene,
              "repeat": repeat, "init_temp_target": P1_TEMP,
              "start_quiet": round(start_quiet, 3),
              "preprocess_exit_uptime": exit_up,
              "preprocess_exit_quiet": round(exit_q, 3),
              "preprocess_exit_cap": round(exit_cap, 3),
              "duration_s": P1_DURATION, "foreground": cal.FG_PKG,
              "refresh_hz": cal.REFRESH_HZ, "focus": focus,
              "control_start_uptime": control_start,
              "control_end_uptime": control_end_uptime,
              "cleanup_wait_s": round(cleanup_wait_s, 3),
              "sampler_csv": str(csv_path), "fg_csv": fg_local,
              "actions_csv": act_local, "phases": meta["phases"],
              "npu": npu_result, "abort_reason": abort_reason,
              "gear_segments": gear_segments, "publish_journal": publish_journal,
              "low_cap_tick_fraction": round(len(low_ticks) / len(ticks), 3) if ticks else None,
              "n_low_ticks": len(low_ticks), "n_ticks": len(ticks),
              "timing": {"tick_interval_median_s": round(float(np.median(interval_list)), 3) if interval_list else None}}
    report["metrics"] = cal.round_metrics(report)
    report["decode_integrity"] = fg.decode_count_integrity(
        npu_result, control_start, control_end_uptime,
        cleanup_wait_s=cleanup_wait_s, aligned=False)
    os.makedirs(FINAL_DIR, exist_ok=True)
    with open(os.path.join(FINAL_DIR, f"{tag}_round.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(FINAL_DIR, f"{tag}_ticks.json"), "w") as f:
        json.dump(ticks, f, indent=2, ensure_ascii=False)
    print(f"[c3_p1] {tag} arm={arm} scene={scene} exit_cap={exit_cap:.2f} "
          f"low_frac={report['low_cap_tick_fraction']} "
          f"jank={report['metrics'].get('jank_pct')} "
          f"tps={report['metrics'].get('effective_tps')} abort={abort_reason}",
          flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, choices=["read", "burst"])
    ap.add_argument("--arm", required=True, choices=["fg_only", "probe20"])
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--recovery", type=int, default=30)
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    args = ap.parse_args()
    tag = f"c3final_P1_{args.scene}_40.6C_r{args.repeat:02d}_{args.arm}_{args.stamp}"
    try:
        run_round_p1(args.arm, args.scene, args.repeat, tag,
                     recovery_s=args.recovery)
    except RuntimeError as e:
        print(f"[c3_p1] {tag} 失败: {e}", flush=True)
        device.stop_load()


if __name__ == "__main__":
    main()