#!/usr/bin/env python3
"""C3 final 真机 runner (最终收尾计划 §2.2/§3/§4)。

独立 final 版本, 不改 v3 冻结代码。集成 f4 修复:
  - 采样新鲜度用**当前设备 uptime** (device.device_uptime()) 减末采样时刻,
    修复 v3 传末行自身致差值恒零 (c3_final_guards.sample_freshness)。
  - 真实 quality_ok (c3_final_guards.window_quality + QualityMonitor 滞回),
    去掉 v3 恒真。
  - 各轮重建预测器与 RLS (freeze_c2.load_all), 记录控制前连续 60 s 历史。
  - 补传 power_elapsed_s (按实际采用历史跨度), 未知段标缺失。
  - PacedQnn 发布记 uptime + 请求序号; 采用事件由 c3_final_guards 匹配。
  - 所有臂 quiet>=41.5 暂停, 保留硬中止/12s 租约/-1 暂停/-2 终止/故障清理。

版本适配器 (§6): 拒绝未知臂 / 未冻结 / 越阶段运行。
臂: fg_only / m3_ref / fixed10 / strict_twin / headroom_final / probe20(P1)。
  headroom_final/strict_twin → c3_final_policy.decide_a (候选 A, 授权走 c3_profile)
  m3_ref → v3 cp.decide(arm="m3") (原 12s 严格不降档转移, 不削弱对照)
  fixed10/probe20 → 固定请求 (统一实测保护)
  fg_only → 无后台

产物写 results/c3_final/, 标签 c3final_<phase>_<scene>_<temp>C_r<repeat>_<arm>,
禁止覆盖历史同名文件。用法:
  python3 -B heatinfer/run_c3_final.py --phase P1 --scene read --repeat 1 \
      --arm probe20 --temp 40.6 --duration 90 --stamp cal1
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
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
import c3_final_policy as fp  # noqa: E402
import c3_final_guards as fg  # noqa: E402
import freeze_c2  # noqa: E402
import run_c3 as r3  # noqa: E402  (复用已验证设备 helpers)
from collector import Collector  # noqa: E402
from power_model import load_csv  # noqa: E402
from scheduler import (PacedQnn, QNN_ROOT, PACED_BINARY,  # noqa: E402
                       QNN_PACE_MODEL, PACED_PROMPT)

RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
DATA = os.path.join(ROOT, "data")
PERIOD_S = cp.CONTROL_PERIOD_S
REDLINE_C = cp.QUIET_PAUSE_C
PRE_CONTROL_HISTORY_S = 60.0    # §2.2 控制前连续 60s 历史

FINAL_ARMS = ("fg_only", "m3_ref", "fixed10", "strict_twin",
              "headroom_final", "probe20")
PHASE_ARMS = {
    "P1": ("fg_only", "probe20"),
    "P2": ("fg_only", "m3_ref", "fixed10", "strict_twin", "headroom_final"),
    "P3": ("fg_only", "m3_ref", "headroom_final", "fixed10"),
}
FIXED_REQUEST = {"fixed10": 10, "probe20": 20}
DYNAMIC_FINAL = ("headroom_final", "strict_twin")


class LeaseHeartbeat:
    """后台续租心跳 (§2.2 保护): 与主循环阻塞读解耦。

    device.read_file 超时 120s 且 rc=255 重试退避, WSL adb interop 偶发停滞
    可远超 12s 控制租约 → pacing lease ended 早退 (真机 P1 冒烟复现)。
    本心跳以 daemon 线程每 period_s 独立 npu.publish(当前挡) 续租,
    即使主循环阻塞在 adb pull 也不断租。主循环经 set_gear 更新挡位;
    暂停态 -1 同样续租 (publish 写 deadline=now+12s)。stop 后 join。
    """

    def __init__(self, npu, gear, period_s=3.0):
        self.npu = npu
        self.gear = gear
        self.period_s = period_s
        self.fixed_deadline_ms = None    # B 短租约: 重写同一绝对 deadline, 不续租
        self._stop = threading.Event()
        self._thread = None
        self.publish_count = 0
        self.last_error = None

    def _run(self):
        while not self._stop.is_set():
            try:
                if self.fixed_deadline_ms is not None:
                    _write_ctl(self.npu, self.gear, self.fixed_deadline_ms)
                else:
                    _publish(self.npu, self.gear)
                self.publish_count += 1
            except Exception as e:   # 续租失败不杀线程, 下一拍重试
                self.last_error = str(e)
            self._stop.wait(self.period_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def set_gear(self, gear):
        self.gear = gear

    def set_fixed_deadline(self, deadline_ms):
        self.fixed_deadline_ms = int(deadline_ms)

    def clear_fixed_deadline(self):
        self.fixed_deadline_ms = None

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=8)


def _write_ctl(npu, gear, deadline_ms):
    """写绝对 deadline 控制文件 (不续租; B 短租约心跳重写同值用)。

    tmp 后缀用设备 shell PID ($$) 唯一化: 心跳线程与主循环并发写同一
    .tmp 会互抢 mv 致 rc=1 早退 (bsmoke1 复现)。
    """
    device.sh(f'printf "%d %s\\n" {gear} {deadline_ms} > {npu.path}.tmp.$$ && '
              f'mv {npu.path}.tmp.$$ {npu.path}', timeout=6)


def _publish(npu, gear):
    """原子发布 12s 租约 (唯一 tmp 后缀, 防心跳/主循环并发 mv 竞争)。

    替代 npu.publish (scheduler 冻结代码共享 .tmp 路径, 单写者安全但
    本 runner 心跳+主循环双写者须唯一化)。设备侧 awk 算 deadline。
    """
    device.sh(
        f'dl=$(awk \'{{printf "%.0f", $1*1000+12000}}\' /proc/uptime); '
        f'printf "%d %s\\n" {gear} "$dl" > {npu.path}.tmp.$$ && '
        f'mv {npu.path}.tmp.$$ {npu.path}', timeout=6)


def publish_lease(npu, gear, lease_ms):
    """设备时钟计算绝对 deadline 写 ctl, 返回 deadline_s (设备 uptime 秒)。

    短租约锚定动作起点 (§3B): deadline 由设备侧 awk 在写入瞬间从 /proc/uptime
    计算, 避免 host 时钟偏差。此后心跳只重写同一 deadline, 不前移。
    """
    if lease_ms > 30000:
        raise ValueError(f"lease_ms {lease_ms} 超 binary 上限 30000")
    out = device.sh(
        f'dl=$(awk \'{{printf "%.0f", $1*1000+{lease_ms}}}\' /proc/uptime); '
        f'printf "%d %s\\n" {gear} "$dl" > {npu.path}.tmp.$$ && '
        f'mv {npu.path}.tmp.$$ {npu.path}; echo "$dl"', timeout=6)
    return int(out.strip()) / 1000.0


def _start_marker(npu, seconds, gear):
    """循环启动 binary + 设备侧 EXIT_UPTIME 标记 (B 臂用, 同 b_timing.start_capture)。

    while 循环让租约到期 (rc=75) 成为停载原因; 退出时设备时钟写 EXIT_UPTIME
    供核验停载过冲 (无 host adb 延迟)。日志每次重启覆写, 旧段须先收割。
    """
    _publish(npu, gear)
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


def _harvest_log(text):
    """从日志文本收割计数/事件 (B 重启前累积, 防覆写丢失, §2.2 计数完整性)。"""
    return {
        "tokens": sum(int(x) for x in
                      re.findall(r"decode speed \((\d+) tokens\)", text)),
        "events": [(int(t) / 1000., int(ms)) for t, ms in
                   re.findall(r"HEATINFER_PACE (\d+) (-?\d+)", text)],
        "prefill_s": [float(x) for x in
                      re.findall(r"prefill time: ([\d.eE+-]+) s", text)],
        "signed_htp_runs": text.count("signed_pd=true"),
        "rpc_errors": re.findall(
            r"(?im)^.*(?:error.*(?:fast\s*rpc|fastrpc)|fatal).*$", text),
    }


def _verify_b_expiry(npu, b_state):
    """B 强制到期核验 (§3B): rc=75 + 过期日志 + 过冲<=保守上界 + 挡位执行确认。

    返回 (rec, harvest)。任一不满足 → verified=False, runner 禁用 B 回退 A。
    挡位确认: PACE 事件在发布后出现该挡, 或候选挡==发布前挡 (同挡延续,
    无变化事件属正常)。过冲容许 -0.05s 计量误差。
    """
    log = device.sh(f"cat {npu.log} 2>/dev/null || true", timeout=12)
    h = _harvest_log(log)
    rec = {"kind": "b_expiry", "gear": b_state["gear"], "seq": b_state["seq"],
           "publish_uptime": b_state["publish_uptime"],
           "deadline_s": b_state["deadline_s"],
           "lease_ended_log": "pacing lease ended" in log}
    markers = re.findall(r"EXIT_UPTIME ([\d.]+) rc=(-?\d+)", log)
    fails = []
    if markers:
        exit_uptime, rc = float(markers[-1][0]), int(markers[-1][1])
        rec["exit_uptime"], rec["rc"] = exit_uptime, rc
        rec["overshoot_s"] = round(exit_uptime - b_state["deadline_s"], 4)
        if rc != 75:
            fails.append(f"rc={rc}!=75")
        if not (-0.05 <= rec["overshoot_s"] <= fp.B_OVERSHOOT_UB_S):
            fails.append(f"overshoot={rec['overshoot_s']} out_of_bound")
    else:
        fails.append("no_exit_uptime_marker")
    if not rec["lease_ended_log"]:
        fails.append("no_lease_ended_log")
    pub = b_state["publish_uptime"]
    gear_conf = any(g == b_state["gear"] and t >= pub - 0.5
                    for t, g in h["events"])
    if not gear_conf and b_state["gear"] == b_state["prev_gear"]:
        gear_conf = True                  # 同挡延续 (无变化事件属正常)
    rec["gear_event_confirmed"] = gear_conf
    if not gear_conf:
        fails.append("gear_execution_unconfirmed")
    rec["verified"] = not fails
    rec["fail_reason"] = ",".join(fails) if fails else None
    return rec, h


def validate_round(arm, phase, *, frozen=False, require_frozen=None):
    """版本适配器 (§6): 拒绝未知臂 / 越阶段 / 未冻结。返回 None 或抛 ValueError。

    require_frozen: 显式覆盖该阶段是否需冻结 (默认 P2/P3 需冻结, P1 标定可未冻结)。
    """
    if arm not in FINAL_ARMS:
        raise ValueError(f"未知臂 {arm} (final 仅 {FINAL_ARMS})")
    if phase not in PHASE_ARMS:
        raise ValueError(f"未知阶段 {phase} (仅 P1/P2/P3)")
    if arm not in PHASE_ARMS[phase]:
        raise ValueError(f"越阶段: 臂 {arm} 不属于 {phase} {PHASE_ARMS[phase]}")
    need = require_frozen if require_frozen is not None else (phase in ("P2", "P3"))
    if need and not frozen:
        raise ValueError(f"{phase} 须先冻结确认版 (frozen=False 拒绝运行)")
    return None


def _dispatch(arm, preds, current_gear, cap, profile, guards, env, demand_old,
              *, feat=None, power_elapsed=0.0, b_enabled=False):
    """臂分派 → (action, reason, per_gear, feasible, fallback, accelerated, ood,
    b_used, b_diag)。action 可为 int 挡位 / -1 暂停 / (g, dur_s) B 短动作元组。

    B 懒预测 (§3B 计算预算): 仅当 A 判 no_feasible_gear 且 b_enabled 时额外
    一次 cp.predict (元组候选, 独立调用——per_candidate 以 int g 为键,
    与 A 的 int 候选混传会同挡互覆)。
    """
    if arm == "fg_only":
        return -1, "fg_only_no_background", {}, [], False, False, False, False, None
    if arm in FIXED_REQUEST:
        if float(guards.get("quiet", 0.0)) >= REDLINE_C:
            return -1, "fixed_thermal_pause", {}, [], False, False, False, False, None
        return (FIXED_REQUEST[arm], "fixed_request", {}, [], False, False, False,
                False, None)
    if arm == "m3_ref":
        # 沿用 v3 严格不降档 + 原转移逻辑 (不主动削弱对照)。
        d = cp.decide("m3", preds, current_gear, cap, {}, guards,
                      horizon=cp.HORIZON_S)
        b_used, b_diag = False, None
    elif arm in DYNAMIC_FINAL:
        d = fp.decide_a(arm, preds, current_gear, cap, profile, guards,
                        horizon=cp.HORIZON_S)
        b_used, b_diag = False, None
        if (b_enabled and d["action"] == -1
                and d.get("pause_reason") == "no_feasible_gear"
                and feat is not None):
            preds_b = cp.predict(env, feat["state"], feat["history"],
                                 feat["foreground"], feat["init_cap"],
                                 candidates=[(g, fp.B_DUR_EFF_S)
                                             for g in fp.B_GEARS],
                                 horizon=fp.B_HORIZON_S,
                                 power_elapsed_s=power_elapsed)
            d = fp.decide_a_b(arm, preds, current_gear, cap, profile, guards,
                              horizon=cp.HORIZON_S, preds_b=preds_b)
            b_used, b_diag = d["b_used"], d["b"]
    else:
        raise ValueError(f"无分派逻辑: {arm}")
    pg = {g: {k: d["per_gear"][g][k] for k in ("F", "H", "min_cap",
                                               "feasible", "reason")}
          for g in cp.ONLINE_GEARS}
    return (d["action"], d["reason"], pg, d["feasible"],
            d["fallback"], d["accelerated"], d["ood"], b_used, b_diag)


def run_round_final(arm, phase, init_temp, scene, duration, offset, tag,
                    profile, *, frozen=False, recovery_s=30, swipe_t=None,
                    repeat=None, demand_path=None, b_enabled_override=None):
    """单轮 final 引擎 (集成 f4 修复 + §3B 短动作执行)。返回报告 dict。"""
    validate_round(arm, phase, frozen=frozen)
    # 各轮重建预测器与 RLS (§2.2: 不跨轮共享自适应状态)。
    env = freeze_c2.load_all()
    demand_old = pf.load_demand_dict(demand_path) if demand_path else None
    for name in ("sampler.sh", "c3_fg_probe.sh", "c3_fg_script.sh",
                 "load.sh", "stop_load.sh"):
        device.write_file(os.path.join(HERE, name), f"{device.REMOTE_DIR}/{name}")
    cal.lock_refresh()
    col = Collector(tag, outdir=DATA)
    col.start(interval=1, battery=False)
    start_quiet = cal.condition_to(col, init_temp)
    focus = cal.launch_fg()
    device.sh(f"dumpsys gfxinfo {cal.FG_PKG} reset >/dev/null")
    fg_proc, fg_remote, fg_local = cal.start_fg_probe(tag, 1)
    # 控制前连续 60s 历史 + 前台功率下界标定 (§2.2)。
    power_est = cs.PowerEstimator(floor_W=0.0)
    floor = r3.calibrate_floor(col, power_est, seconds=int(PRE_CONTROL_HISTORY_S))
    power_est.floor = floor
    gear_table = r3.c3_gear_table()
    npu = None
    npu_result = None
    control_start = device.device_uptime()
    col.begin_phase("control")
    fixed_ms = FIXED_REQUEST.get(arm)
    init_gear = fixed_ms if fixed_ms is not None else (
        None if arm == "fg_only" else gear_table[-1][0])
    current_gear = init_gear if init_gear is not None else -1
    publish_journal = []
    req_seq = 0
    # B 启用证据 (§3B): 真机时序验证全门槛通过才启用; 仅 DYNAMIC_FINAL 臂。
    b_enabled = False
    if arm in DYNAMIC_FINAL:
        try:
            bt = json.load(open(os.path.join(FINAL_DIR,
                                             "b_timing_verification.json")))
            b_enabled = bool(bt.get("decision", {}).get("b_enabled"))
        except Exception:
            b_enabled = False
    if b_enabled_override is not None:
        b_enabled = bool(b_enabled_override) and arm in DYNAMIC_FINAL
    b_state = None            # {"phase":"run",...} / {"phase":"pause","until":...}
    b_events = []
    b_disabled_reason = None
    b_accum = {"tokens": 0, "events": [], "prefill_s": [],
               "signed_htp_runs": 0, "rpc_errors": []}
    b_seg_tokens = 0          # B 段自身贡献 (到期收割 - 发布前基线, 诊断用)
    n_b_runs = n_b_restarts = 0
    hb = None
    npu_warm = True           # 非 B 臂不做热机门控 (保持原行为)
    if arm != "fg_only":
        npu = PacedQnn(device, tag, fast_loop=False)
        if arm in DYNAMIC_FINAL:
            _start_marker(npu, duration + 20, init_gear)
            npu_warm = False
        else:
            npu.start(duration + 20, init_gear)
        publish_journal.append({"seq": req_seq, "publish_uptime": control_start,
                                "request_ms": init_gear, "kind": "start"})
        # 后台心跳续租 (§2.2): 与主循环阻塞 adb 读解耦, 防停滞>12s 租约早退。
        hb = LeaseHeartbeat(npu, current_gear).start()
    fg_script, act_remote, act_local = cal.start_fg_script(
        scene, control_start, duration, offset, tag, swipe_t)
    gear_segments = []
    seg_start = control_start
    seg_gear = init_gear if init_gear is not None else -1
    ticks = []
    next_tick = control_start + PERIOD_S
    last_uptime = -np.inf
    abort_reason = None
    compute_ms_list, comm_ms_list, interval_list = [], [], []
    prev_tick_now = control_start
    quality_mon = fg.QualityMonitor()
    while device.device_uptime() - control_start < duration:
        now = device.device_uptime()
        if now < next_tick - 0.05:
            time.sleep(max(0.0, next_tick - 0.05 - now))
            continue
        tick_t0 = time.perf_counter()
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
        # f4 修复: assemble 的 now_uptime 用当前设备 uptime (非末行自身)。
        feat = cs.assemble(snap, gear_segments, env["gear_w"], power_est, now)
        device.read_file(fg_remote, fg_local)
        fg_rows = r3._read_fg_rows(fg_local)
        quiet = float(data["T2"][-1])
        # f4 修复: 真实 quality_ok + 新鲜度守卫 (now=当前设备 uptime)。
        guards = fg.assemble_guards(fg_rows, now, last_uptime, focus,
                                    cal.FG_PKG, quiet, quality_monitor=quality_mon)
        if pause_quiet:
            guards["quiet"] = REDLINE_C
        tick = {"t": last_uptime, "tick_uptime": round(now, 3),
                "rel_t": round(last_uptime - control_start, 3),
                "quiet": round(quiet, 3),
                "cap": round(feat["cap"], 3) if feat and feat["cap"] else None,
                "fg_pc": round(power_est.foreground[0], 3) if power_est.foreground else None,
                "fg_pg": round(power_est.foreground[1], 3) if power_est.foreground else None,
                "floor_W": round(floor, 3), "guards": guards, "arm": arm,
                "sample_age_s": guards.get("sample_age_s")}
        action, reason, per_gear = -1, "fg_only", {}
        feasible, fallback, accelerated, ood = [], False, False, False
        b_used, b_diag = False, None
        comp_ms = comm_ms = 0.0
        # B 热机门控: 重启后等 PACE 事件确认解码就绪, 防空发短租约到期。
        if npu is not None and not npu_warm:
            cnt = device.sh(f"grep -c HEATINFER_PACE {npu.log} 2>/dev/null || true",
                            timeout=6).strip()
            if cnt.isdigit() and int(cnt) > 0:
                npu_warm = True
        # B 执行状态机 (§3B): run 段持短租约 (只重算诊断), pause 段强制 -1。
        b_exec = None
        if b_state is not None and npu is not None:
            if b_state["phase"] == "run":
                gp = fp._guard_pause(guards)
                if pause_quiet or gp is not None:
                    # 安全早停 (始终允许): -1 暂停, 进入 >=4s 暂停段。
                    _publish(npu, -1)
                    hb.set_gear(-1)
                    hb.clear_fixed_deadline()
                    b_events.append({"kind": "b_early_stop", "t": round(now, 3),
                                     "gear": b_state["gear"],
                                     "reason": gp or "quiet_redline"})
                    gear_segments.append({"start": seg_start, "end": now,
                                          "gear": b_state["gear"]})
                    seg_start, seg_gear = now, -1
                    # 保留 B 上下文键 (gear/seq/deadline/baseline): 早停后
                    # 租约到期 rc=75 竞态仍需核验。
                    b_state.update({"phase": "pause",
                                    "until": now + fp.SHORT_PAUSE_S,
                                    "early_stop_t": now})
                    action, reason = -1, "b_early_stop"
                    b_exec = "early_stop"
                else:
                    b_exec = "hold"
            elif b_state["phase"] == "pause":
                if now < b_state["until"]:
                    action, reason = -1, "b_pause"
                    b_exec = "pause"
                else:
                    b_state = None
        if arm in ("m3_ref",) + DYNAMIC_FINAL:
            if feat is None or feat["foreground"] is None or feat["init_cap"] is None:
                if b_exec == "hold":
                    action, reason = b_state["gear"], "b_run_hold"
                elif b_exec is None:
                    action, reason = -1, "features_unavailable"
            else:
                c0 = time.perf_counter()
                # f4 修复: 补传 power_elapsed_s (实际采用历史跨度)。
                power_elapsed = max(0.0, last_uptime - control_start)
                preds = cp.predict(env, feat["state"], feat["history"],
                                   feat["foreground"], feat["init_cap"],
                                   candidates=cp.ONLINE_GEARS,
                                   power_elapsed_s=power_elapsed)
                da = _dispatch(arm, preds, current_gear, feat["cap"], profile,
                               guards, env, demand_old, feat=feat,
                               power_elapsed=power_elapsed,
                               b_enabled=b_enabled and b_disabled_reason is None)
                comp_ms = (time.perf_counter() - c0) * 1000
                if b_exec == "hold":
                    # 下一拍重算 (§3B): 仅记诊断, 不改正在执行的短租约。
                    tick["b_recompute"] = {"action": da[0], "reason": da[1]}
                    action, reason = b_state["gear"], "b_run_hold"
                    per_gear, b_diag = da[2], da[8]
                elif b_exec is None:
                    (action, reason, per_gear, feasible, fallback,
                     accelerated, ood, b_used, b_diag) = da
                else:
                    per_gear, b_diag = da[2], da[8]
                # 热机未就绪 → 本拍暂停 (不发运行挡, 含 B 短租约)。
                if not npu_warm and action != -1 and b_exec is None:
                    action, reason = -1, "npu_reloading"
                eg = action[0] if isinstance(action, tuple) else action
                if eg != current_gear:
                    env["sch"].pace_last_gear_change = last_uptime
                npu_w = dict(gear_table).get(eg, 0.0) if eg != -1 else 0.0
                pc, pg = power_est.foreground
                i_now = len(data["uptime"]) - 1
                env["sch"].observe_pace_row(data, i_now, pc, pg, npu_w,
                                            eg if eg != -1 else 80)
                tick["history"] = {k: round(feat["history"][k], 4)
                                   for k in ("slope30", "pmean30", "heat60",
                                             "z60", "t_since_stop")}
                tick["state"] = [round(x, 3) for x in feat["state"]]
                tick["power_elapsed_s"] = round(power_elapsed, 3)
                tick["rls_theta2_before"] = round(float(env["sch"].theta[1]), 4)
        else:
            if b_exec is None:
                (action, reason, per_gear, feasible, fallback, accelerated,
                 ood, b_used, b_diag) = _dispatch(arm, None, current_gear, None,
                                                profile, guards, env, demand_old)
        # 发布控制 (12s 租约续租; -1 暂停; B 短租约锚定动作起点, 心跳不续租)。
        exec_gear = action[0] if isinstance(action, tuple) else action
        if npu is not None:
            if b_exec == "hold":
                pass                        # 短租约执行中: 心跳重写同一 deadline
            elif isinstance(action, tuple):
                g, dur = action
                c1 = time.perf_counter()
                req_seq += 1
                pub_up = device.device_uptime()
                # B 段归因基线: 发布前日志 token 数 (到期收割减基线=B 段贡献,
                # 防同进程 B 前 A 段 token 误计入 B; 日志单调增, 钳 0)。
                base_log = device.sh(f"cat {npu.log} 2>/dev/null || true",
                                     timeout=12)
                baseline = _harvest_log(base_log)["tokens"]
                deadline_s = publish_lease(npu, g, int(dur * 1000))
                comm_ms = (time.perf_counter() - c1) * 1000
                hb.set_gear(g)
                hb.set_fixed_deadline(int(round(deadline_s * 1000)))
                b_state = {"phase": "run", "gear": g, "seq": req_seq,
                           "publish_uptime": pub_up, "deadline_s": deadline_s,
                           "prev_gear": current_gear, "baseline_tokens": baseline}
                n_b_runs += 1
                publish_journal.append({"seq": req_seq, "publish_uptime": pub_up,
                                        "request_ms": g, "kind": "b_short_lease",
                                        "lease_s": dur, "deadline_s": deadline_s})
                tick["b_action"] = {"gear": g, "dur_s": dur,
                                    "deadline_s": round(deadline_s, 3)}
            else:
                c1 = time.perf_counter()
                req_seq += 1
                pub_up = device.device_uptime()
                _publish(npu, action)
                comm_ms = (time.perf_counter() - c1) * 1000
                hb.set_gear(action)
                hb.clear_fixed_deadline()
                publish_journal.append({"seq": req_seq, "publish_uptime": pub_up,
                                        "request_ms": action, "kind": "tick"})
        if exec_gear != seg_gear:
            seg_gear = exec_gear
        current_gear = exec_gear
        tick.update({"request_ms": exec_gear, "reason": reason,
                     "feasible": feasible, "per_gear": per_gear,
                     "fallback": fallback, "accelerated": accelerated,
                     "ood": ood, "b_used": b_used, "b": b_diag,
                     "compute_ms": round(comp_ms, 2),
                     "comm_ms": round(comm_ms, 2),
                     "rls_theta2": round(float(env["sch"].theta[1]), 4)})
        ticks.append(tick)
        compute_ms_list.append(comp_ms)
        comm_ms_list.append(comm_ms)
        if npu is not None and npu.process.poll() is not None:
            if (b_state is not None and b_state.get("gear") is not None
                    and b_state["phase"] in ("run", "pause")):
                # B 上下文进程退出 (含早停后租约到期 rc=75 竞态): 统一核验
                # 收割重启; 核验失败 → 禁用 B 回退 A 继续本轮 (非 abort)。
                rec, h = _verify_b_expiry(npu, b_state)
                b_events.append(rec)
                b_accum["tokens"] += h["tokens"]
                b_accum["signed_htp_runs"] += h["signed_htp_runs"]
                b_accum["events"].extend(h["events"])
                b_accum["prefill_s"].extend(h["prefill_s"])
                b_accum["rpc_errors"].extend(h["rpc_errors"])
                b_seg_tokens += max(0, h["tokens"]
                                    - b_state.get("baseline_tokens", 0))
                exit_u = rec.get("exit_uptime", device.device_uptime())
                if b_state["phase"] == "run":
                    gear_segments.append({"start": seg_start, "end": exit_u,
                                          "gear": b_state["gear"]})
                    seg_start = exit_u
                seg_gear = -1
                if not rec["verified"]:
                    b_disabled_reason = b_disabled_reason or rec["fail_reason"]
                pause_until = exit_u + fp.SHORT_PAUSE_S
                if b_state.get("early_stop_t") is not None:
                    pause_until = max(pause_until,
                                      b_state["early_stop_t"] + fp.SHORT_PAUSE_S)
                b_state = {"phase": "pause", "until": pause_until}
                remaining = max(20.0, duration - (device.device_uptime()
                                                  - control_start))
                _start_marker(npu, remaining + 20, -1)
                n_b_restarts += 1
                npu_warm = False
                hb.set_gear(-1)
                hb.clear_fixed_deadline()
                current_gear = -1
            else:
                abort_reason = "powerserve_early_exit"
                break
        next_tick += PERIOD_S
    # 轮尾边界: B 短租约恰在测量窗末到期 (含早停后到期竞态, 未及下一拍
    # 核验) → 补核验; 不重启故不并入 b_accum (轮尾读同一份日志)。
    b_end_exit_ok = False
    if (npu is not None and b_state is not None
            and b_state.get("gear") is not None
            and b_state["phase"] in ("run", "pause")
            and npu.process.poll() is not None):
        rec, h = _verify_b_expiry(npu, b_state)
        b_events.append(rec)
        # 轮尾到期不重启: 日志未被覆写, 轮尾 npu.stop() 读同一份完整日志,
        # 此处不再并入 b_accum (否则 token/事件双计); 仅记 B 段归因诊断。
        b_seg_tokens += max(0, h["tokens"] - b_state.get("baseline_tokens", 0))
        if not rec["verified"]:
            b_disabled_reason = b_disabled_reason or rec["fail_reason"]
        b_end_exit_ok = rec["verified"]
        b_state = {"phase": "pause",
                   "until": rec.get("exit_uptime", 0) + fp.SHORT_PAUSE_S}
    gear_segments.append({"start": seg_start, "end": device.device_uptime(),
                          "gear": seg_gear})
    control_end_uptime = device.device_uptime()   # 180s 截止 (与清理等待分离)
    cleanup_wait_s = 0.0
    if hb is not None:
        hb.stop()                 # 合作停载前先停心跳, 防 -2 后又 publish 干扰
    if npu is not None:
        if b_state is not None and b_state["phase"] == "run":
            b_events.append({"kind": "b_round_end_stop",
                             "t": round(control_end_uptime, 3),
                             "gear": b_state["gear"]})
        _publish(npu, -1)
        time.sleep(0.5)
        npu_result = npu.stop()
        cleanup_wait_s = max(0.0, device.device_uptime() - control_end_uptime)
        if npu_result:
            # B 多段重启计数合并 (§2.2 计数完整性: 日志覆写不丢计数)。
            npu_result["completed_decode_tokens"] = (
                npu_result.get("completed_decode_tokens", 0) + b_accum["tokens"])
            npu_result["events"] = sorted(b_accum["events"]
                                          + npu_result.get("events", []))
            npu_result["prefill_s"] = (b_accum["prefill_s"]
                                       + npu_result.get("prefill_s", []))
            npu_result["signed_htp_runs"] = (npu_result.get("signed_htp_runs", 0)
                                             + b_accum["signed_htp_runs"])
            npu_result["rpc_errors"] = (b_accum["rpc_errors"]
                                        + npu_result.get("rpc_errors", []))
            npu_result["b_restarts"] = n_b_restarts
            if b_end_exit_ok:
                # 轮尾已核验的 B 强制到期属正常完成, 非早退。
                npu_result["exited_early"] = False
                npu_result["b_round_end_expiry"] = True
            # 采用事件匹配 (不跨请求重复, 续租另计)。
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
    device.sh(f"rm -f {cal.FG_RUNFLAG}")
    time.sleep(1.5)
    fg_proc.terminate()
    try:
        fg_proc.wait(timeout=5)
    except Exception:
        fg_proc.kill()
    csv_path, meta = col.stop()
    device.read_file(fg_remote, fg_local)
    device.read_file(act_remote, act_local)
    report = {"tag": tag, "arm": arm, "phase": phase, "scene": scene,
              "repeat": repeat, "init_temp_target": init_temp,
              "start_quiet": round(start_quiet, 3), "duration_s": duration,
              "phase_offset_s": offset, "swipe_t": swipe_t,
              "foreground": cal.FG_PKG, "refresh_hz": cal.REFRESH_HZ,
              "focus": focus, "control_start_uptime": control_start,
              "foreground_floor_W": round(floor, 3),
              "pre_control_history_s": PRE_CONTROL_HISTORY_S,
              "sampler_csv": str(csv_path), "fg_csv": fg_local,
              "actions_csv": act_local, "phases": meta["phases"],
              "npu": npu_result, "abort_reason": abort_reason,
              "gear_segments": gear_segments, "publish_journal": publish_journal,
              "timing": {"tick_interval_median_s": round(float(np.median(interval_list)), 3) if interval_list else None,
                         "compute_ms_p95": round(float(np.percentile(compute_ms_list, 95)), 2) if compute_ms_list else None,
                         "comm_ms_p95": round(float(np.percentile(comm_ms_list, 95)), 2) if comm_ms_list else None,
                         "n_ticks": len(ticks)}}
    report["metrics"] = cal.round_metrics(report)
    report["b"] = {"enabled": b_enabled, "disabled_reason": b_disabled_reason,
                   "n_short_runs": n_b_runs, "n_restarts": n_b_restarts,
                   "events": b_events,
                   "accumulated_tokens": b_accum["tokens"],
                   "segment_tokens": b_seg_tokens,
                   "short_run_s": fp.SHORT_RUN_S,
                   "short_pause_s": fp.SHORT_PAUSE_S,
                   "overshoot_ub_s": fp.B_OVERSHOOT_UB_S,
                   "gear_delay_ub_s": fp.B_GEAR_DELAY_UB_S}
    # decode 计数完整性 (§2.2: 未对齐则降级报完成段指标 + 尾段误差界)。
    report["control_end_uptime"] = control_end_uptime
    report["cleanup_wait_s"] = round(cleanup_wait_s, 3)
    report["decode_integrity"] = fg.decode_count_integrity(
        npu_result, control_start, control_end_uptime,
        cleanup_wait_s=cleanup_wait_s, aligned=False)
    os.makedirs(FINAL_DIR, exist_ok=True)
    with open(os.path.join(FINAL_DIR, f"{tag}_round.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(FINAL_DIR, f"{tag}_ticks.json"), "w") as f:
        json.dump(ticks, f, indent=2, ensure_ascii=False)
    print(f"[c3_final] {tag} arm={arm} phase={phase} quiet0={start_quiet:.2f} "
          f"jank={report['metrics'].get('jank_pct')} "
          f"tps={report['metrics'].get('effective_tps')} "
          f"ticks={len(ticks)} abort={abort_reason}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["P1", "P2", "P3"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--scene", default="read", choices=["read", "burst"])
    ap.add_argument("--temp", type=float, default=40.6)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--duration", type=int, default=180)
    ap.add_argument("--recovery", type=int, default=30)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--demand", default=os.path.join(RESULTS, "c3_demand_table_v2.json"))
    ap.add_argument("--frozen", action="store_true", help="P2/P3 须冻结确认版")
    ap.add_argument("--disable-b", action="store_true",
                    help="强制纯 A (冒烟/对照用; 正式 P2 候选已固定 A+B 不用)")
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    args = ap.parse_args()
    validate_round(args.arm, args.phase, frozen=args.frozen)
    profile = pf.load_profile(args.demand)
    tag = (f"c3final_{args.phase}_{args.scene}_{args.temp:.1f}C_"
           f"r{args.repeat:02d}_{args.arm}_{args.stamp}")
    try:
        run_round_final(args.arm, args.phase, args.temp, args.scene,
                        args.duration, args.offset, tag, profile,
                        frozen=args.frozen, recovery_s=args.recovery,
                        repeat=args.repeat, demand_path=args.demand,
                        b_enabled_override=False if args.disable_b else None)
    except RuntimeError as e:
        print(f"[c3_final] {tag} 失败: {e}", flush=True)
        device.stop_load()


if __name__ == "__main__":
    main()