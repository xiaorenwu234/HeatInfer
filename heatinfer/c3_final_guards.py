#!/usr/bin/env python3
"""C3 final 时间新鲜度 / 前台质量 / 保护守卫 (最终收尾计划 §2.2)。

修复 v3 run_c3/c3_state 的两处语义缺陷, 供 final runner 调用 (v3 冻结代码不改):
  1. 采样新鲜度: v3 run_c3 把末行自身 uptime 当 now 传入 c3_state.assemble,
     使 now - t[-1] 恒零, 停滞守卫永不触发。本版要求 now_uptime = **当前设备
     uptime** (device.device_uptime()), 与末采样时刻分开, 差值才有意义。
  2. quality_ok 恒真: v3 run_c3 L200 硬置 True。本版用已完成窗口的有效帧、
     卡顿增量、焦点、刷新率按 4 s 同周期真实检查; 充分样本下越界暂停,
     恢复要求连续两个有效窗口达标 (滞回)。

保护路径 (§2.2 开始筛选条件): 过期 / 倒退 / 错焦点 / 读数失效 / 空帧 /
未确认动作均有明确暂停原因。纯函数 + 状态监视器, 不触设备, 可故障注入测试。

质量阈值 (MIN_FRAMES / JANK_CAP_PP) 为**临时默认**, 须按 P1 独立前台对照
标定后锁定 (§4 P1 "以开发数据锁定绝对流畅度目标, 先写规则再看候选结果")。
"""
import math

PERIOD_S = 4.0                  # 控制拍周期 (与 c3_policy.CONTROL_PERIOD_S 同)
SAMPLE_STALE_TOL_S = 5.0        # 热采样停滞阈值 (c3_state.assemble 同口径)
FG_STALE_TOL_S = 3.0            # 前台探针新鲜度阈值 (c3_state.frame_guards 同)
QUIET_PAUSE_C = 41.5            # 温度红线 (独立热保护)
REFRESH_HZ = 120.0
REFRESH_TOL_HZ = 5.0
# 临时质量阈值 (P1 标定后锁定; 先写规则再看候选结果)。
MIN_FRAMES_PER_WINDOW = 30      # 每窗口最低有效帧样本数
JANK_CAP_PP = 2.0               # 绝对卡顿上限 (百分点); 0.5/2 仅敏感性分析
RECOVERY_WINDOWS = 2            # 恢复需连续达标窗口数


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def sample_freshness(now_uptime, last_sample_uptime,
                     stale_tol_s=SAMPLE_STALE_TOL_S):
    """热采样新鲜度 (修复恒零 bug)。返回 (ok, reason, age_s)。

    now_uptime 必须是当前设备 uptime, last_sample_uptime 是 CSV 末行时刻。
    age = now - last: >stale_tol → 过期; < -stale_tol → 倒退 (时钟异常);
    否则新鲜。now/last 非有限 → 读数失效。
    """
    now, last = _f(now_uptime), _f(last_sample_uptime)
    if now is None or last is None:
        return False, "sample_invalid", None
    age = now - last
    if age > stale_tol_s:
        return False, "sample_stale", age
    if age < -stale_tol_s:
        return False, "sample_regressed", age
    return True, "ok", age


def fg_recent_rows(fg_rows, now_uptime, stale_tol_s=FG_STALE_TOL_S):
    """取新鲜前台探针行 (uptime 在 [now-stale_tol, now])。"""
    now = _f(now_uptime)
    if now is None:
        return []
    out = []
    for r in fg_rows:
        u = _f(r.get("uptime"))
        if u is None:
            continue
        if now - stale_tol_s <= u <= now + 0.5:
            out.append(r)
    return out


def window_quality(fg_rows, now_uptime, expected_pkg, *,
                   period_s=PERIOD_S, min_frames=MIN_FRAMES_PER_WINDOW,
                   jank_cap_pp=JANK_CAP_PP):
    """已完成 4 s 窗口的前台质量 (真实 quality_ok, 非恒真)。

    用窗口内焦点命中行的累计 gfx_total/gfx_janky 差分得增量:
      valid_frames = gfx_total 增量; jank_pct = gfx_janky 增量 / valid_frames。
    quality_ok = 焦点命中 且 刷新率达标 且 valid_frames>=min_frames 且
      jank_pct<=jank_cap_pp。样本不足 (valid_frames<min_frames) 时 quality_ok
      置 None (不充分, 不据此暂停也不据此放行, 由监视器累积)。
    返回 {quality_ok, jank_pct, valid_frames, focus_ok, refresh_ok, reason}。
    """
    now = _f(now_uptime)
    rows = fg_recent_rows(fg_rows, now, stale_tol_s=period_s + FG_STALE_TOL_S)
    win = [r for r in rows
           if now - period_s <= (_f(r.get("uptime")) or -1e9) <= now + 0.5]
    focus_rows = [r for r in win if r.get("focus_ok") == "1"
                  and r.get("fg_pkg") == expected_pkg]
    focus_ok = len(focus_rows) > 0
    rh = None
    for r in reversed(win):
        v = _f(r.get("refresh_hz"))
        if v is not None:
            rh = v
            break
    refresh_ok = rh is not None and abs(rh - REFRESH_HZ) <= REFRESH_TOL_HZ
    # 累计计数器差分 (取窗口内首末有效 gfx 行)。
    gfx = [( _f(r.get("uptime")), _f(r.get("gfx_total")), _f(r.get("gfx_janky")))
           for r in focus_rows]
    gfx = [(u, t, j) for (u, t, j) in gfx if t is not None and j is not None]
    valid_frames = jank_pct = None
    if len(gfx) >= 2:
        gfx.sort(key=lambda x: x[0])
        dt = gfx[-1][1] - gfx[0][1]
        dj = gfx[-1][2] - gfx[0][2]
        if dt > 0 and dj >= 0:
            valid_frames = int(dt)
            jank_pct = dj / dt * 100.0
    if not focus_ok:
        return {"quality_ok": False, "jank_pct": jank_pct,
                "valid_frames": valid_frames, "focus_ok": False,
                "refresh_ok": refresh_ok, "reason": "focus_lost"}
    if not refresh_ok:
        return {"quality_ok": False, "jank_pct": jank_pct,
                "valid_frames": valid_frames, "focus_ok": True,
                "refresh_ok": False, "reason": "refresh_mismatch"}
    if valid_frames is None or valid_frames < min_frames:
        return {"quality_ok": None, "jank_pct": jank_pct,
                "valid_frames": valid_frames, "focus_ok": True,
                "refresh_ok": True, "reason": "insufficient_frames"}
    ok = jank_pct <= jank_cap_pp
    return {"quality_ok": ok, "jank_pct": jank_pct,
            "valid_frames": valid_frames, "focus_ok": True,
            "refresh_ok": True,
            "reason": "ok" if ok else "jank_over_cap"}


class QualityMonitor:
    """前台质量滞回监视器 (§2.2: 越界暂停, 恢复需连续两窗口达标)。

    每拍喂入 window_quality 结果。充分样本下越界 → 立即 quality_ok=False;
    恢复需连续 RECOVERY_WINDOWS 个达标窗口。样本不足保持上一状态 (不暂停)。
    采集故障 (focus_lost/refresh_mismatch) 直接暂停。
    """

    def __init__(self, recovery_windows=RECOVERY_WINDOWS):
        self.recovery_windows = recovery_windows
        self._good_streak = 0
        self._paused = False
        self.last_reason = "init"

    def update(self, wq):
        ok = wq.get("quality_ok")
        reason = wq.get("reason")
        self.last_reason = reason
        if ok is False:
            self._paused = True
            self._good_streak = 0
            return False
        if ok is None:
            # 样本不足: 保持上一状态 (采集故障已在 ok=False 处理)。
            return not self._paused
        # ok is True
        self._good_streak += 1
        if self._paused and self._good_streak >= self.recovery_windows:
            self._paused = False
        return not self._paused

    @property
    def paused(self):
        return self._paused


def assemble_guards(fg_rows, now_uptime, last_sample_uptime, focus_pkg,
                    expected_pkg, quiet, *, quality_monitor=None,
                    switch_confirmed=True, period_s=PERIOD_S):
    """装配 final 完整守卫 dict (供 c3_final_policy.decide_a / v3 decide)。

    合并: 焦点已知 / 切换确认 / 帧采集有效 / 真实 quality_ok / 采样新鲜度 /
    quiet 红线。任一保护触发 → 对应布尔 False, decide 暂停。
    now_uptime = 当前设备 uptime (非末行自身), 修复新鲜度恒零。
    """
    import c3_state as cs
    base = cs.frame_guards(fg_rows, now_uptime, focus_pkg, expected_pkg,
                           stale_tol_s=FG_STALE_TOL_S)
    fresh, fresh_reason, age = sample_freshness(now_uptime, last_sample_uptime)
    wq = window_quality(fg_rows, now_uptime, expected_pkg, period_s=period_s)
    if quality_monitor is not None:
        quality_ok = quality_monitor.update(wq)
    else:
        quality_ok = wq["quality_ok"]
        if quality_ok is None:
            quality_ok = True   # 无监视器且样本不足: 不据此暂停 (保守由帧采集门控)
    guards = {
        "foreground_known": bool(base["foreground_known"] and fresh),
        "switch_confirmed": bool(base["switch_confirmed"] and switch_confirmed),
        "frame_ok": bool(base["frame_ok"] and fresh),
        "quality_ok": bool(quality_ok),
        "quiet": float(quiet) if _f(quiet) is not None else QUIET_PAUSE_C,
        "refresh_hz": base.get("refresh_hz"),
        "focus_ok": base.get("focus_ok"),
        "fg_pkg": base.get("fg_pkg"),
        "sample_age_s": age,
        "sample_fresh_reason": fresh_reason,
        "quality_reason": wq["reason"],
        "jank_pct": wq["jank_pct"],
        "valid_frames": wq["valid_frames"],
    }
    return guards


def match_adoption_events(events, requests, *, lease_s=12.0):
    """PacedQnn 采用事件匹配 (§2.2: 只匹配变化事件, 不跨请求重复使用)。

    events: [(uptime_s, sleep_ms)] 设备 HEATINFER_PACE 日志 (升序)。
    requests: [{"seq", "publish_uptime", "request_ms"}] 主机发布记录 (升序)。
    每个请求最多消费一个**变化**采用事件 (sleep_ms != 上一生效挡), 且事件
    uptime 须 >= publish_uptime (因果) 且在租约窗内。稳定续租 (同挡) 另计,
    不当新采用。未确认请求 → effective=None (保守按仍可能在原挡)。
    返回 [{seq, request_ms, effective_ms, adopt_uptime, confirmed, renewal}]。
    """
    ev = sorted(events, key=lambda x: x[0])
    ei = 0
    last_effective = None
    out = []
    for req in sorted(requests, key=lambda r: r["publish_uptime"]):
        pub = req["publish_uptime"]
        target = req["request_ms"]
        adopt = None
        # 推进到 publish 之后的事件; 跳过纯续租 (同挡且非目标变化)。
        while ei < len(ev) and ev[ei][0] < pub:
            ei += 1
        j = ei
        while j < len(ev) and ev[j][0] <= pub + lease_s:
            t, ms = ev[j]
            if ms == target and ms != last_effective:
                adopt = (t, ms)
                ei = j + 1          # 消费, 不跨请求重复使用
                break
            j += 1
        renewal = False
        if adopt is None:
            # 同挡续租 (稳定运行): 事件存在但挡位未变。
            renewal = any(ms == target and t >= pub for t, ms in ev
                          if pub <= t <= pub + lease_s)
        effective = adopt[1] if adopt else (target if renewal else None)
        confirmed = adopt is not None
        if confirmed:
            last_effective = effective
        out.append({"seq": req.get("seq"), "request_ms": target,
                    "effective_ms": effective,
                    "adopt_uptime": adopt[0] if adopt else None,
                    "confirmed": confirmed, "renewal": renewal})
    return out


# 吞吐先验 (tok/s, c3_policy.TPS_PRIOR 同口径): 仅用于尾段误差界估算。
_TPS_PRIOR_MAX = 31.87          # 10 ms 最快在线挡 (5 ms 不上线)


def decode_count_integrity(npu, control_start, control_end, *,
                           cleanup_wait_s=0.0, aligned=False,
                           prefill_s=None):
    """decode 计数完整性 (§2.2: 不用旧段数冒充逐 token 增益)。

    npu: PacedQnn.stop 结果 (completed_decode_tokens / events / prefill_s)。
    completed_decode_tokens 来自 "decode speed (N tokens)" 日志段求和,
    已排除 prefill (prefill time 单独解析)。但段求和**未按设备 uptime
    界定到 [control_start, control_end]**, 可能含控制前/清理等待期 token。

    aligned=True (设备已发逐 token/逐段 uptime 对齐计数) 时才可主张真实
    token 增益; 否则明确降级: 报完成段指标 effective_tps + 尾段误差界
    (peak_tps × 窗外可能运行秒), claim_allowed=False。
    返回 {completed_tokens, effective_tps, aligned, degraded,
          tail_error_tokens_bound, tail_error_tps_bound, claim_allowed,
          prefill_excluded_s, reason}。
    """
    span = float(control_end) - float(control_start)
    toks = int((npu or {}).get("completed_decode_tokens", 0) or 0)
    eff = round(toks / span, 3) if span > 0 else None
    # 窗外可能运行秒: 清理等待 (控制结束后 NPU 尚未停) + 启动提前量。
    outside_s = max(0.0, float(cleanup_wait_s))
    tail_tok = int(math.ceil(_TPS_PRIOR_MAX * outside_s))
    tail_tps = round(tail_tok / span, 3) if span > 0 else None
    pf = prefill_s if prefill_s is not None else (npu or {}).get("prefill_s")
    pf_sum = round(sum(pf), 3) if isinstance(pf, (list, tuple)) else pf
    claim = bool(aligned and span > 0)
    return {"completed_tokens": toks, "effective_tps": eff,
            "aligned": bool(aligned), "degraded": not aligned,
            "tail_error_tokens_bound": tail_tok,
            "tail_error_tps_bound": tail_tps,
            "claim_allowed": claim, "prefill_excluded_s": pf_sum,
            "reason": "aligned_count" if aligned else
                      "completed_segment_metric_with_tail_bound"}