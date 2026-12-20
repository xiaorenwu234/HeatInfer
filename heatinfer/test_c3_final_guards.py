#!/usr/bin/env python3
"""C3 final 守卫/新鲜度/质量故障注入验收 (最终收尾计划 §2.2 退出条件)。

覆盖: 旧样本(过期) / 断联 / 恢复 / 重复时间戳(倒退) / 空帧 / 未确认动作 /
红线等号 / 真实 quality_ok (非恒真) / 新鲜度恒零 bug 修复 / 采用事件不跨请求重复。
纯离线合成, 不触设备。用法: python3 -B heatinfer/test_c3_final_guards.py (0=全过)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c3_final_guards as fg  # noqa: E402

FAILS = []
PKG = "com.test.fg"


def check(name, got, want):
    ok = got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


def check_true(name, cond):
    check(name, bool(cond), True)


def make_fg(now, n=4, focus=True, refresh=120.0, total0=1000.0,
            total_step=40.0, janky0=10.0, janky_step=0.5, pkg=PKG,
            empty_gfx=False):
    """合成 1Hz 前台探针行, 末行 uptime=now, 累计 gfx 计数器递增。"""
    rows = []
    for i in range(n):
        u = now - (n - 1 - i)
        rows.append({"uptime": str(u), "fg_pkg": pkg,
                     "focus_ok": "1" if focus else "0",
                     "refresh_hz": str(refresh),
                     "gfx_total": "" if empty_gfx else str(total0 + total_step * i),
                     "gfx_janky": "" if empty_gfx else str(janky0 + janky_step * i)})
    return rows


def t1_freshness():
    print("[T1] 采样新鲜度 (修复恒零 bug)")
    check("新鲜 age=1", fg.sample_freshness(100.0, 99.0)[0], True)
    check("过期 age=10>5", fg.sample_freshness(100.0, 90.0)[1], "sample_stale")
    check("倒退 age=-10", fg.sample_freshness(100.0, 110.0)[1], "sample_regressed")
    check("读数失效 now=None", fg.sample_freshness(None, 99.0)[1], "sample_invalid")
    check("读数失效 last=nan", fg.sample_freshness(100.0, float("nan"))[1],
          "sample_invalid")
    # 恒零 bug 证明: v3 传 now=末行自身 → age 恒 0 (即使样本已旧)。
    bug_age = fg.sample_freshness(90.0, 90.0)[2]   # now=last (v3 错误传法)
    check("v3 错误传法 age 恒零", bug_age, 0.0)
    # 正确传法: now=当前设备 uptime 100, 末样本 90 → 检出过期。
    check("正确传法检出过期", fg.sample_freshness(100.0, 90.0)[0], False)
    # 边界: age 恰=5 不判过期 (<=stale_tol)。
    check("age=5 边界新鲜", fg.sample_freshness(100.0, 95.0)[0], True)
    check("age=5.1 过期", fg.sample_freshness(100.0, 94.9)[0], False)


def t2_window_quality():
    print("[T2] 真实窗口质量 (非恒真)")
    now = 100.0
    # 达标: 焦点/120Hz/帧增量120/卡顿增量1.5 → 1.25% <= 2pp。
    wq = fg.window_quality(make_fg(now), now, PKG)
    check("达标 quality_ok", wq["quality_ok"], True)
    check("达标 valid_frames=120", wq["valid_frames"], 120)
    check("达标 jank=1.25%", round(wq["jank_pct"], 3), 1.25)
    # 越界: 卡顿增量 6/120=5% > 2pp。
    wq = fg.window_quality(make_fg(now, janky_step=2.0), now, PKG)
    check("越界 quality_ok=False", wq["quality_ok"], False)
    check("越界 reason", wq["reason"], "jank_over_cap")
    # 样本不足: 帧增量 10 < 30 → None (不据此暂停)。
    wq = fg.window_quality(make_fg(now, total_step=3.34), now, PKG)
    check("样本不足 quality_ok=None", wq["quality_ok"], None)
    check("样本不足 reason", wq["reason"], "insufficient_frames")
    # 空帧: gfx 空 → 无有效帧。
    wq = fg.window_quality(make_fg(now, empty_gfx=True), now, PKG)
    check("空帧 valid_frames=None", wq["valid_frames"], None)
    check_true("空帧不放行", wq["quality_ok"] is not True)
    # 焦点丢失。
    wq = fg.window_quality(make_fg(now, focus=False), now, PKG)
    check("焦点丢失 quality_ok=False", wq["quality_ok"], False)
    check("焦点丢失 reason", wq["reason"], "focus_lost")
    # 刷新率不符 (60Hz)。
    wq = fg.window_quality(make_fg(now, refresh=60.0), now, PKG)
    check("刷新率不符 quality_ok=False", wq["quality_ok"], False)
    check("刷新率不符 reason", wq["reason"], "refresh_mismatch")


def t3_quality_hysteresis():
    print("[T3] 质量滞回 (越界暂停, 恢复需连续两窗口)")
    now = 100.0
    mon = fg.QualityMonitor()
    good = fg.window_quality(make_fg(now), now, PKG)
    bad = fg.window_quality(make_fg(now, janky_step=2.0), now, PKG)
    check("初始达标不暂停", mon.update(good), True)
    check("越界立即暂停", mon.update(bad), False)
    check("暂停态标记", mon.paused, True)
    check("恢复第1窗口仍暂停", mon.update(good), False)
    check("恢复第2窗口解除", mon.update(good), True)
    check("解除后 paused=False", mon.paused, False)
    # 样本不足保持上一状态 (不暂停)。
    insuf = fg.window_quality(make_fg(now, total_step=3.34), now, PKG)
    check("样本不足保持不暂停", mon.update(insuf), True)
    # 采集故障 (焦点丢失) 直接暂停。
    lost = fg.window_quality(make_fg(now, focus=False), now, PKG)
    check("焦点丢失暂停", mon.update(lost), False)


def t4_assemble_guards():
    print("[T4] 完整守卫保护路径")
    now = 100.0
    rows = make_fg(now)
    mon = fg.QualityMonitor()
    # 正常: 当前设备 uptime=100, 末采样=99.5 (新鲜)。
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 40.0,
                           quality_monitor=mon)
    check("正常 foreground_known", g["foreground_known"], True)
    check("正常 frame_ok", g["frame_ok"], True)
    check("正常 quality_ok", g["quality_ok"], True)
    check("正常 switch_confirmed", g["switch_confirmed"], True)
    # 旧样本 (过期): 末采样=90, now=100 → frame_ok False。
    g = fg.assemble_guards(rows, now, 90.0, PKG, PKG, 40.0)
    check("过期 frame_ok=False", g["frame_ok"], False)
    check("过期 foreground_known=False", g["foreground_known"], False)
    check("过期原因", g["sample_fresh_reason"], "sample_stale")
    # 倒退 (重复时间戳/时钟异常): 末采样=110 > now=100。
    g = fg.assemble_guards(rows, now, 110.0, PKG, PKG, 40.0)
    check("倒退 frame_ok=False", g["frame_ok"], False)
    check("倒退原因", g["sample_fresh_reason"], "sample_regressed")
    # 断联: 无新鲜探针行 (rows 全旧)。
    old_rows = make_fg(80.0)
    g = fg.assemble_guards(old_rows, now, 99.5, PKG, PKG, 40.0)
    check("断联 frame_ok=False", g["frame_ok"], False)
    # 错焦点: fg_pkg != expected。
    g = fg.assemble_guards(make_fg(now, pkg="com.other"), now, 99.5,
                           PKG, PKG, 40.0)
    check("错焦点 foreground_known=False", g["foreground_known"], False)
    # 未确认动作: switch_confirmed=False。
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 40.0,
                           switch_confirmed=False)
    check("未确认 switch_confirmed=False", g["switch_confirmed"], False)
    # 红线等号 quiet=41.5。
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 41.5)
    check("quiet=41.5 等号", g["quiet"], 41.5)
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 41.49)
    check("quiet=41.49", g["quiet"], 41.49)
    # 空帧 + 监视器 → 质量暂停 (样本不足保持, 焦点丢失才暂停; 此处空帧但焦点在)。
    mon2 = fg.QualityMonitor()
    mon2.update(fg.window_quality(make_fg(now, janky_step=2.0), now, PKG))  # 先越界暂停
    g = fg.assemble_guards(make_fg(now, empty_gfx=True), now, 99.5,
                           PKG, PKG, 40.0, quality_monitor=mon2)
    check("空帧样本不足保持暂停态", g["quality_ok"], False)


def t5_adoption_events():
    print("[T5] 采用事件匹配 (不跨请求重复, 续租另计)")
    # seq1 请求 10, 事件 (101,10) → 确认。
    reqs = [{"seq": 1, "publish_uptime": 100.0, "request_ms": 10}]
    ev = [(101.0, 10)]
    out = fg.match_adoption_events(ev, reqs)
    check("seq1 确认", out[0]["confirmed"], True)
    check("seq1 effective=10", out[0]["effective_ms"], 10)
    check("seq1 adopt_uptime=101", out[0]["adopt_uptime"], 101.0)
    # seq2 同挡续租 (请求 10, 事件 105,10): 不新采用, renewal=True。
    reqs = [{"seq": 1, "publish_uptime": 100.0, "request_ms": 10},
            {"seq": 2, "publish_uptime": 104.0, "request_ms": 10}]
    ev = [(101.0, 10), (105.0, 10)]
    out = fg.match_adoption_events(ev, reqs)
    check("seq2 续租非新采用", out[1]["confirmed"], False)
    check("seq2 renewal=True", out[1]["renewal"], True)
    check("seq2 effective=10 (续租)", out[1]["effective_ms"], 10)
    # 不跨请求重复使用: 单事件 (101,10) 不能同时确认 seq1 与 seq2 (变化)。
    reqs = [{"seq": 1, "publish_uptime": 100.0, "request_ms": 10},
            {"seq": 2, "publish_uptime": 104.0, "request_ms": 20}]
    ev = [(101.0, 10)]   # 只有 10 的采用, 无 20
    out = fg.match_adoption_events(ev, reqs)
    check("seq1 消费事件确认", out[0]["confirmed"], True)
    check("seq2 无事件未确认", out[1]["confirmed"], False)
    check("seq2 未确认 effective=None", out[1]["effective_ms"], None)
    # 因果: 事件早于 publish 不匹配。
    reqs = [{"seq": 1, "publish_uptime": 100.0, "request_ms": 10}]
    ev = [(99.0, 10)]
    out = fg.match_adoption_events(ev, reqs)
    check("事件早于 publish 不确认", out[0]["confirmed"], False)
    # 切挡: seq1->10 确认, seq2->20 事件 (109,20) 确认。
    reqs = [{"seq": 1, "publish_uptime": 100.0, "request_ms": 10},
            {"seq": 2, "publish_uptime": 108.0, "request_ms": 20}]
    ev = [(101.0, 10), (109.0, 20)]
    out = fg.match_adoption_events(ev, reqs)
    check("切挡 seq2 确认 20", (out[1]["confirmed"], out[1]["effective_ms"]),
          (True, 20))


def t6_decide_integration():
    print("[T6] 守卫 → 候选 A 暂停联动")
    import c3_final_policy as fp
    import c3_profile as pf
    prof = pf.load_profile(os.path.join(os.path.dirname(HERE), "results",
                                        "c3_demand_table_v2.json"))
    preds = {g: {"cap_path": [58.72] * 13, "temperature_path": [40.0] * 13,
                 "min_cap": 58.72, "uncertain": False, "ood": False,
                 "hard_throttle": False} for g in pf.ONLINE_GEARS}
    preds[-1] = preds[5]
    preds = {"per_candidate": preds, "action": None}
    now = 100.0
    rows = make_fg(now)
    # 正常守卫 → 选 10。
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 40.0)
    d = fp.decide_a("headroom_final", preds, 80, 58.72, prof, g)
    check("正常守卫选 10", d["action"], 10)
    # 过期守卫 → 暂停 (frame_ok False → frame_collection_failed)。
    g = fg.assemble_guards(rows, now, 90.0, PKG, PKG, 40.0)
    d = fp.decide_a("headroom_final", preds, 80, 58.72, prof, g)
    check("过期守卫暂停", d["action"], -1)
    # quiet 红线等号 → 暂停。
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 41.5)
    d = fp.decide_a("headroom_final", preds, 80, 58.72, prof, g)
    check("quiet 红线暂停", d["pause_reason"], "quiet_redline")
    # 未确认动作 → 暂停。
    g = fg.assemble_guards(rows, now, 99.5, PKG, PKG, 40.0,
                           switch_confirmed=False)
    d = fp.decide_a("headroom_final", preds, 80, 58.72, prof, g)
    check("未确认暂停", d["pause_reason"], "switch_unconfirmed")


def t7_decode_count_integrity():
    print("[T7] decode 计数完整性 (降级 + 尾段误差界)")
    npu = {"completed_decode_tokens": 2000, "prefill_s": [0.5, 0.4]}
    # 未对齐: 报完成段指标 + 尾段误差界, claim_allowed=False。
    r = fg.decode_count_integrity(npu, 100.0, 280.0, cleanup_wait_s=2.0,
                                  aligned=False)
    check("未对齐 effective_tps=2000/180", r["effective_tps"], round(2000 / 180, 3))
    check("未对齐 degraded=True", r["degraded"], True)
    check("未对齐 claim_allowed=False", r["claim_allowed"], False)
    check("尾段误差界=ceil(31.87*2)=64", r["tail_error_tokens_bound"], 64)
    check("prefill 排除求和=0.9", r["prefill_excluded_s"], 0.9)
    # 对齐: claim_allowed=True。
    r = fg.decode_count_integrity(npu, 100.0, 280.0, aligned=True)
    check("对齐 claim_allowed=True", r["claim_allowed"], True)
    check("对齐 degraded=False", r["degraded"], False)
    check("对齐无清理等待尾段界=0", r["tail_error_tokens_bound"], 0)
    # 零产出 (早停): effective_tps=0, 不报错。
    r = fg.decode_count_integrity({"completed_decode_tokens": 0}, 100.0, 280.0)
    check("零产出 effective_tps=0", r["effective_tps"], 0.0)
    # 空 npu (fg_only): toks=0。
    r = fg.decode_count_integrity(None, 100.0, 280.0)
    check("空 npu toks=0", r["completed_tokens"], 0)


def main():
    t1_freshness()
    t2_window_quality()
    t3_quality_hysteresis()
    t4_assemble_guards()
    t5_adoption_events()
    t6_decide_integration()
    t7_decode_count_integrity()
    print(f"\n{'='*50}")
    if FAILS:
        print(f"[test_c3_final_guards] FAIL: {len(FAILS)} 项 -> {FAILS}")
        sys.exit(1)
    print("[test_c3_final_guards] 全部 PASS (故障注入合成测试, 不代表手机实测)")
    sys.exit(0)


if __name__ == "__main__":
    main()