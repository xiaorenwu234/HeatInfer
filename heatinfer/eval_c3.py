#!/usr/bin/env python3
"""C3 第四步评价与判定 (计划 v2 §4)。

主指标 (§4.1):
  1 真实吞吐   控制期完成 decode tokens / 计划控制期墙钟秒 (暂停/prefill/切挡/
               等待均在分母; 保护早停后余下时段零产出)。不用 h2 固定挡位表代替。
  2 前台流畅度 卡顿帧/有效渲染帧; 动作完成数/总帧数; 无有效帧记缺失不记零卡顿。
  3 cap 变化   D=∫max(C0-C(t),0)dt (百分点·秒, 仅诊断); D/T、低于初始 cap 时间
               占比、首次降档时间、最长连续低档; 同组减 fg_only D_fg/T (有符号差)。
  4 约束与故障 硬保护/阈值超限/不可行率/暂停率/挡位分布/每分钟切挡/恢复延迟/
               采样缺失/决策超时; 程序故障与正常主动退让分开。

判定 (§4.3, 门槛为工程建议, 正式前锁定):
  1 前台质量   headroom 绝对流畅度达标; 交互区组相对 fg_only/m3 卡顿率增量单侧
               95% 上界 ≤1pp; 动作完成率 ≥99%; 无新增保护停载。
  2 主假设     headroom 对 m3 平均吞吐之比减一 ≥10%; 配对增益双侧 95% 下界 >0。
  3 工程比较   对 current/fixed10/fixed20 列配对吞吐/卡顿增量/保护/暂停; 非劣且
               吞吐区间下界 >0 才声称优于。
  4 实时可用性 主机模型 P95 ≤100ms; 整拍计算+通信 P95 <4s; 周期超时率 <1%。

bootstrap: 场景×温度等权, 层内按完整区组有放回重采样 10000 次, 所有臂共用区组
索引, 种子 20261218; 双侧 2.5/97.5, 单侧上界 95。参照吞吐为零只报绝对差。
每层仅 3 组, 区间仅供该设备工程判定; 缺失严重/区间过宽记证据不足。

用法:
  python3 -B heatinfer/eval_c3.py --stamp pilot1 --pilot   # 预试: 测量/控制/保护/耗时
  python3 -B heatinfer/eval_c3.py --stamp formal1          # 正式: §4.3 统计判定
"""
import argparse
import csv as _csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
SEED = 20261218
N_BOOT = 10000
INIT_CAP = cp.INIT_CAP_PCT          # 58.72
JANK_INCREMENT_MAX_PP = 1.0
COMPLETION_MIN = 0.99
TPS_GAIN_MIN = 0.10
MODEL_P95_MAX_MS = 100.0
TICK_P95_MAX_S = 4.0
TIMEOUT_RATE_MAX = 0.01
INTERACTION_SCENES = ("burst", "cpu_ui")


def load_rounds(stamp):
    rounds = []
    for p in sorted(glob.glob(os.path.join(RESULTS, f"c3run_{stamp}_*_round.json"))):
        rounds.append(json.load(open(p)))
    return rounds


def _cap_diag(rep):
    """cap 变化诊断 D=∫max(C0-C(t),0)dt (百分点·秒) 及衍生量。"""
    cs_, ce = None, None
    for ph in rep["phases"]:
        if ph["name"] == "control":
            cs_, ce = ph["start"], ph["end"]
    out = {"cap_D_pp_s": None, "cap_D_over_T": None, "frac_below_init": None,
           "first_drop_s": None, "longest_low_s": None, "cap_min": None}
    if cs_ is None or not os.path.exists(rep["sampler_csv"]):
        return out
    with open(rep["sampler_csv"]) as f:
        rows = [r for r in _csv.DictReader(f)
                if r["cpu7_cap"] and r["cpu7_hw"]
                and cs_ <= float(r["uptime"]) <= ce]
    if len(rows) < 2:
        return out
    t = np.array([float(r["uptime"]) for r in rows])
    c = np.array([float(r["cpu7_cap"]) / float(r["cpu7_hw"]) * 100 for r in rows])
    deficit = np.maximum(INIT_CAP - c, 0.0)
    D = float(np.trapezoid(deficit, x=t))
    T = float(t[-1] - t[0])
    below = c < INIT_CAP - 1e-6
    out["cap_D_pp_s"] = round(D, 2)
    out["cap_D_over_T"] = round(D / T, 3) if T > 0 else None
    out["frac_below_init"] = round(float(np.mean(below)), 3)
    out["cap_min"] = round(float(c.min()), 2)
    if below.any():
        out["first_drop_s"] = round(float(t[np.where(below)[0][0]] - cs_), 2)
        # 最长连续低档时长。
        longest = cur = 0.0
        for i in range(1, len(t)):
            if below[i]:
                cur += t[i] - t[i - 1]
                longest = max(longest, cur)
            else:
                cur = 0.0
        out["longest_low_s"] = round(longest, 2)
    return out


def _tick_stats(rep):
    """逐拍诊断: 暂停率/不可行率/挡位分布/切挡次数/计算通信 P95/超时率。
    §4.3 顺序4: 整拍计算+通信 P95 <4s; 周期超时率 = 计算+通信超过
    控制周期的拍占比 (工作 overrun, 非间隔抖动; 间隔含 adb 延迟抖动仅作诊断)。"""
    tp = os.path.join(RESULTS, f"{rep['tag']}_ticks.json")
    out = {"pause_rate": None, "infeasible_rate": None, "gear_distribution": {},
           "switches_per_min": None, "compute_p95_ms": None, "comm_p95_ms": None,
           "full_tick_p95_s": None, "tick_p95_s": None, "timeout_rate": None,
           "n_ticks": 0, "fallback_count": 0, "accelerate_count": 0, "ood_count": 0}
    if not os.path.exists(tp):
        return out
    ticks = json.load(open(tp))
    if not ticks:
        return out
    out["n_ticks"] = len(ticks)
    actions = [t.get("request_ms", -1) for t in ticks]
    out["pause_rate"] = round(float(np.mean([a == -1 for a in actions])), 3)
    dyn = [t for t in ticks if t.get("arm") in cp.DYNAMIC_ARMS]
    if dyn:
        out["infeasible_rate"] = round(float(np.mean(
            [not t.get("feasible") for t in dyn])), 3)
        out["fallback_count"] = sum(bool(t.get("fallback")) for t in dyn)
        out["accelerate_count"] = sum(bool(t.get("accelerated")) for t in dyn)
        out["ood_count"] = sum(bool(t.get("ood")) for t in dyn)
    dist = {}
    for a in actions:
        dist[str(a)] = dist.get(str(a), 0) + 1
    out["gear_distribution"] = dist
    switches = sum(1 for i in range(1, len(actions)) if actions[i] != actions[i - 1])
    span = ticks[-1]["t"] - ticks[0]["t"]
    out["switches_per_min"] = round(switches / span * 60, 2) if span > 0 else None
    comp = [t.get("compute_ms", 0) for t in ticks if t.get("compute_ms")]
    comm = [t.get("comm_ms", 0) for t in ticks if t.get("comm_ms")]
    if comp:
        out["compute_p95_ms"] = round(float(np.percentile(comp, 95)), 2)
    if comm:
        out["comm_p95_ms"] = round(float(np.percentile(comm, 95)), 2)
    full = [t.get("compute_ms", 0) + t.get("comm_ms", 0) for t in ticks]
    out["full_tick_p95_s"] = round(float(np.percentile(full, 95)) / 1000, 3)
    out["timeout_rate"] = round(float(np.mean(
        [f > cp.CONTROL_PERIOD_S * 1000 for f in full])), 4)
    # 拍间隔: 优先触发时刻新鲜 uptime (tick_uptime), 旧数据退化 CSV t。
    ts = [t.get("tick_uptime", t["t"]) for t in ticks]
    intervals = np.diff(ts)
    if len(intervals):
        out["tick_p95_s"] = round(float(np.percentile(intervals, 95)), 3)
    return out


def _adoption_diag(rep):
    """动作生效延迟 (§2.3/§3.4): 请求时刻→QNN 实际采用 HEATINFER_PACE 事件。
    事件按设备 uptime 对齐; 每拍请求找其后首个同挡事件 (限 12s 租约窗),
    未匹配计缺失 (暂停 -1 无采用事件, 不计)。"""
    out = {"adoption_lag_p50_s": None, "adoption_lag_p95_s": None,
           "adoption_unmatched": 0}
    npu = rep.get("npu") or {}
    events = npu.get("events") or []
    tp = os.path.join(RESULTS, f"{rep['tag']}_ticks.json")
    if not events or not os.path.exists(tp):
        return out
    ticks = json.load(open(tp))
    lags, unmatched = [], 0
    for t in ticks:
        req = t.get("request_ms", -1)
        if req == -1:
            continue
        nxt = [et - t["t"] for et, ms in events
               if ms == req and et >= t["t"] - 0.5]
        if nxt and min(nxt) <= 12.0:
            lags.append(max(min(nxt), 0.0))
        else:
            unmatched += 1
    if lags:
        out["adoption_lag_p50_s"] = round(float(np.median(lags)), 3)
        out["adoption_lag_p95_s"] = round(float(np.percentile(lags, 95)), 3)
    out["adoption_unmatched"] = unmatched
    return out


def round_eval(rep):
    """单轮 §4.1 指标汇总 (复用 runner metrics + cap/tick 诊断)。"""
    m = rep.get("metrics", {})
    cs_, ce = None, None
    for ph in rep["phases"]:
        if ph["name"] == "control":
            cs_, ce = ph["start"], ph["end"]
    planned_T = (ce - cs_) if cs_ is not None else rep.get("duration_s")
    toks = m.get("completed_tokens", 0)
    tps = round(toks / planned_T, 3) if planned_T else None
    # 动作完成率: 完成 swipe / 计划 swipe (read=3, burst/cpu_ui 按脚本)。
    completed = m.get("swipes_completed", 0)
    ev = {"tag": rep["tag"], "arm": rep["arm"], "block_id": rep.get("block_id"),
          "scene": rep["scene"], "init_temp": rep["init_temp_target"],
          "start_quiet": rep.get("start_quiet"),
          "effective_tps": tps, "completed_tokens": toks,
          "planned_control_s": round(planned_T, 2) if planned_T else None,
          "jank_pct": m.get("jank_pct"), "frames": m.get("frames"),
          "janky": m.get("janky"), "swipes_completed": completed,
          "first_second_jank_pct": m.get("first_second_jank_pct"),
          "quiet_max_C": m.get("quiet_max_C"),
          "npu_returncode": m.get("npu_returncode"),
          "npu_exited_early": m.get("npu_exited_early"),
          "abort_reason": rep.get("abort_reason"), "error": rep.get("error"),
          "failed": bool(rep.get("abort_reason") or rep.get("error"))}
    ev.update(_cap_diag(rep))
    ev.update(_tick_stats(rep))
    ev.update(_adoption_diag(rep))
    return ev


def by_block(evals):
    blocks = {}
    for e in evals:
        bid = e.get("block_id") or e["tag"]
        blocks.setdefault(bid, {})[e["arm"]] = e
    return blocks


def _layer_of(e):
    return (e["scene"], e["init_temp"])


def paired_bootstrap(blocks, arm_a, arm_b, metric, *, ratio=False,
                     n_boot=N_BOOT, seed=SEED):
    """场景×温度等权, 层内完整区组有放回重采样, 所有臂共用索引。

    ratio=True: ratio-of-layer-means (先层内平均各臂 metric 再求比值减一,
    避免逐块除零排除整层; 层均值 b=0 时该层比值不参与, 但绝对差仍保留)。
    ratio=False: mean of per-block diffs (绝对差, 不受零值影响, 全部层参与)。
    返回 {mean_diff, ci_lo, ci_hi, upper95, per_block, n_blocks, n_layers}。
    """
    layers = {}
    per_block = []
    for bid, arms in blocks.items():
        if arm_a not in arms or arm_b not in arms:
            continue
        a, b = arms[arm_a].get(metric), arms[arm_b].get(metric)
        if a is None or b is None:
            continue
        diff = a - b
        val = (a / b - 1.0) if (ratio and b) else (None if ratio else diff)
        layer = _layer_of(arms[arm_a])
        layers.setdefault(layer, []).append((a, b, val, diff, bid))
        per_block.append({"block_id": bid, "layer": list(layer),
                          "arm_a": a, "arm_b": b, "value": val, "diff": diff})
    if not layers:
        return {"mean_diff": None, "ci_lo": None, "ci_hi": None,
                "upper95": None, "per_block": per_block, "n_blocks": 0,
                "n_blocks_total": 0, "n_layers": 0, "insufficient": True}
    rng = np.random.default_rng(seed)
    layer_keys = sorted(layers.keys())

    if ratio:
        # Ratio-of-grand-means: 先层内平均各臂, 再汇总各臂层均值的总均值,
        # 最后求比值减一。避免逐块除零排除整层 (修正旧版缺陷)。
        # 层等权: 每层贡献一个均值, 总比 = mean(layer_mean_a)/mean(layer_mean_b)-1。
        def _grand_ratio(items_by_layer):
            ma = float(np.mean([np.mean([x[0] for x in items_by_layer[L]])
                                for L in layer_keys]))
            mb = float(np.mean([np.mean([x[1] for x in items_by_layer[L]])
                                for L in layer_keys]))
            return (ma / mb - 1.0) if mb > 0 else None

        point = _grand_ratio(layers)
        if point is None:
            return {"mean_diff": None, "ci_lo": None, "ci_hi": None,
                    "upper95": None, "per_block": per_block,
                    "n_blocks": len(per_block),
                    "n_blocks_total": len(per_block),
                    "n_layers": len(layer_keys),
                    "insufficient": True}
        boots = []
        for _ in range(n_boot):
            resampled = {}
            for L in layer_keys:
                items = layers[L]
                idx = rng.integers(0, len(items), size=len(items))
                resampled[L] = [items[i] for i in idx]
            r = _grand_ratio(resampled)
            if r is not None:
                boots.append(r)
        boots = np.asarray(boots)
        n_layers = len(layer_keys)
    else:
        # 绝对差: 所有层所有区组参与, 无排除。
        boots = []
        for _ in range(n_boot):
            layer_means = []
            for L in layer_keys:
                items = layers[L]
                idx = rng.integers(0, len(items), size=len(items))
                layer_means.append(float(np.mean([items[i][3] for i in idx])))
            boots.append(float(np.mean(layer_means)))
        boots = np.asarray(boots)
        point = float(np.mean([np.mean([x[3] for x in layers[L]])
                               for L in layer_keys]))
        n_layers = len(layer_keys)

    return {"mean_diff": round(point, 4),
            "ci_lo": round(float(np.percentile(boots, 2.5)), 4),
            "ci_hi": round(float(np.percentile(boots, 97.5)), 4),
            "upper95": round(float(np.percentile(boots, 95)), 4),
            "lower95": round(float(np.percentile(boots, 5)), 4),
            "per_block": per_block, "n_blocks": len(per_block),
            # n_blocks_total: 参与绝对差的区组数 (全部层, 不受零吞吐影响);
            # n_blocks: 参与主统计的区组数。ratio-of-grand-means 下两者相等,
            # 保留两个字段以区分布局口径 (计划 C3v3 §1.1)。
            "n_blocks_total": len(per_block),
            "n_layers": n_layers, "insufficient": False}


def judgment(evals):
    """§4.3 判定顺序 (交互区组 burst/cpu_ui 为主, read 单列)。"""
    blocks = by_block(evals)
    inter_blocks = {bid: arms for bid, arms in blocks.items()
                    if any(a["scene"] in INTERACTION_SCENES for a in arms.values())}
    out = {"n_rounds": len(evals), "n_blocks": len(blocks),
           "n_interaction_blocks": len(inter_blocks)}
    # 1 前台质量: headroom vs fg_only / m3 卡顿增量单侧 95% 上界。
    fg = {}
    for ref in ("fg_only", "m3"):
        j = paired_bootstrap(inter_blocks, "headroom", ref, "jank_pct")
        fg[f"headroom_vs_{ref}"] = {
            "mean_increment_pp": j["mean_diff"], "upper95_pp": j["upper95"],
            "pass_le_1pp": (j["upper95"] is not None
                            and j["upper95"] <= JANK_INCREMENT_MAX_PP),
            "n_blocks": j["n_blocks"], "insufficient": j["insufficient"]}
    out["foreground_quality"] = fg
    # 2 主假设: headroom vs m3 吞吐之比减一 ≥10%, 配对增益双侧 95% 下界 >0。
    ratio = paired_bootstrap(blocks, "headroom", "m3", "effective_tps", ratio=True)
    gain = paired_bootstrap(blocks, "headroom", "m3", "effective_tps")
    out["main_hypothesis"] = {
        "mean_ratio_minus_one": ratio["mean_diff"],
        "ratio_ci_lo": ratio["ci_lo"], "ratio_ci_hi": ratio["ci_hi"],
        "gain_ci_lo": gain["ci_lo"], "gain_ci_hi": gain["ci_hi"],
        "pass_ratio_ge_10pct": (ratio["mean_diff"] is not None
                                and ratio["mean_diff"] >= TPS_GAIN_MIN),
        "pass_gain_lower_gt0": (gain["ci_lo"] is not None and gain["ci_lo"] > 0),
        "n_blocks": ratio["n_blocks"]}
    # 3 工程比较: current/fixed10/fixed20。
    eng = {}
    for base in ("current", "fixed10", "fixed20"):
        tg = paired_bootstrap(blocks, "headroom", base, "effective_tps")
        jk = paired_bootstrap(inter_blocks, "headroom", base, "jank_pct")
        eng[base] = {"tps_gain_mean": tg["mean_diff"], "tps_ci_lo": tg["ci_lo"],
                     "tps_ci_hi": tg["ci_hi"],
                     "jank_increment_upper95_pp": jk["upper95"],
                     "better_if_noninferior_and_gain": (
                         tg["ci_lo"] is not None and tg["ci_lo"] > 0
                         and jk["upper95"] is not None
                         and jk["upper95"] <= JANK_INCREMENT_MAX_PP)}
    out["engineering_comparison"] = eng
    # 4 实时可用性: 动态臂主机模型 P95 / 整拍计算+通信 P95 / 超时率。
    dyn = [e for e in evals if e["arm"] in cp.DYNAMIC_ARMS]
    comp = [e["compute_p95_ms"] for e in dyn if e.get("compute_p95_ms")]
    full = [e["full_tick_p95_s"] for e in dyn if e.get("full_tick_p95_s")]
    tick = [e["tick_p95_s"] for e in dyn if e.get("tick_p95_s")]
    tout = [e["timeout_rate"] for e in dyn if e.get("timeout_rate") is not None]
    out["realtime"] = {
        "model_p95_ms_max": round(max(comp), 2) if comp else None,
        "full_tick_p95_s_max": round(max(full), 3) if full else None,
        "tick_interval_p95_s_max": round(max(tick), 3) if tick else None,
        "timeout_rate_max": round(max(tout), 4) if tout else None,
        "pass_model_le_100ms": bool(comp and max(comp) <= MODEL_P95_MAX_MS),
        "pass_full_tick_lt_4s": bool(full and max(full) < TICK_P95_MAX_S),
        "pass_timeout_lt_1pct": bool(tout and max(tout) < TIMEOUT_RATE_MAX)}
    # 失败清单 (保护停载/超时/崩溃/零 token 计失败, 不可删)。
    out["failures"] = [{"tag": e["tag"], "arm": e["arm"],
                        "abort_reason": e.get("abort_reason"), "error": e.get("error")}
                       for e in evals if e.get("failed")]
    return out


def pilot_check(evals):
    """预试 (§3.3): 只检查测量/控制/保护/耗时, 不判策略胜负。"""
    out = {"n_rounds": len(evals), "arms": sorted(set(e["arm"] for e in evals))}
    out["measurement"] = {
        "rounds_with_frames": sum(e.get("frames") is not None for e in evals),
        "rounds_with_tps": sum(e.get("effective_tps") is not None for e in evals),
        "rounds_with_cap_D": sum(e.get("cap_D_pp_s") is not None for e in evals)}
    out["control"] = {
        "dynamic_rounds": sum(e["arm"] in cp.DYNAMIC_ARMS for e in evals),
        "tick_count_ok": sum((e.get("n_ticks") or 0) > 0
                             for e in evals if e["arm"] in cp.DYNAMIC_ARMS)}
    out["protection"] = {
        "hard_aborts": [e["tag"] for e in evals if e.get("abort_reason")],
        "quiet_max_overall": max((e.get("quiet_max_C") or 0) for e in evals)}
    comp = [e["compute_p95_ms"] for e in evals if e.get("compute_p95_ms")]
    full = [e["full_tick_p95_s"] for e in evals if e.get("full_tick_p95_s")]
    tick = [e["tick_p95_s"] for e in evals if e.get("tick_p95_s")]
    out["timing"] = {"model_p95_ms_max": round(max(comp), 2) if comp else None,
                     "full_tick_p95_s_max": round(max(full), 3) if full else None,
                     "tick_interval_p95_s_max": round(max(tick), 3) if tick else None}
    out["failures"] = [{"tag": e["tag"], "arm": e["arm"],
                        "abort_reason": e.get("abort_reason"), "error": e.get("error")}
                       for e in evals if e.get("failed")]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rounds = load_rounds(args.stamp)
    if not rounds:
        raise SystemExit(f"无 c3run_{args.stamp}_*_round.json")
    evals = [round_eval(r) for r in rounds]
    if args.pilot:
        result = {"mode": "pilot", "stamp": args.stamp,
                  "pilot_check": pilot_check(evals), "per_round": evals}
    else:
        result = {"mode": "formal", "stamp": args.stamp,
                  "judgment": judgment(evals), "per_round": evals}
    out = args.out or os.path.join(RESULTS, f"c3_eval_{args.stamp}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[eval_c3] {len(evals)} 轮 ({result['mode']}) → {out}", flush=True)
    if args.pilot:
        pc = result["pilot_check"]
        print(f"  测量: {pc['measurement']}")
        print(f"  控制: {pc['control']}  保护: {pc['protection']}")
        print(f"  耗时: {pc['timing']}  失败: {len(pc['failures'])}")
    else:
        j = result["judgment"]
        print(f"  区组 {j['n_blocks']} (交互 {j['n_interaction_blocks']})")
        print(f"  前台质量: {json.dumps(j['foreground_quality'], ensure_ascii=False)}")
        print(f"  主假设: {json.dumps(j['main_hypothesis'], ensure_ascii=False)}")
        print(f"  实时: {json.dumps(j['realtime'], ensure_ascii=False)}")
        print(f"  失败: {len(j['failures'])}")


if __name__ == "__main__":
    main()