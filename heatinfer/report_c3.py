#!/usr/bin/env python3
"""C3 §4.3 统计报告生成器 (计划 v2 第四步交付物)。

读取 eval_c3 产出的 c3_eval_<stamp>.json (judgment + per_round), 重算配对
bootstrap 以导出 **全部原始配对值** 与 **场景×温度分层结果**, 汇总为 markdown
报告 + CSV。本脚本为离线分析工具, 不在 freeze_c3 CODE_FILES 冻结清单内。

交付 (§4.3): 绝对差 / 分层结果 / 失败次数 / 全部原始配对值; 卡顿界限 0.5/2pp
敏感性; 参照吞吐为零只报绝对差。bootstrap 口径与 eval_c3 完全一致
(场景×温度等权, 层内完整区组有放回 10000 次, 共用索引, seed 20261218)。

用法:
  python3 -B heatinfer/report_c3.py --stamp formal1
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import eval_c3 as ev  # noqa: E402
import c3_policy as cp  # noqa: E402

JANK_SENS = (0.5, 1.0, 2.0)  # 百分点敏感性界限


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def stratified(per_block):
    """按 layer=(scene,init_temp) 汇总每层均值与区组数。"""
    layers = defaultdict(list)
    for pb in per_block:
        layers[tuple(pb["layer"])].append(pb["value"])
    return {L: {"n": len(v), "mean": round(sum(v) / len(v), 4)}
            for L, v in sorted(layers.items()) if all(x is not None for x in v)}


def paired_section(blocks, inter_blocks, a, b, metric, ratio=False):
    pb = ev.paired_bootstrap(blocks, a, b, metric, ratio=ratio)
    return pb


def completeness_discussion(blocks, inter, evals):
    """数据完整性 + 完整区组敏感性 + 负结果讨论 (计划 v2 §3.3/§4.3/§5)。"""
    proto = json.load(open(os.path.join(ROOT, "experiments", "c3_protocol_v2.json")))
    formal_ids = [b["block_id"] for b in proto["blocks"] if b["kind"] == "formal"]
    complete = {bid: arms for bid, arms in blocks.items() if len(arms) >= 6}
    partial = {bid: arms for bid, arms in blocks.items() if 0 < len(arms) < 6}
    missing = [bid for bid in formal_ids if bid not in blocks]
    comp_inter = {bid: arms for bid, arms in complete.items()
                  if any(a["scene"] in ev.INTERACTION_SCENES for a in arms.values())}
    L = ["## 数据完整性与讨论", ""]
    L.append(f"- 协议 formal 区组={len(formal_ids)} (read 6 / burst 6 / cpu_ui 6), "
             f"每区组 6 臂, 全量 108 轮。")
    L.append(f"- **完整区组 (6 臂)={len(complete)}**: " + ", ".join(sorted(complete)) + "。")
    if partial:
        for bid, arms in sorted(partial.items()):
            miss = sorted({a for a in ("fg_only", "fixed10", "fixed20", "current",
                                       "m3", "headroom")} - set(arms))
            L.append(f"- **部分区组** {bid}: {len(arms)}/6 臂, 缺 {miss}。")
    if missing:
        L.append(f"- **缺失区组** ({len(missing)}): " + ", ".join(missing) + "。")
    L.append("")
    L.append("### 完整区组敏感性 (仅 6 臂完整区组, 同口径 bootstrap)")
    L.append("")
    if complete:
        pb_r = ev.paired_bootstrap(complete, "headroom", "m3", "effective_tps", ratio=True)
        pb_a = ev.paired_bootstrap(complete, "headroom", "m3", "effective_tps", ratio=False)
        L.append(f"- 主假设比值减一: 均值={fmt(pb_r.get('mean_diff'), 4)} "
                 f"双侧95%=[{fmt(pb_r.get('ci_lo'), 4)}, {fmt(pb_r.get('ci_hi'), 4)}] "
                 f"区组={pb_r.get('n_blocks')}")
        L.append(f"- 主假设绝对差: 均值={fmt(pb_a.get('mean_diff'))} tok/s "
                 f"双侧95%=[{fmt(pb_a.get('ci_lo'))}, {fmt(pb_a.get('ci_hi'))}]")
        for ref in ("fg_only", "m3"):
            pbj = ev.paired_bootstrap(comp_inter, "headroom", ref, "jank_pct")
            u = pbj.get("upper95")
            L.append(f"- 前台 headroom−{ref} 卡顿增量上界95={fmt(u)}pp "
                     f"(≤1pp {'PASS' if (u is not None and u <= 1.0) else 'FAIL'}, "
                     f"区组={pbj.get('n_blocks')})")
    L.append("")
    L.append("### 讨论")
    L.append("")
    L.append("- **负结果 (主假设不成立)**: 无论含部分 cpu_ui_12 的汇总口径还是仅完整 "
             "read+burst 区组, headroom 相对 m3 的吞吐增益均未达到 ≥10% 且配对增益 "
             "95% 下界>0 的判据。完整 read+burst 区组 headroom≈m3 (增益点估计小且 CI 含 0); "
             "汇总口径被部分 cpu_ui_12 拉低 (该区组 headroom 热保护暂停率≈97.7%→tps=0, "
             "m3=1.318)。结论: 允许 CPU 降档的 headroom 策略未能在前台流畅约束下带来"
             "显著的后台吞吐增益。")
    L.append("- **机制**: headroom 仅 g10 可用 (需求表 usable=[10]); quiet 越过 41.11°C "
             "cap 转档阈值后 cap 58.72→51.74 (H 6.98→0), 叠加 predicted_touch_redline "
             "使大部分控制期暂停 (挡位大段 −1), 累计 token 仅前期短暂增长后持平。"
             "read/burst 代表轨迹已实证。")
    L.append("- **前台质量门槛 PASS**: headroom 相对 fg_only/m3 的卡顿增量单侧95%上界"
             "均≤1pp (0.5/1/2pp 敏感性均 PASS), 即允许降档未恶化前台流畅。")
    L.append("- **工程比较 NO**: headroom 吞吐低于 current/fixed10/fixed20 (增益为负), "
             "不满足非劣且增益>0; 原调度器 (current) 与固定高挡吞吐更高。")
    L.append("- **实时可用性**: 整拍计算+通信 P95≈1.42s<4s PASS, 超时率 0%<1% PASS; "
             "但模型 P95 max≈121ms>100ms FAIL (多轮 burst/read 亦≈110ms, 非仅 cpu_ui), "
             "属单拍模型计算偶发超阈, 整拍 4s 预算仍宽裕。")
    L.append("- **cpu_ui 限制 (实验未完成)**: cpu_ui 场景 NPU 臂在冻结 c3_fg_script.sh 的 "
             "`input swipe` (Java app_process) 于 NPU 推理+4 核 CPU 负载下偶发饿死挂起"
             "(远程脚本 mid-run 停滞, 主机 fg_script.wait(30) 超时); fg_only (无 NPU) 可完成。"
             "设备重启 (清除 6 天 uptime 的 adb/USB 退化) 后仅 cpu_ui_12 凑齐 5/6 臂"
             "(缺 current, 含 2 次热保护 hard_limit 停载), cpu_ui_13–17 未能完成。"
             "按计划 §3.3 未完成配对单列, 不改冻结代码/刺激; 前台门槛以完整 burst 交互"
             "区组为主评估。负结果已由完整 read+burst 72 轮充分确立。")
    L.append("- **失败清单不可删**: 含 round20 合作停载 (powerserve_early_exit) 与 3 次"
             "热保护 hard_limit 停载 (burst_10/cpu_ui_12 fixed10/fixed20), 均保留原记录。")
    L.append("")
    return L


def completeness_generic(blocks, inter, evals, proto, j):
    """协议驱动的完整性 + 数据驱动讨论 (非 formal1 专用, 用于 v3 等后续 stamp)。

    与 completeness_discussion 区别: 期望区组/臂数取自传入协议, 讨论结论全部
    由本次 judgment 与逐轮数据算出, 不沿用 formal1 叙事。
    """
    arms = proto.get("arms", [])
    n_arm = len(arms)
    exp_ids = [b["block_id"] for b in proto.get("blocks", [])]
    complete = {bid: a for bid, a in blocks.items() if len(a) >= n_arm}
    partial = {bid: a for bid, a in blocks.items() if 0 < len(a) < n_arm}
    missing = [bid for bid in exp_ids if bid not in blocks]
    L = ["## 数据完整性与讨论", ""]
    L.append(f"- 协议 {os.path.basename(proto.get('_path', 'protocol'))} 区组={len(exp_ids)}, "
             f"每区组 {n_arm} 臂 ({'/'.join(arms)}), 全量 {len(exp_ids)*n_arm} 轮。")
    L.append(f"- 实采 {len(evals)} 轮 / {len(blocks)} 区组; "
             f"**完整区组 ({n_arm} 臂)={len(complete)}**: "
             + (", ".join(sorted(complete)) or "无") + "。")
    for bid, a in sorted(partial.items()):
        L.append(f"- **部分区组** {bid}: {len(a)}/{n_arm} 臂, "
                 f"缺 {sorted(set(arms) - set(a))}。")
    if missing:
        L.append(f"- **缺失区组** ({len(missing)}): " + ", ".join(missing) + "。")
    L.append("")

    # 分场景配对 (本协议层数少, 场景分列比汇总更有信息量)
    L.append("### 分场景配对 (headroom vs m3, 同口径 bootstrap)")
    L.append("")
    L.append("| 场景 | 区组 | 比值减一 | 比值双侧95% | 绝对差 (tok/s) | 绝对差双侧95% |")
    L.append("|---|---|---|---|---|---|")
    for sc in sorted(set(e["scene"] for e in evals)):
        sub = {bid: a for bid, a in blocks.items()
               if any(x["scene"] == sc for x in a.values())}
        r = ev.paired_bootstrap(sub, "headroom", "m3", "effective_tps", ratio=True)
        d = ev.paired_bootstrap(sub, "headroom", "m3", "effective_tps")
        L.append(f"| {sc} | {r['n_blocks']} | {fmt(r.get('mean_diff'), 4)} | "
                 f"[{fmt(r.get('ci_lo'), 4)}, {fmt(r.get('ci_hi'), 4)}] | "
                 f"{fmt(d.get('mean_diff'))} | "
                 f"[{fmt(d.get('ci_lo'))}, {fmt(d.get('ci_hi'))}] |")
    L.append("")

    # 臂级均值 (含暂停率与热峰值, 用于机制归因)
    L.append("### 臂级均值")
    L.append("")
    L.append("| 臂 | 轮数 | effective_tps | 暂停率 | 卡顿% | quiet_max°C |")
    L.append("|---|---|---|---|---|---|")
    for arm in sorted(set(e["arm"] for e in evals)):
        rows = [e for e in evals if e["arm"] == arm]
        eff = [e["effective_tps"] for e in rows if e.get("effective_tps") is not None]
        pr = [e["pause_rate"] for e in rows if e.get("pause_rate") is not None]
        jk = [e["jank_pct"] for e in rows if e.get("jank_pct") is not None]
        L.append(f"| {arm} | {len(rows)} | "
                 f"{fmt(sum(eff)/len(eff)) if eff else '—'} | "
                 f"{fmt(sum(pr)/len(pr), 4) if pr else '—'} | "
                 f"{fmt(sum(jk)/len(jk)) if jk else '—'} | "
                 f"{fmt(max((e.get('quiet_max_C') or 0) for e in rows))} |")
    L.append("")

    L.append("### 讨论")
    L.append("")
    mh = j.get("main_hypothesis", {})
    gain, lo = mh.get("mean_ratio_minus_one"), mh.get("gain_ci_lo")
    verdict = ("PASS" if (mh.get("pass_ratio_ge_10pct")
                         and mh.get("pass_gain_lower_gt0")) else "FAIL")
    L.append(f"- **主假设 {verdict}**: headroom vs m3 比值减一={fmt(gain, 4)} "
             f"(门槛 ≥10%={'PASS' if mh.get('pass_ratio_ge_10pct') else 'FAIL'}), "
             f"配对增益双侧95%=[{fmt(mh.get('gain_ci_lo'))}, {fmt(mh.get('gain_ci_hi'))}] "
             f"(下界>0={'PASS' if mh.get('pass_gain_lower_gt0') else 'FAIL'})。")
    fg = j.get("foreground_quality", {})
    for k, v in fg.items():
        if v.get("insufficient"):
            L.append(f"- **前台质量 {k}**: 证据不足 (本协议无该参照臂)。")
        else:
            L.append(f"- **前台质量 {k}**: 增量上界95={fmt(v.get('upper95_pp'))}pp "
                     f"≤1pp={'PASS' if v.get('pass_le_1pp') else 'FAIL'} "
                     f"(区组={v.get('n_blocks')})。")
    for base, v in j.get("engineering_comparison", {}).items():
        if v.get("tps_gain_mean") is None:
            continue
        L.append(f"- **工程比较 vs {base}**: 吞吐增益={fmt(v['tps_gain_mean'])} tok/s "
                 f"区间=[{fmt(v['tps_ci_lo'])}, {fmt(v['tps_ci_hi'])}], "
                 f"非劣且增益>0={'YES' if v['better_if_noninferior_and_gain'] else 'NO'}。")
    rt = j.get("realtime", {})
    L.append(f"- **实时可用性**: 模型 P95 max={fmt(rt.get('model_p95_ms_max'), 2)}ms "
             f"(≤100 {'PASS' if rt.get('pass_model_le_100ms') else 'FAIL'}), "
             f"整拍 P95 max={fmt(rt.get('full_tick_p95_s_max'))}s "
             f"(<4 {'PASS' if rt.get('pass_full_tick_lt_4s') else 'FAIL'}), "
             f"超时率={fmt(rt.get('timeout_rate_max'), 4)} "
             f"(<1% {'PASS' if rt.get('pass_timeout_lt_1pct') else 'FAIL'})。")
    fails = j.get("failures", [])
    L.append(f"- **失败清单**: {len(fails)} 条"
             + (" (" + ", ".join(f"{f['tag']}:{f.get('abort_reason') or f.get('error')}"
                                 for f in fails) + ")" if fails else " (零失败)") + "。")
    L.append("- **机制与限制**: 逐拍暂停原因/挡位分布/running_tps 与 formal1 对照见 "
             "`c3v3_pilot_summary.json` (由 c3_report_v3.py 生成)。")
    L.append("")
    return L


def md_paired(title, pb, unit=""):
    lines = [f"### {title}", ""]
    if pb.get("insufficient"):
        lines.append(f"证据不足 (有效层=0, 配对区组={pb['n_blocks']})。")
        lines.append("")
        return lines, []
    lines.append(f"- 平均差={fmt(pb['mean_diff'])}{unit}  "
                 f"双侧95%=[{fmt(pb['ci_lo'])}, {fmt(pb['ci_hi'])}]  "
                 f"单侧95%上界={fmt(pb['upper95'])}  "
                 f"区组={pb['n_blocks']}  层={pb['n_layers']}")
    strat = stratified(pb["per_block"])
    if strat:
        lines.append("- 分层 (scene, init_temp): " + "; ".join(
            f"{L[0]}@{L[1]}: n={s['n']} mean={fmt(s['mean'])}"
            for L, s in strat.items()))
    lines.append("")
    lines.append("| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |")
    lines.append("|---|---|---|---|---|---|")
    rows = []
    for p in pb["per_block"]:
        lines.append(f"| {p['block_id']} | {p['layer'][0]}@{p['layer'][1]} | "
                     f"{fmt(p['arm_a'])} | {fmt(p['arm_b'])} | "
                     f"{fmt(p['value'], 4)} | {fmt(p['diff'], 4)} |")
        rows.append({"comparison": title, "block_id": p["block_id"],
                     "scene": p["layer"][0], "init_temp": p["layer"][1],
                     "arm_a": p["arm_a"], "arm_b": p["arm_b"],
                     "value": p["value"], "diff": p["diff"]})
    lines.append("")
    return lines, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--eval", default=None, help="eval json 路径 (默认 c3_eval_<stamp>.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--protocol", default=None,
                    help="协议 json 路径; 给定时用协议驱动的完整性/数据驱动讨论 "
                         "(默认沿用 formal1 专用口径, 保证 formal1 报告逐字节不变)")
    args = ap.parse_args()
    proto = None
    if args.protocol:
        proto = json.load(open(args.protocol))
        proto["_path"] = args.protocol
    ep = args.eval or os.path.join(RESULTS, f"c3_eval_{args.stamp}.json")
    data = json.load(open(ep))
    evals = data["per_round"]
    j = data.get("judgment") or {}
    blocks = ev.by_block(evals)
    inter = {bid: arms for bid, arms in blocks.items()
             if any(a["scene"] in ev.INTERACTION_SCENES for a in arms.values())}

    L = []
    L.append(f"# C3 正式对照统计报告 — {args.stamp}")
    L.append("")
    L.append(f"- 轮数={j.get('n_rounds', len(evals))}  区组={j.get('n_blocks')}  "
             f"交互区组={j.get('n_interaction_blocks')}")
    L.append(f"- bootstrap: 场景×温度等权, 层内完整区组有放回 {ev.N_BOOT} 次, "
             f"共用索引, seed={ev.SEED}; 双侧 2.5/97.5, 单侧上界 95。")
    L.append("- 每层仅 3 组, 区间仅供该设备工程判定; 缺失严重或区间过宽记证据不足。"
             if proto is None else
             f"- 每层 {len(blocks)//max(1, len(set((e['scene'], e['init_temp']) for e in evals)))} 组, "
             "区间仅供该设备工程判定; 缺失严重或区间过宽记证据不足。")
    L.append("")

    # 门槛判定 (§4.3 顺序 1-4)
    L.append("## 判定顺序 (§4.3)")
    L.append("")
    fg = j.get("foreground_quality", {})
    L.append("### 1 前台质量 (交互区组 headroom vs fg_only / m3)")
    for k, v in fg.items():
        if v.get("insufficient"):
            L.append(f"- {k}: 证据不足 (本协议无该参照臂, 区组={v.get('n_blocks')})")
        else:
            L.append(f"- {k}: 增量均值={fmt(v.get('mean_increment_pp'))}pp  "
                     f"单侧95%上界={fmt(v.get('upper95_pp'))}pp  "
                     f"≤1pp={'PASS' if v.get('pass_le_1pp') else 'FAIL'}  "
                     f"区组={v.get('n_blocks')}")
    mh = j.get("main_hypothesis", {})
    L.append("")
    L.append("### 2 主假设 (headroom vs m3 吞吐)")
    L.append(f"- 平均比值减一={fmt(mh.get('mean_ratio_minus_one'), 4)}  "
             f"≥10%={'PASS' if mh.get('pass_ratio_ge_10pct') else 'FAIL'}")
    L.append(f"- 配对增益双侧95%=[{fmt(mh.get('gain_ci_lo'))}, "
             f"{fmt(mh.get('gain_ci_hi'))}]  下界>0="
             f"{'PASS' if mh.get('pass_gain_lower_gt0') else 'FAIL'}")
    L.append(f"- 比值区间=[{fmt(mh.get('ratio_ci_lo'))}, {fmt(mh.get('ratio_ci_hi'))}]")
    eng = j.get("engineering_comparison", {})
    L.append("")
    L.append("### 3 工程比较 (headroom vs current/fixed10/fixed20)")
    for base, v in eng.items():
        L.append(f"- vs {base}: 吞吐增益={fmt(v.get('tps_gain_mean'))}  "
                 f"区间=[{fmt(v.get('tps_ci_lo'))}, {fmt(v.get('tps_ci_hi'))}]  "
                 f"卡顿增量上界={fmt(v.get('jank_increment_upper95_pp'))}pp  "
                 f"非劣且增益>0={'YES' if v.get('better_if_noninferior_and_gain') else 'NO'}")
    rt = j.get("realtime", {})
    L.append("")
    L.append("### 4 实时可用性 (动态臂)")
    L.append(f"- 模型 P95 max={fmt(rt.get('model_p95_ms_max'), 2)}ms "
             f"(≤100 {'PASS' if rt.get('pass_model_le_100ms') else 'FAIL'})")
    L.append(f"- 整拍计算+通信 P95 max={fmt(rt.get('full_tick_p95_s_max'))}s "
             f"(<4 {'PASS' if rt.get('pass_full_tick_lt_4s') else 'FAIL'})")
    L.append(f"- 超时率 max={fmt(rt.get('timeout_rate_max'), 4)} "
             f"(<1% {'PASS' if rt.get('pass_timeout_lt_1pct') else 'FAIL'})")
    L.append(f"- 拍间隔 P95 max={fmt(rt.get('tick_interval_p95_s_max'))}s (仅诊断)")
    L.append("")

    # 数据完整性 + 完整区组敏感性 + 讨论
    L += (completeness_discussion(blocks, inter, evals) if proto is None
          else completeness_generic(blocks, inter, evals, proto, j))

    # 卡顿敏感性
    L.append("## 卡顿界限敏感性 (交互区组 headroom vs fg_only / m3)")
    L.append("")
    L.append("| 参照 | 上界95 (pp) | ≤0.5pp | ≤1pp | ≤2pp |")
    L.append("|---|---|---|---|---|")
    for ref in ("fg_only", "m3"):
        pb = ev.paired_bootstrap(inter, "headroom", ref, "jank_pct")
        u = pb.get("upper95")
        if u is None:
            L.append(f"| {ref} | — | 证据不足 | 证据不足 | 证据不足 |")
        else:
            L.append(f"| {ref} | {fmt(u)} | " + " | ".join(
                ("PASS" if u <= b else "FAIL") for b in JANK_SENS) + " |")
    L.append("")

    # 原始配对值
    L.append("## 全部原始配对值")
    L.append("")
    all_rows = []
    blk_label = "全18区组" if proto is None else f"全{len(blocks)}区组"
    specs = [
        (f"主假设: headroom/m3 吞吐比值减一 ({blk_label})", blocks, "headroom", "m3",
         "effective_tps", True, ""),
        (f"主假设: headroom−m3 吞吐绝对差 ({blk_label})", blocks, "headroom", "m3",
         "effective_tps", False, " tok/s"),
        ("前台: headroom−m3 卡顿增量 (交互区组)", inter, "headroom", "m3",
         "jank_pct", False, " pp"),
        ("前台: headroom−fg_only 卡顿增量 (交互区组)", inter, "headroom", "fg_only",
         "jank_pct", False, " pp"),
    ]
    for base in ("current", "fixed10", "fixed20"):
        specs.append((f"工程: headroom−{base} 吞吐增益 ({blk_label})", blocks,
                      "headroom", base, "effective_tps", False, " tok/s"))
        specs.append((f"工程: headroom−{base} 卡顿增量 (交互区组)", inter,
                      "headroom", base, "jank_pct", False, " pp"))
    for title, blk, a, b, metric, ratio, unit in specs:
        pb = paired_section(blk, inter, a, b, metric, ratio=ratio)
        sec, rows = md_paired(title, pb, unit)
        L += sec
        all_rows += rows

    # 失败清单
    L.append("## 失败清单 (保护停载/超时/崩溃/零token 计失败, 不可删)")
    L.append("")
    fails = j.get("failures", [])
    if fails:
        L.append("| tag | arm | abort_reason | error |")
        L.append("|---|---|---|---|")
        for f in fails:
            L.append(f"| {f['tag']} | {f['arm']} | {f.get('abort_reason')} | "
                     f"{f.get('error')} |")
    else:
        L.append("无失败。")
    L.append("")

    # 逐轮表
    L.append("## 逐轮表")
    L.append("")
    L.append("| tag | 区组 | arm | 场景 | 初温 | 起始quiet | tps | jank% | 帧 | "
             "首秒jank% | quiet_max | D/T | 暂停率 | ticks | abort |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    per_csv = []
    for e in sorted(evals, key=lambda x: x["tag"]):
        L.append(f"| {e['tag']} | {e.get('block_id')} | {e['arm']} | {e['scene']} | "
                 f"{fmt(e.get('init_temp'), 2)} | {fmt(e.get('start_quiet'), 2)} | "
                 f"{fmt(e.get('effective_tps'))} | {fmt(e.get('jank_pct'))} | "
                 f"{e.get('frames')} | {fmt(e.get('first_second_jank_pct'))} | "
                 f"{fmt(e.get('quiet_max_C'), 2)} | {fmt(e.get('cap_D_over_T'))} | "
                 f"{fmt(e.get('pause_rate'))} | {e.get('n_ticks')} | "
                 f"{e.get('abort_reason') or '—'} |")
        per_csv.append(e)
    L.append("")

    out_md = args.out or os.path.join(RESULTS, f"c3_report_{args.stamp}.md")
    with open(out_md, "w") as f:
        f.write("\n".join(L))
    # CSV: 逐轮 + 原始配对
    pcsv = os.path.join(RESULTS, f"c3_per_round_{args.stamp}.csv")
    if per_csv:
        keys = list(per_csv[0].keys())
        with open(pcsv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(per_csv)
    qcsv = os.path.join(RESULTS, f"c3_paired_{args.stamp}.csv")
    if all_rows:
        with open(qcsv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"[report_c3] {len(evals)} 轮 → {out_md}", flush=True)
    print(f"  逐轮 CSV: {pcsv}\n  配对 CSV: {qcsv} ({len(all_rows)} 行)", flush=True)


if __name__ == "__main__":
    main()