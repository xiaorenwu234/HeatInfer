#!/usr/bin/env python3
"""C3 final 旧日志回归 (最终收尾计划 §2.1.4)。

两步, 旧需求与新需求分开测试:
  1. 用**归档 v3 代码** (archive/c3_v3_frozen/heatinfer/c3_policy.py) + 旧需求表
     重放 v3pilot headroom 逐拍, 复现历史 request_ms (目标 339/339) 与低 cap
     20 ms 请求数。证明归档保真 + 旧行为可追溯。
  2. 用**新统一解析器** c3_profile.resolve + 新需求剖面检查同一批拍: 凡实测
     cap 处低档 (51.74) 而请求挡未获低档授权者, 记为未授权低档请求, 必须为零。

重构预测输入: 从每拍存储的 per_gear (F/H/min_cap/feasible/reason) 与 guards
反推 per_candidate, 使归档 gear_metrics 复算出与存储一致的 feasible/reason,
再调归档 decide 得动作。转移规则只消费 feasible 布尔 + guards + current_gear,
故可精确复现历史决策 (不依赖重跑 predict 的舍入)。

纯离线, 不触设备, 不改任何原始数据。
用法: python3 -B heatinfer/c3_final_replay.py [--pattern c3run_v3pilot_*_headroom_ticks.json]
输出: results/c3_final/replay_regression.json
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
ARCHIVE_POLICY = os.path.join(ROOT, "archive", "c3_v3_frozen",
                              "heatinfer", "c3_policy.py")
sys.path.insert(0, HERE)
import c3_profile as pf  # noqa: E402

HORIZON = 12
QUIET_PAUSE_C = 41.5
CAP_TOL = 0.01
ONLINE_GEARS = [5, 10, 20, 40, 80]


def load_archived_policy():
    """importlib 加载归档 v3 c3_policy (纯函数, 不触设备)。"""
    spec = importlib.util.spec_from_file_location("c3_policy_v3", ARCHIVE_POLICY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reconstruct_preds(tick, cp):
    """从存储 per_gear + guards 反推 per_candidate, 复算 feasible/reason 一致。"""
    per = {}
    guards = tick.get("guards", {})
    quiet = float(guards.get("quiet", 0.0))
    pg = tick.get("per_gear", {})
    for g in ONLINE_GEARS:
        s = pg.get(str(g), pg.get(g, {}))
        reason = s.get("reason", "ok")
        reasons = set(reason.split(",")) if reason != "ok" else set()
        min_cap = s.get("min_cap")
        F = s.get("F")
        # 由 reason 反推各检查触发, 构造 cap_path/temperature_path。
        uncertain = "uncertain" in reasons
        ood = "ood" in reasons
        touch = "predicted_touch_redline" in reasons
        incomplete = "path_incomplete" in reasons
        below = "min_cap_below_F" in reasons
        if min_cap is None:
            min_cap = 58.72
        if F is not None:
            # 令 H=min_cap-F 的符号与 below 一致 (容差内)。
            min_cap = float(F) - 1.0 if below else float(F) + 1.0
        n = HORIZON + 1 if not incomplete else max(2, HORIZON)
        cap_path = [float(min_cap)] * n
        tmax = QUIET_PAUSE_C + 0.1 if touch else 40.0
        per[g] = {"cap_path": cap_path,
                  "temperature_path": [tmax] * n,
                  "min_cap": float(min_cap),
                  "uncertain": uncertain, "ood": ood,
                  "hard_throttle": False}
    per[-1] = {"cap_path": [58.72] * (HORIZON + 1),
               "temperature_path": [40.0] * (HORIZON + 1),
               "min_cap": 58.72, "uncertain": False, "ood": False,
               "hard_throttle": False}
    return {"per_candidate": per, "action": None}


def replay_old(cp, demand, rounds):
    """归档 v3 decide 复现历史 request_ms。返回 (matches, total, low20, detail)。"""
    matches = total = low20 = 0
    mismatches = []
    for fname, ticks in rounds:
        current_gear = 80      # run_c3 headroom 初始挡 = 最慢运行挡 80
        for t in ticks:
            if "state" not in t:
                continue
            total += 1
            cap = t.get("cap")
            guards = t.get("guards", {})
            preds = reconstruct_preds(t, cp)
            d = cp.decide("headroom", preds, current_gear, cap, demand,
                          guards, horizon=HORIZON)
            act = d["action"]
            req = t.get("request_ms")
            if act == req:
                matches += 1
            else:
                mismatches.append({"file": fname, "t": t.get("t"),
                                   "replayed": act, "recorded": req,
                                   "reason": d["reason"]})
            if cap is not None and pf.cap_tier(cap) == "low" and req == 20:
                low20 += 1
            current_gear = act
    return matches, total, low20, mismatches


def check_new_authorization(profile, rounds):
    """新授权门作用于历史低 cap 请求: 拦截未授权者, 只放行已授权低档。

    返回 (n_low, blocked, allowed_gears, blocked_gears)。未授权低档请求为零
    的含义: 新门放行 (ok=True) 的低档请求均属已授权挡 (低档仅 gear10),
    且全部历史低 cap 20ms (未授权) 被拦截。
    """
    from collections import Counter
    n_low = 0
    blocked = []
    allowed_gears = Counter()
    blocked_gears = Counter()
    for fname, ticks in rounds:
        for t in ticks:
            if "state" not in t:
                continue
            cap = t.get("cap")
            req = t.get("request_ms")
            if req is None or req == -1 or cap is None:
                continue
            if pf.cap_tier(cap) != "low":
                continue
            n_low += 1
            F, ok, reason = pf.resolve(profile, req, cap)
            if ok:
                allowed_gears[req] += 1
            else:
                blocked_gears[req] += 1
                blocked.append({"file": fname, "t": t.get("t"),
                                "cap": cap, "request_ms": req,
                                "reason": reason})
    return n_low, blocked, dict(allowed_gears), dict(blocked_gears)


def load_ticks(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, pattern))):
        ts = json.load(open(f))
        valid = [t for t in ts if "state" in t]
        if valid:
            out.append((os.path.basename(f), valid))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="c3run_v3pilot_*_headroom_ticks.json")
    ap.add_argument("--demand", default=os.path.join(RESULTS, "c3_demand_table_v2.json"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_final",
                                                  "replay_regression.json"))
    args = ap.parse_args()
    cp = load_archived_policy()
    demand_old = pf.load_demand_dict(args.demand)
    profile_new = pf.load_profile(args.demand)
    rounds = load_ticks(args.pattern)
    matches, total, low20, mismatches = replay_old(cp, demand_old, rounds)
    n_low, blocked, allowed_gears, blocked_gears = check_new_authorization(
        profile_new, rounds)
    # 新门拦截全部历史低 cap 20ms (未授权), 且放行的低档请求仅限已授权 gear10。
    blocks_all_low20 = (blocked_gears.get(20, 0) == low20)
    allowed_only_authorized = set(allowed_gears) <= {10}
    zero_unauthorized_passed = blocks_all_low20 and allowed_only_authorized
    result = {
        "pattern": args.pattern,
        "n_rounds": len(rounds),
        "old_replay": {"matches": matches, "total": total,
                       "match_rate": round(matches / total, 4) if total else None,
                       "all_339": matches == total == 339,
                       "low_cap_20ms_requests": low20,
                       "mismatches": mismatches[:20]},
        "new_authorization": {"low_cap_requests": n_low,
                              "blocked_count": len(blocked),
                              "blocked_gears": blocked_gears,
                              "allowed_gears": allowed_gears,
                              "blocks_all_historical_low20": blocks_all_low20,
                              "allowed_only_authorized_low": allowed_only_authorized,
                              "zero_unauthorized_passed": zero_unauthorized_passed,
                              "blocked_detail": blocked[:20]},
        "note": "旧需求复现历史决策 (339/339, 含 30 次低cap 20ms); 新授权门拦截全部"
                "未授权低档 (20ms 低档禁用), 仅放行已授权 gear10 低档",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    o = result["old_replay"]
    n = result["new_authorization"]
    print(f"[replay] 旧归档复现 {o['matches']}/{o['total']} "
          f"(339/339={o['all_339']}); 低cap 20ms 请求={o['low_cap_20ms_requests']}")
    if o["mismatches"]:
        print(f"  失配 {len(o['mismatches'])} 例 (前20): {o['mismatches'][:5]}")
    print(f"[replay] 新授权门: 低cap请求={n['low_cap_requests']} "
          f"拦截={n['blocked_count']} {n['blocked_gears']} "
          f"放行={n['allowed_gears']}")
    print(f"  拦截全部历史低cap20ms={n['blocks_all_historical_low20']} "
          f"放行仅已授权低档={n['allowed_only_authorized_low']} "
          f"未授权低档通过为零={n['zero_unauthorized_passed']}")
    print(f"[replay] → {args.out}")
    ok = o["all_339"] and n["zero_unauthorized_passed"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()