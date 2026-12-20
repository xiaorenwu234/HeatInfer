"""C3 真机协议排程生成器 (计划 v2 §3.3)。

生成 experiments/c3_protocol_v2.json: 20 个区组 (2 预试 + 18 正式),
六臂平衡拉丁方顺序。确定性, 随机种子 20261218, 不触设备。

平衡性质 (正式, 每场景内 6 区组 = 2 初态 x 3 重复):
  - 6x6 拉丁方: 每臂在每个顺序位置恰好出现一次。
  - Williams 设计: 每个有向相邻策略对恰好出现一次 (6 序列 x 5 相邻 = 30
    = 6 x 5 全部有序对)。一阶携带效应平衡。
前台脚本起始相位按区组平移 0/1/2/3 s, 组内各臂相同 (§3.2)。

用法: python3 gen_c3_protocol.py [--out experiments/c3_protocol_v2.json]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SEED = 20261218
ARMS = ["fg_only", "fixed10", "fixed20", "current", "m3", "headroom"]
SCENES = ["read", "burst", "cpu_ui"]
INIT_TEMPS = [40.00, 40.60]
REPEATS = 3
PILOT_BLOCKS = 2
PILOT_DURATION_S = 120
FORMAL_DURATION_S = 180
CONTROL_PERIOD_S = 4.0
HORIZON_S = 30
RECOVERY_OBSERVE_S = 30
QUIET_PAUSE_C = 41.5
CAP_ENTRY_C = 41.11
INIT_CAP_PCT = 58.72
TPS_PRIOR = {"5": 35.85, "10": 31.87, "20": 23.90, "40": 15.93, "80": 7.97}

# 每 60 s 前台脚本 (§3.2), 时间单位秒, 滑动均 300 ms 纵向交替。
SCENE_SCRIPTS = {
    "read": {"period_s": 60, "swipes": [{"t": 8, "dur_ms": 300},
                                        {"t": 28, "dur_ms": 300},
                                        {"t": 48, "dur_ms": 300}],
             "cpu_load": []},
    "burst": {"period_s": 60,
              "swipe_windows": [[5, 15], [25, 35], [45, 55]],
              "swipe_interval_s": 1, "dur_ms": 300, "cpu_load": []},
    "cpu_ui": {"period_s": 60,
               "swipe_windows": [[5, 15], [25, 35], [45, 55]],
               "swipe_interval_s": 1, "dur_ms": 300,
               "cpu_load": [[10, 25], [40, 55]],
               "cpu_load_cores": "4-7"},
}


def williams_design(n):
    """n 臂 Williams 平衡拉丁方 (n 偶数标准构造, 奇数回退循环拉丁方)。

    返回 n 行 n 列索引矩阵: 每列含全部 n 臂 (拉丁方), 且每个有向相邻对
    恰好出现一次 (偶数 n 一阶携带平衡)。"""
    if n % 2 == 0:
        row = [0]
        lo, hi = 1, n - 1
        while lo <= hi:
            row.append(lo)
            if hi != lo:
                row.append(hi)
            lo += 1
            hi -= 1
        row = row[:n]
    else:
        row = list(range(n))
    return [[(x + r) % n for x in row] for r in range(n)]


def balance_checks(design, n):
    """验证拉丁方 + 有向相邻对平衡。"""
    cols_ok = all(sorted(design[r][c] for r in range(n)) == list(range(n))
                  for c in range(n))
    rows_ok = all(sorted(row) == list(range(n)) for row in design)
    pairs = {}
    for row in design:
        for a, b in zip(row, row[1:]):
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
    expected = n * (n - 1)
    directed_ok = (len(pairs) == expected
                   and all(v == 1 for v in pairs.values()))
    return {"latin_columns": bool(cols_ok), "latin_rows": bool(rows_ok),
            "directed_adjacent_pairs_balanced": bool(directed_ok),
            "n_directed_pairs": len(pairs), "expected_pairs": expected,
            "all_pass": bool(cols_ok and rows_ok and directed_ok)}


def build_protocol():
    n = len(ARMS)
    design = williams_design(n)
    checks = balance_checks(design, n)
    if not checks["all_pass"]:
        raise RuntimeError(f"拉丁方平衡校验失败: {checks}")
    blocks = []
    # 预试 2 区组: 仅检查测量/控制/保护/耗时, 不进入主结果。
    for b in range(PILOT_BLOCKS):
        order = [ARMS[i] for i in design[b % n]]
        blocks.append({
            "block_id": f"pilot_{b}", "kind": "pilot",
            "scene": SCENES[b % len(SCENES)],
            "init_temp_C": INIT_TEMPS[b % len(INIT_TEMPS)],
            "repeat": b, "phase_offset_s": b % 4,
            "duration_s": PILOT_DURATION_S,
            "order": order,
            "rounds": [{"arm": a, "duration_s": PILOT_DURATION_S}
                       for a in order],
            "enters_main_result": False})
    # 正式: 每场景 6 区组 (2 初态 x 3 重复) 用同一 6x6 拉丁方。
    bid = 0
    for scene in SCENES:
        for r in range(n):
            temp = INIT_TEMPS[r % len(INIT_TEMPS)]
            repeat = r // len(INIT_TEMPS)
            order = [ARMS[i] for i in design[r]]
            blocks.append({
                "block_id": f"formal_{scene}_{bid:02d}", "kind": "formal",
                "scene": scene, "init_temp_C": temp, "repeat": repeat,
                "phase_offset_s": bid % 4,
                "duration_s": FORMAL_DURATION_S,
                "order": order,
                "rounds": [{"arm": a, "duration_s": FORMAL_DURATION_S}
                           for a in order],
                "enters_main_result": True})
            bid += 1
    formal_rounds = sum(len(b["rounds"]) for b in blocks
                        if b["kind"] == "formal")
    pilot_rounds = sum(len(b["rounds"]) for b in blocks
                       if b["kind"] == "pilot")
    return {
        "version": "v2", "date": "2026-12-18",
        "parent_commit": "2a81358", "v1_status": "作废",
        "seed": SEED, "arms": ARMS, "scenes": SCENES,
        "init_temps_C": INIT_TEMPS, "repeats": REPEATS,
        "control_period_s": CONTROL_PERIOD_S, "horizon_s": HORIZON_S,
        "recovery_observe_s": RECOVERY_OBSERVE_S,
        "init_cap_pct": INIT_CAP_PCT,
        "guards": {"quiet_pause_C": QUIET_PAUSE_C,
                   "cap_entry_C": CAP_ENTRY_C,
                   "quiet_window_C": [33.0, 48.0]},
        "tps_prior": TPS_PRIOR,
        "scene_scripts": SCENE_SCRIPTS,
        "pilot": {"blocks": PILOT_BLOCKS, "rounds": pilot_rounds,
                  "duration_s": PILOT_DURATION_S,
                  "note": "仅检查测量/控制/保护/耗时, 不进入主结果"},
        "formal": {"scenes": len(SCENES), "temps": len(INIT_TEMPS),
                   "repeats": REPEATS, "arms": n,
                   "blocks": len(SCENES) * n, "rounds": formal_rounds,
                   "duration_s": FORMAL_DURATION_S},
        "balance_checks": checks,
        "design_indices": design,
        "blocks": blocks,
        "notes": [
            "每轮结束后台停载, 前台静态 30 s 记录恢复, 观察期不算吞吐分母。",
            "组内实际起始 quiet 极差目标 <=0.15°C; 起始 CPU7=58.72%。",
            "前台脚本起始相位按区组平移 0/1/2/3 s, 组内各臂相同。",
            "主试仅检查数据完整性和安全, 不看策略胜负决定是否提前结束。",
            "固定挡是请求值, 所有臂共用独立热保护和故障停载。",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        ROOT, "experiments", "c3_protocol_v2.json"))
    args = ap.parse_args()
    proto = build_protocol()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(proto, f, indent=2, ensure_ascii=False)
    print(f"[gen_c3_protocol] 写入 {args.out}")
    print(f"  区组: {len(proto['blocks'])} "
          f"(预试 {proto['pilot']['blocks']} + 正式 {proto['formal']['blocks']})")
    print(f"  轮次: 预试 {proto['pilot']['rounds']} + "
          f"正式 {proto['formal']['rounds']}")
    print(f"  平衡校验: {proto['balance_checks']}")


if __name__ == "__main__":
    main()