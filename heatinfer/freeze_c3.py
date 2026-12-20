#!/usr/bin/env python3
"""C3 第三步冻结清单 (计划 v2 §5 第三步 "冻结版本与参数哈希")。

冻结内容:
  - C3 代码/设备脚本 sha256 (c3_policy/c3_state/run_c3/eval_c3/标定/转场/需求表/采样);
  - C2 冻结参数 + C3 挡位表/效率表 sha256 (沿用父版本 2a81358 接口);
  - 需求表 c3_demand_table_v2.json (R/B/F + 数据哈希 + §2.2.5 前提判定);
  - 协议: v1 用 experiments/c3_protocol_v2.json (20 区组拉丁方),
    v3 用 experiments/c3_protocol_v3_pilot.json (8 区组 3 臂小规模验证);
  - HeatInferCore HEAD commit;
  - 回归 test_c3_policy.py + predict/decide 延迟基准 (§4.3 顺序4 模型 P95≤100ms);
  - 静态守卫: run_c3 必须 PacedQnn(fast_loop=False), 不得打开快环。

预试 (12 轮) 通过后运行本脚本冻结, 正式 108 轮必须使用同一冻结版本。
用法: python3 -B heatinfer/freeze_c3.py [--bench-n 50] [--skip-tests]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402

RES = os.path.join(ROOT, "results")
CORE = os.path.join(ROOT, "HeatInferCore")
CODE_FILES = [
    "c3_policy.py", "c3_state.py", "run_c3.py", "eval_c3.py",
    "c3_calibrate_fg.py", "eval_c3_calibration.py",
    "c3_transition.py", "c3_eval_transition.py", "c3_demand_table.py",
    "gen_c3_protocol.py", "test_c3_policy.py", "freeze_c3.py",
    "sampler.sh", "c3_fg_probe.sh", "c3_fg_script.sh",
    "audit_c3_formal1.py", "c3_horizon_study.py", "c3_transition_v3.py",
]
PARAM_FILES = [
    "perf_headroom_params.json", "perf_residual_params.json",
    "perf_risk_params.json", "dual_params.json",
    "pace_v3_gears_npu_gears.json", "efficiency_sweep_214243.json",
]
DEMAND_FILE = "c3_demand_table_v2.json"
# 冻结版本 → 默认协议 (v1=formal1 六臂 20 区组; v3=C3v3 三臂 8 区组小规模验证)。
PROTOCOL_BY_VERSION = {
    1: os.path.join(ROOT, "experiments", "c3_protocol_v2.json"),
    3: os.path.join(ROOT, "experiments", "c3_protocol_v3_pilot.json"),
}
PROTOCOL = PROTOCOL_BY_VERSION[1]
MODEL_P95_MAX_MS = 100.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def static_guard():
    """run_c3 必须关闭快环 (§2.3): PacedQnn(fast_loop=False), 无 fast_loop=True。"""
    src = open(os.path.join(HERE, "run_c3.py")).read()
    ok = ("PacedQnn(device, tag, fast_loop=False)" in src
          and "fast_loop=True" not in src)
    return {"pass": bool(ok),
            "detail": "run_c3 PacedQnn fast_loop=False 且无快环入口"}


def latency_bench(env, n_calls):
    """predict+decide 单拍延迟 (合成特征, 与 test_c3_policy t1 同口径)。"""
    state = (41.0, 40.5, 40.0)
    hist = {k: 0.0 for k in ("slope10", "slope30", "slope60",
                             "pmean10", "pmean30", "pmean60",
                             "heat60", "t_since_stop", "z30", "z60", "z120")}
    demand = {g: {"R": 51.74, "B": 6.976} for g in cp.ONLINE_GEARS}
    guards = {"quiet": 40.0, "foreground_known": True,
              "switch_confirmed": True, "frame_ok": True, "quality_ok": True}
    # 预热 (import/缓存, 与 freeze_c2.latency_bench 同口径)。
    preds = cp.predict(env, state, hist, (1.5, 0.5), cp.INIT_CAP_PCT,
                       candidates=cp.ONLINE_GEARS)
    cp.decide("headroom", preds, 80, cp.INIT_CAP_PCT, demand, guards,
              horizon=cp.HORIZON_S)
    ms = []
    for _ in range(n_calls):
        t0 = time.perf_counter()
        preds = cp.predict(env, state, hist, (1.5, 0.5), cp.INIT_CAP_PCT,
                           candidates=cp.ONLINE_GEARS)
        cp.decide("headroom", preds, 80, cp.INIT_CAP_PCT, demand, guards,
                  horizon=cp.HORIZON_S)
        ms.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(ms, 95))
    return {"n_calls": n_calls, "p50_ms": round(float(np.median(ms)), 2),
            "p95_ms": round(p95, 2), "max_ms": round(float(max(ms)), 2),
            "pass": bool(p95 <= MODEL_P95_MAX_MS)}


def run_tests():
    r = subprocess.run([sys.executable, "-B",
                        os.path.join(HERE, "test_c3_policy.py")],
                       capture_output=True, text=True, cwd=ROOT)
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    return {"test_c3_policy": {"pass": r.returncode == 0,
                               "returncode": r.returncode, "tail": tail[0]}}


def demand_check():
    """需求表就绪 + §2.2.5 前提 (至少一个允许降档且转场达标的组合)。"""
    p = os.path.join(RES, DEMAND_FILE)
    if not os.path.exists(p):
        return {"present": False, "pass": False,
                "detail": "需求表未冻结 (先完成 trans1/trans2 + c3_demand_table)"}
    d = json.load(open(p))
    table = d.get("demand_per_gear", {})
    usable = [int(g) for g, v in table.items()
              if v.get("verified") and v.get("R") is not None
              and v["R"] < cp.INIT_CAP_PCT]
    premise = d.get("premise_met", len(usable) > 0)
    return {"present": True, "sha256": sha256(p),
            "data_hash_sha256": d.get("data_hash_sha256"),
            "usable_gears": sorted(usable), "premise_met": bool(premise),
            "B_prediction_pp": d.get("B_prediction_pp"),
            "pass": bool(premise and usable)}


def build_manifest(tests, latency, guard, demand, protocol_path=None):
    core_commit = None
    if os.path.isdir(os.path.join(CORE, ".git")):
        r = subprocess.run(["git", "-C", CORE, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        core_commit = r.stdout.strip() if r.returncode == 0 else None
    protocol_path = protocol_path or PROTOCOL
    proto = json.load(open(protocol_path))
    return {
        "artifact": "C3 frozen bundle (计划 v2 §5 第三步, 预试后冻结)",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parent_c2": "2a81358 (C2 B 级结项, 见 C2_closeout.md)",
        "core_commit": core_commit,
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__},
        "policy": {"control_period_s": cp.CONTROL_PERIOD_S,
                   "horizon_s": cp.HORIZON_S,
                   "online_gears": cp.ONLINE_GEARS,
                   "quiet_pause_C": cp.QUIET_PAUSE_C,
                   "cap_entry_C": cp.CAP_ENTRY_C,
                   "init_cap_pct": cp.INIT_CAP_PCT,
                   "arms": list(cp.ARMS),
                   "fast_loop": False},
        "protocol": {"path": os.path.relpath(protocol_path, ROOT),
                     "sha256": sha256(protocol_path),
                     "n_blocks": len(proto["blocks"]),
                     "n_pilot_rounds": sum(len(b["rounds"]) for b in proto["blocks"]
                                           if b["kind"] == "pilot"),
                     "n_formal_rounds": sum(len(b["rounds"]) for b in proto["blocks"]
                                            if b["kind"] == "formal")},
        "demand": demand,
        "code_sha256": {f: sha256(os.path.join(HERE, f))
                        for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))},
        "params_sha256": {f: sha256(os.path.join(RES, f))
                          for f in PARAM_FILES if os.path.exists(os.path.join(RES, f))},
        "freeze_verification": {"tests": tests, "latency": latency,
                                "fastloop_guard": guard},
        "eval_seed": 20261218,
        "note": "正式 108 轮须使用本清单同一代码/参数/需求表/协议; "
                "任何变更须重新冻结并重跑预试。",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-n", type=int, default=50)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--allow-pending-demand", action="store_true",
                    help="需求表未就绪时仍出清单 (预试前调试用, 非正式冻结)")
    ap.add_argument("--version", type=int, default=1,
                    help="冻结版本号 (v1=formal1, v3=C3v3 改进)")
    ap.add_argument("--protocol", default=None,
                    help="协议 json 路径 (默认按 --version 选 v2/v3_pilot)")
    args = ap.parse_args()
    protocol_path = args.protocol or PROTOCOL_BY_VERSION.get(
        args.version, PROTOCOL_BY_VERSION[1])

    env = cp.load_env()
    guard = static_guard()
    print(f"[freeze_c3] 快环守卫: {'PASS' if guard['pass'] else 'FAIL'}", flush=True)
    latency = latency_bench(env, args.bench_n)
    print(f"[freeze_c3] predict+decide P95={latency['p95_ms']}ms "
          f"(目标≤{MODEL_P95_MAX_MS:.0f}ms) "
          f"{'PASS' if latency['pass'] else 'FAIL'}", flush=True)
    tests = {} if args.skip_tests else run_tests()
    for t, r in tests.items():
        print(f"[freeze_c3] {t}: {'PASS' if r['pass'] else 'FAIL'}", flush=True)
    demand = demand_check()
    print(f"[freeze_c3] 需求表: present={demand['present']} "
          f"usable={demand.get('usable_gears')} "
          f"premise_met={demand.get('premise_met')} "
          f"{'PASS' if demand['pass'] else 'PENDING/FAIL'}", flush=True)

    manifest = build_manifest(tests, latency, guard, demand, protocol_path)
    suffix = f"_v{args.version}" if args.version > 1 else ""
    manifest["version"] = args.version
    if args.version > 1:
        n_rounds = sum(len(b["rounds"]) for b in
                       json.load(open(protocol_path))["blocks"])
        manifest["artifact"] = (f"C3v{args.version} frozen bundle "
                                "(C3v3 针对性改进计划 Phase 3.3)")
        manifest["note"] = (
            f"C3v{args.version} 验证 {n_rounds} 轮须使用本清单同一代码/参数/需求表/协议; "
            "任何变更须重新冻结。formal1 (v1) 产物为历史记录, 不被本清单覆盖。")
        manifest["v3_changes"] = {
            "horizon_s": [30, cp.HORIZON_S],
            "demand_file": ["c3_demand_table_v1.json", DEMAND_FILE],
            "fixed_arm_thermal_pause": True,
            "running_tps_metric": True,
            "fg_probe_readiness_wait": True,
            "paired_bootstrap": "ratio-of-grand-means (零吞吐不再排除整层)",
        }
    manifest_path = os.path.join(RES, f"c3_freeze_manifest{suffix}.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    all_pass = bool(guard["pass"] and latency["pass"] and demand["pass"]
                    and all(r["pass"] for r in tests.values()))
    report = {"tests": tests, "latency": latency, "fastloop_guard": guard,
              "demand": demand, "all_pass": all_pass,
              "pending_demand_ok": bool(args.allow_pending_demand
                                        and not demand["present"])}
    report_path = os.path.join(RES, f"c3_freeze_report{suffix}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"[freeze_c3] {'ALL PASS' if all_pass else 'FAIL/PENDING'} "
          f"→ {os.path.basename(manifest_path)} / {os.path.basename(report_path)}", flush=True)
    if all_pass:
        sys.exit(0)
    sys.exit(0 if report["pending_demand_ok"] else 1)


if __name__ == "__main__":
    main()