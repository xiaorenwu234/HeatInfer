#!/usr/bin/env python3
"""C3 final 冻结清单 (§2/§6: P2/P3 须冻结确认版, SHA-256 零失配)。

build: 对 final 代码链 + 需求表 + D2 证据文件算 SHA-256 写 manifest。
verify: 重算比对, 任一失配抛 RuntimeError (版本适配器拒绝运行)。
已存在且哈希一致 → 复用; 不一致 → 拒绝, 须显式 --refreeze (记录原因)。
用法:
  python3 -B heatinfer/c3_final_freeze.py --build --stamp p2f1 [--refreeze]
  python3 -B heatinfer/c3_final_freeze.py --verify
"""
import argparse
import hashlib
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
MANIFEST = os.path.join(FINAL_DIR, "p2_freeze_manifest.json")

CODE_FILES = [
    "c3_profile.py", "c3_final_policy.py", "c3_final_guards.py",
    "run_c3_final.py", "c3_policy.py", "c3_state.py", "c3_calibrate_fg.py",
    "run_c3.py", "freeze_c2.py", "perf_headroom.py", "perf_residual.py",
    "fit_c2_residual.py", "scheduler.py", "device.py", "collector.py",
    "power_model.py", "c3_low20_open.py",
]
EVIDENCE_FILES = [
    "results/c3_final/c3_demand_table_final.json",
    "results/c3_final/b_timing_verification.json",
    "results/c3_final/c3_p1_calibration_p1a.json",
    "results/c3_final/c3_p1_quality_rules.json",
    "results/c3_final/low20_opening_decision.json",
    "results/c3_final/ab_offline_comparison.json",
]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def current_hashes():
    out = {}
    for f in CODE_FILES:
        out[f"heatinfer/{f}"] = sha256(os.path.join(HERE, f))
    for f in EVIDENCE_FILES:
        out[f] = sha256(os.path.join(ROOT, f))
    return out


def build(stamp, candidate="A+B", refreeze=False, reason=None):
    h = current_hashes()
    if os.path.exists(MANIFEST):
        old = json.load(open(MANIFEST))
        if old["sha256"] == h:
            print(f"[freeze] 复用已冻结 manifest stamp={old['stamp']} (哈希一致)")
            return old
        if not refreeze:
            raise RuntimeError("冻结哈希失配且未显式 --refreeze; 拒绝静默覆盖")
    m = {"stamp": stamp, "candidate": candidate,
         "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
         "sha256": h, "refreeze_reason": reason}
    with open(MANIFEST, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print(f"[freeze] 冻结 {len(h)} 文件 candidate={candidate} stamp={stamp}")
    return m


def verify():
    if not os.path.exists(MANIFEST):
        raise RuntimeError("无冻结 manifest, P2/P3 拒绝运行 (先 --build)")
    m = json.load(open(MANIFEST))
    h = current_hashes()
    bad = [k for k in m["sha256"] if m["sha256"][k] != h.get(k)]
    missing = [k for k in h if k not in m["sha256"]]
    if bad or missing:
        raise RuntimeError(f"冻结哈希失配: changed={bad} untracked={missing}")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--stamp", default=time.strftime("%H%M%S"))
    ap.add_argument("--candidate", default="A+B")
    ap.add_argument("--refreeze", action="store_true")
    ap.add_argument("--reason", default=None)
    args = ap.parse_args()
    if args.build:
        build(args.stamp, args.candidate, args.refreeze, args.reason)
    if args.verify:
        m = verify()
        print(f"[freeze] 校验通过 stamp={m['stamp']} candidate={m['candidate']} "
              f"files={len(m['sha256'])}")
    if not (args.build or args.verify):
        ap.error("须 --build 或 --verify")


if __name__ == "__main__":
    main()