#!/usr/bin/env python3
"""C3 续跑合并器 (计划 v2 §3.3 外部故障补跑, 保留原记录)。

formal 运行若因外部连接故障 (adb 挂起等) 中断, 用 --block-filter 续跑剩余区组
(新 stamp)。本脚本按协议 canonical 索引 (block_id, arm) 把续跑轮 **补齐** 到基
stamp 的缺失槽位: 已存在的基轮保留不动 (原记录), 仅填充缺失槽位 (symlink)。
不修改任何冻结代码/数据, 只做结果目录链接, 使冻结 eval_c3 可按单一基 stamp
读取完整 108 轮。

canonical 索引 = 协议 formal 区组顺序 × 组内臂顺序 (与 run_c3 全量运行编号一致)。
symlink: results/{base}_{idx:02d}_{arm}_round.json / _ticks.json,
         data/{base}_{idx:02d}_{arm}.csv / _fg.csv / _actions.csv
(round.json 内 sampler_csv 等为续跑绝对路径, eval 直接读, 无需链接。)

用法:
  python3 -B heatinfer/merge_c3.py --base formal1 --resume formal1r [formal1s ...]
  python3 -B heatinfer/merge_c3.py --base formal1 --resume formal1r --check-only
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
PROTOCOL = os.path.join(ROOT, "experiments", "c3_protocol_v2.json")


def canonical_map():
    proto = json.load(open(PROTOCOL))
    idx = {}
    i = 0
    for b in proto["blocks"]:
        if b["kind"] != "formal":
            continue
        for arm in b["order"]:
            idx[(b["block_id"], arm)] = i
            i += 1
    return idx, i


def link(src, dst):
    if not os.path.exists(src):
        return False
    if os.path.exists(dst) or os.path.islink(dst):
        return False
    os.symlink(src, dst)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="formal1")
    ap.add_argument("--resume", nargs="+", required=True)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    cmap, total = canonical_map()
    filled, skipped = [], []
    for stamp in args.resume:
        for p in sorted(glob.glob(os.path.join(RESULTS, f"c3run_{stamp}_*_round.json"))):
            d = json.load(open(p))
            key = (d.get("block_id"), d["arm"])
            if key not in cmap:
                skipped.append((d["tag"], "non-formal"))
                continue
            i = cmap[key]
            tag = f"c3run_{args.base}_{i:02d}_{d['arm']}"
            src_tag = d["tag"]
            if args.check_only:
                exists = os.path.exists(os.path.join(RESULTS, f"{tag}_round.json"))
                print(f"  slot {i:02d} {key} <- {src_tag} "
                      f"{'EXIST(keep)' if exists else 'MISSING(fill)'}")
                continue
            made = []
            made.append(link(p, os.path.join(RESULTS, f"{tag}_round.json")))
            made.append(link(os.path.join(RESULTS, f"{src_tag}_ticks.json"),
                             os.path.join(RESULTS, f"{tag}_ticks.json")))
            for suf in ("", "_fg", "_actions"):
                made.append(link(os.path.join(DATA, f"{src_tag}{suf}.csv"),
                                 os.path.join(DATA, f"{tag}{suf}.csv")))
            if any(made):
                filled.append((i, tag, src_tag))
            else:
                skipped.append((src_tag, "slot occupied"))
    # 完整性核对
    have = {}
    for p in glob.glob(os.path.join(RESULTS, f"c3run_{args.base}_*_round.json")):
        d = json.load(open(p))
        have.setdefault(d.get("block_id"), set()).add(d["arm"])
    n = sum(len(v) for v in have.values())
    incomplete = {b: sorted(set(a for (blk, a) in cmap if blk == b) - v)
                  for b, v in have.items()
                  if len(v) < 6}
    missing_blocks = [b for (b, a) in cmap if b not in have]
    print(f"[merge_c3] base={args.base} 补齐 {len(filled)} 槽, 跳过 {len(skipped)}")
    for i, tag, src in filled:
        print(f"  + slot {i:02d} {tag} <- {src}")
    print(f"[merge_c3] 完整性: {n}/{total} 轮, {len(have)} 区组")
    if incomplete:
        print(f"  不完整区组: {incomplete}")
    if missing_blocks:
        print(f"  缺失区组: {sorted(set(missing_blocks))}")
    if not incomplete and not missing_blocks and n == total:
        print("[merge_c3] 完整 108 轮就绪, 可 eval_c3 --stamp " + args.base)


if __name__ == "__main__":
    main()