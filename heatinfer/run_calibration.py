"""离线标定实验编排: 静置 -> CPU 满载阶跃 -> 自然冷却.

用法: python3 run_calibration.py [--idle 120] [--load 240] [--cool 420]
实验期间手机裸机静置桌面, 已自动最低亮度+保持亮屏.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device
from collector import Collector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idle", type=int, default=120)
    ap.add_argument("--load", type=int, default=240)
    ap.add_argument("--cool", type=int, default=420)
    ap.add_argument("--tag", default="calib")
    args = ap.parse_args()

    device.push_scripts()
    device.keep_awake()
    device.stop_load()
    col = Collector(args.tag, outdir=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data"))
    load_proc = None
    try:
        col.start(interval=1)
        col.begin_phase("idle")
        col.wait(args.idle)
        col.begin_phase("load")
        load_proc = device.start_load(range(8))   # 8 核全满载
        col.wait(args.load)
        device.stop_load()
        if load_proc:
            load_proc.terminate()
        col.begin_phase("cool")
        col.wait(args.cool)
    finally:
        device.stop_load()
        if load_proc:
            load_proc.terminate()
        csv, meta = col.stop()
    print(f"[done] data: {csv}")


if __name__ == "__main__":
    main()