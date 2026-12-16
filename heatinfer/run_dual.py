"""第一站: CPU + GPU 双热源并发叠加实验 (交叉启停工况).

相位: idle -> cpu_only -> dual -> gpu_only -> dual2 -> cool
目的: 验证共享机身节点 T2 的热流线性叠加, 以及交叉启停时在线 θ1 不串扰.
用法: python3 run_dual.py [--tag dual]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device
from collector import Collector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
CPUS = list(range(8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dual")
    ap.add_argument("--idle", type=int, default=60)
    ap.add_argument("--cpu", type=int, default=120)
    ap.add_argument("--dual", type=int, default=180)
    ap.add_argument("--gpu", type=int, default=120)
    ap.add_argument("--dual2", type=int, default=120)
    ap.add_argument("--cool", type=int, default=240)
    args = ap.parse_args()

    device.push_scripts()
    device.push_binary(os.path.join(HERE, "native", "egl_probe"),
                       f"{device.REMOTE_DIR}/egl_probe")
    device.keep_awake()
    device.stop_load()
    device.stop_gpu_native()

    col = Collector(args.tag, outdir=os.path.join(ROOT, "data"))
    cpu_proc = gpu_proc = None
    gpu_total = args.dual + args.gpu + args.dual2 + 10
    try:
        col.start(interval=1)
        col.begin_phase("idle"); col.wait(args.idle)

        col.begin_phase("cpu_only")
        cpu_proc = device.start_load(CPUS); col.wait(args.cpu)

        col.begin_phase("dual")
        gpu_proc = device.start_gpu_native(gpu_total); col.wait(args.dual)

        col.begin_phase("gpu_only")
        device.stop_load(); cpu_proc = None; col.wait(args.gpu)

        col.begin_phase("dual2")
        cpu_proc = device.start_load(CPUS); col.wait(args.dual2)

        col.begin_phase("cool")
        device.stop_load(); device.stop_gpu_native()
        cpu_proc = gpu_proc = None
        col.wait(args.cool)
    finally:
        device.stop_load()
        device.stop_gpu_native()
        for p in (cpu_proc, gpu_proc):
            if p is not None:
                p.terminate()
        csv, meta = col.stop()
    print(f"[done] data: {csv}")


if __name__ == "__main__":
    main()