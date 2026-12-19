"""采集器: 管理设备端采样会话, 记录实验阶段边界, 拉取 CSV."""
import json
import os
import subprocess
import time

from device import adb, sh, device_uptime, REMOTE_DIR, SERIAL, ADB, read_file

RUNFLAG = f"{REMOTE_DIR}/heatinfer.run"


class Collector:
    def __init__(self, tag, outdir="data"):
        self.tag = tag
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        self.remote_csv = f"{REMOTE_DIR}/heatinfer_{tag}.csv"
        self.local_csv = os.path.join(outdir, f"{tag}.csv")
        self.phases = []          # [(name, start_uptime, end_uptime)]
        self._proc = None
        self._phase_start = None
        self._phase_name = None

    def start(self, interval=1, battery=False, battery_every=2):
        if battery_every not in (1, 2):
            raise ValueError("电池轮询只支持每行或每两行")
        sh(f"rm -f {RUNFLAG}")
        self._proc = subprocess.Popen(
            [ADB, "-s", SERIAL,
             "shell", f"sh {REMOTE_DIR}/sampler.sh {self.remote_csv} {interval} {int(battery)} {battery_every}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # 等待首行数据落盘 (sampler 启动需遍历 thermal_zone 匹配, 设备慢时可达 20s+)
        for _ in range(80):
            time.sleep(0.5)
            if "uptime" in sh(f"head -1 {self.remote_csv} 2>/dev/null"):
                return
        raise RuntimeError("sampler did not start")

    def begin_phase(self, name):
        self.end_phase()
        self._phase_name = name
        self._phase_start = device_uptime()
        print(f"[phase] {name} @ uptime {self._phase_start:.1f}", flush=True)

    def end_phase(self):
        if self._phase_name is not None:
            self.phases.append({"name": self._phase_name,
                                "start": self._phase_start,
                                "end": device_uptime()})
            self._phase_name = None

    def wait(self, seconds):
        time.sleep(seconds)

    def stop(self):
        self.end_phase()
        sh(f"rm -f {RUNFLAG}")
        time.sleep(2.5)
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        read_file(self.remote_csv, self.local_csv)
        meta = {"tag": self.tag, "phases": self.phases}
        with open(os.path.join(self.outdir, f"{self.tag}_phases.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[collector] saved {self.local_csv}, phases={self.phases}", flush=True)
        return self.local_csv, meta