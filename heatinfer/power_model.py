"""CPU/GPU 功耗估算模型 (无 root 条件下替代功率计).

CPU: 各簇 time_in_state 频点驻留差分 × 频点功耗 P(f) = C_eff·V(f)^2·f
     V(f) 用 fmin→fmax 线性插值近似 DVFS 电压曲线;
     C_eff 由该簇最大频点目标功耗反推 (参考骁龙8Gen3实测量级).
     驻留含 idle/WFI 期间的高频停留, 新版采样器额外采 /proc/stat 每簇
     active:total ticks (cact 列), 按非空闲占比加权; 旧轨迹无此列时不加权.
GPU: gpubusy 为"读后清零"计数器, 每行 busy/(busy+idle) 即采样间隔内占用率,
     直接乘 GPU 峰值功耗 (不可做行间差分).
注意: 这是工程近似, 绝对精度有限, 但相对变化(阶跃/降频)跟踪准确,
     标定出的 R/C 参数会吸收功耗模型的尺度误差.
"""
import csv
import json
from pathlib import Path

import numpy as np

USER_HZ = 100.0  # time_in_state 单位: jiffies(10ms)

# policy -> (核数, fmax处单核目标功耗W)  骁龙8Gen3: 2xA520 + 3xA720 + 2xA720 + 1xX4
CLUSTER_SPEC = {
    "tis0": (2, 0.70),   # A520 小核
    "tis2": (3, 2.20),   # A720 中核
    "tis5": (2, 2.60),   # A720 大核
    "tis7": (1, 5.30),   # X4 超大核
}
V_MIN, V_MAX = 0.55, 1.05
GPU_PEAK_W = 6.0
QNN_PACE_MODEL = "Qwen-2-0.5B-PowerServe-QNN29-8G3"
QNN_PACE_MAX_MS = 250


def load_npu_gears(path):
    model = json.loads(Path(path).read_text())
    if model.get("schema") != 1 or model.get("model") != QNN_PACE_MODEL:
        raise ValueError("NPU 挡位表与当前 QNN 模型不匹配")
    items = tuple((row["sleep_ms"], float(row["equivalent_W"])) for row in model["gears"])
    if (len(items) < 3 or items[0][0] != 0
            or any(type(ms) is not int or not 0 <= ms <= QNN_PACE_MAX_MS or not 0 <= watts <= 24
                   for ms, watts in items)
            or any(a[0] >= b[0] or a[1] < b[1] for a, b in zip(items, items[1:]))
            or items[0][1] - items[-1][1] < .1):
        raise ValueError("挡位表必须覆盖至少三个可区分挡位，等效功率随休眠时间不增")
    return items


def parse_tis(cell):
    """'freq:ticks;freq:ticks;...' -> {freq_khz: ticks}"""
    out = {}
    for pair in cell.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        f, t = pair.split(":")
        out[int(f)] = int(t)
    return out


def load_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    data = {}
    n = len(rows)
    for key in ("uptime", "c0", "c1", "c2", "c3", "g0", "g1", "g2", "g3",
                "skin", "shell", "quiet", "xo", "batt", "gbusy", "gidle",
                "bv", "bt", "bl", "bcc"):
        data[key] = np.array([float(r[key]) if r[key] else np.nan for r in rows])
    # 温度: 毫摄氏度 -> 摄氏度
    for key in ("c0", "c1", "c2", "c3", "g0", "g1", "g2", "g3",
                "skin", "shell", "quiet", "xo", "batt"):
        data[key] = data[key] / 1000.0
    data["T1"] = np.maximum.reduce([data["c0"], data["c1"], data["c2"], data["c3"]])
    data["T1g"] = np.maximum.reduce([data["g0"], data["g1"], data["g2"], data["g3"]])
    # NPU (NSP) 节点温度: 旧版采样器无此列时置 NaN；温度并不是 NPU 功率。
    nsp = ("n0", "n1", "m0", "m1", "m2", "m3")
    if rows and all(k in rows[0] for k in nsp):
        for key in nsp:
            data[key] = np.array([float(r[key]) if r[key] else np.nan
                                  for r in rows]) / 1000.0
        data["T1n"] = np.maximum.reduce([data[k] for k in nsp])
    else:
        data["T1n"] = np.full(n, np.nan)
    # 主 T2 用板级 NTC quiet_therm: 真实物理传感器, 双节点一致性验证最佳;
    # tz_shell/skin 为厂商算法合成虚拟温度(含 SoC 比例项跳变), 电池 NTC 滞后过大, 均作备选
    data["T2"] = data["quiet"]
    data["T2_batt"] = data["batt"]
    data["T2_shell"] = data["shell"]
    data["T2_skin"] = data["skin"]
    data["tis"] = {k: [parse_tis(r[k]) for r in rows] for k in CLUSTER_SPEC}
    # 每簇 CPU 活跃度 ticks: cact = "active:total;..." 按 policy0/2/5/7 顺序;
    # 旧轨迹无此列时置 NaN, compute_power 回退到不加权的驻留口径.
    ncluster = len(CLUSTER_SPEC)
    active = np.full((n, ncluster), np.nan)
    total = np.full((n, ncluster), np.nan)
    for i, r in enumerate(rows):
        cell = r.get("cact")
        if not cell:
            continue
        pairs = cell.split(";")
        if len(pairs) != ncluster:
            raise ValueError("cact 列的簇数与 CLUSTER_SPEC 不一致")
        for j, pair in enumerate(pairs):
            a, t = pair.split(":")
            active[i, j], total[i, j] = int(a), int(t)
    data["cpu_active"], data["cpu_total"] = active, total
    data["n"] = n
    return data


def compute_power(data):
    """返回 (P_cpu, P_gpu, P_active) 数组, 与采样点对齐(差分功率赋给后一时刻).
    有 cact 列时 CPU 功率乘以该簇区间非空闲占比, 避免把 usleep/WFI 期间
    的高频驻留算成满载功耗; 旧轨迹保持原口径不变."""
    n = data["n"]
    up = data["uptime"]
    act_all = data.get("cpu_active")
    tot_all = data.get("cpu_total")
    if act_all is None or tot_all is None:
        act_all = tot_all = np.full((n, len(CLUSTER_SPEC)), np.nan)
    P_cpu = np.zeros(n)
    for j, (key, (ncore, pmax_target)) in enumerate(CLUSTER_SPEC.items()):
        tis = data["tis"][key]
        freqs = sorted(tis[0].keys())
        fmin, fmax = freqs[0], freqs[-1]
        c_eff = pmax_target / (V_MAX ** 2 * (fmax * 1e3))  # kHz->Hz
        ptable = {}
        for f in freqs:
            v = V_MIN + (V_MAX - V_MIN) * (f - fmin) / max(fmax - fmin, 1)
            ptable[f] = c_eff * v * v * (f * 1e3)
        act, tot = act_all[:, j], tot_all[:, j]
        for i in range(1, n):
            dt = up[i] - up[i - 1]
            if dt <= 0:
                continue
            e = 0.0
            for f in freqs:
                d_ticks = tis[i].get(f, 0) - tis[i - 1].get(f, 0)
                if d_ticks > 0:
                    e += ptable[f] * d_ticks / USER_HZ
            ratio = 1.0
            d_tot = tot[i] - tot[i - 1]
            if np.isfinite(d_tot) and d_tot > 0:
                ratio = float(np.clip((act[i] - act[i - 1]) / d_tot, 0., 1.))
            P_cpu[i] += e / dt * ratio
    # GPU: gpubusy 读后清零, 当行即区间占用率
    P_gpu = np.zeros(n)
    gb, gi = data["gbusy"], data["gidle"]
    tot = gb + gi
    ok = tot > 0
    P_gpu[ok] = GPU_PEAK_W * gb[ok] / tot[ok]
    return P_cpu, P_gpu, P_cpu + P_gpu


def sliding_slope(t, y, window=5.0):
    """滑动窗口线性回归斜率 (plan 工程坑#1: 避免单步差分噪声)."""
    n = len(t)
    out = np.full(n, np.nan)
    for i in range(n):
        lo = t[i] - window
        idx = np.where((t >= lo) & (t <= t[i]))[0]
        if len(idx) >= 3:
            tt = t[idx] - t[idx].mean()
            yy = y[idx] - y[idx].mean()
            denom = (tt * tt).sum()
            if denom > 1e-9:
                out[i] = (tt * yy).sum() / denom
    return out