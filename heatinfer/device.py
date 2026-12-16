"""adb 设备交互基础封装 (无 root, shell 权限; 兼容 WSL 下的 Windows adb.exe)."""
import io
import os
import shlex
import shutil
import signal
import subprocess
import time
import uuid


def _find_adb():
    env = os.environ.get("HEATINFER_ADB")
    if env:
        return env
    found = shutil.which("adb")
    if found:
        return found
    for cand in ("/mnt/c/Android/platform-tools/adb.exe",
                 "/usr/bin/adb", "/usr/local/bin/adb"):
        if os.path.exists(cand):
            return cand
    raise RuntimeError("adb not found; set HEATINFER_ADB")


ADB = _find_adb()
SERIAL = os.environ.get("HEATINFER_SERIAL", "10ADB3295N000B3")
HERE = os.path.dirname(os.path.abspath(__file__))
REMOTE_DIR = "/data/local/tmp"
QNN_JOURNAL = (f'journal={REMOTE_DIR}/heatinfer_qnn_$(cat /proc/sys/kernel/random/boot_id).events; '
               f'test "$journal" != {REMOTE_DIR}/heatinfer_qnn_.events || exit 1; ')


def tracked_qnn_job(workload, seconds, log):
    job = uuid.uuid4().hex
    stamp = "cut -d' ' -f1 /proc/uptime"
    return (QNN_JOURNAL + f'start=$({stamp}); '
            f'echo "start {job} $start {seconds + 2}" >> "$journal" || exit 1; '
            f'echo "NPU_START $start"; timeout -k 2s {seconds}s sh -c {shlex.quote(workload)} '
            f'> {shlex.quote(log)} 2>&1; rc=$?; end=$({stamp}); '
            f'echo "end {job} $end" >> "$journal" || exit 1; echo "NPU_END $end"; '
            f"grep -E 'on_chip:|decode speed|ERROR|FATAL' {shlex.quote(log)}; exit $rc")


def _run(argv, timeout, stdin=None, stdout=None):
    """WSL interop 下 subprocess.run 的 timeout 对 /init 进程可能失效,
    用进程组强杀 + 限时收尸兜底; 收不掉则按连接错误 (255) 返回供重试。"""
    proc = subprocess.Popen(argv, stdin=stdin, stdout=stdout if stdout is not None else subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            out, err = None, "adb interop hang"
        return subprocess.CompletedProcess(argv, 255, out, err)


def adb(*args, timeout=60):
    # 息屏/切换时 adb.exe 偶发瞬时断连 (exit 255 / error: closed / device offline),
    # 退避重试累计约 90s 避免作废长实验; 仅重试连接类错误, 不掩盖命令本身失败。
    delay, waited = 2., 0.
    while True:
        r = _run([ADB, "-s", SERIAL, *args], timeout)
        conn_err = r.returncode == 255 or any(
            s in (r.stderr or "") for s in ("error: closed", "device offline", "no devices", "device unauthorized"))
        if not conn_err or waited >= 90:
            return r
        time.sleep(delay)
        waited += delay
        delay = min(delay * 1.5, 15)


def sh(cmd, timeout=60):
    r = adb("shell", cmd, timeout=timeout)
    if r.returncode != 0 and r.stderr.strip():
        raise RuntimeError(f"adb shell failed: {cmd}\n{r.stderr}")
    return r.stdout


def write_file(local, remote):
    """用 cat 流式写入设备, 避免 WSL/Windows 路径转换问题."""
    with open(local, "rb") as f:
        for attempt in range(3):
            r = _run([ADB, "-s", SERIAL, "shell", f"cat > {remote}"], 60, stdin=f)
            if r.returncode != 255 or attempt == 2:
                break
            f.seek(0)
            time.sleep(2)
    if r.returncode != 0:
        raise RuntimeError(r.stderr or f"write_file failed rc={r.returncode}")


def read_file(remote, local):
    delay, waited = 2., 0.
    while True:
        with open(local, "wb") as f:
            r = _run([ADB, "-s", SERIAL, "shell", f"cat {remote}"], 120, stdout=f)
        if r.returncode != 255 or waited >= 60:
            break
        time.sleep(delay)
        waited += delay
        delay = min(delay * 1.5, 15)
    if r.returncode != 0:
        raise RuntimeError(r.stderr or f"read_file failed rc={r.returncode}")


def push_binary(local, remote):
    """二进制用 base64 流传输: adb.exe shell 的 cat 通道会做换行转换弄坏 ELF."""
    import base64
    with open(local, "rb") as f:
        b64 = base64.b64encode(f.read())
    r = _run([ADB, "-s", SERIAL, "shell",
              f"base64 -d > {remote}; chmod 755 {remote}"], 120, stdin=io.BytesIO(b64))
    if r.returncode != 0:
        raise RuntimeError(r.stderr or f"push_binary failed rc={r.returncode}")


def push_scripts():
    for name in ("sampler.sh", "load.sh", "stop_load.sh"):
        write_file(os.path.join(HERE, name), f"{REMOTE_DIR}/{name}")


def device_uptime():
    return float(sh("cut -d' ' -f1 /proc/uptime").strip())


def keep_awake():
    sh("input keyevent KEYCODE_WAKEUP; svc power stayon true; "
       "settings put system screen_brightness_mode 0; "
       "settings put system screen_brightness 1")


def start_load(cpus):
    """在指定核上启动 busy-loop 满载, 返回保持会话的 Popen."""
    return subprocess.Popen(
        [ADB, "-s", SERIAL, "shell",
         f"sh {REMOTE_DIR}/load.sh {','.join(map(str, cpus))}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_load():
    sh(f"sh {REMOTE_DIR}/stop_load.sh")


def start_gpu_native(seconds):
    """NDK 编译的 EGL/GLES2 离屏渲染负载 (纯 GPU, 无浏览器 CPU 开销)."""
    return subprocess.Popen(
        [ADB, "-s", SERIAL, "shell", f"{REMOTE_DIR}/egl_probe {seconds}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_gpu_native():
    sh("pkill -f egl_probe")