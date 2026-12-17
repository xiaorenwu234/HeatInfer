#!/system/bin/sh
# HeatInfer 设备端百毫秒快环抢占
# 用法: sh fast_pace.sh <ctl_file> <thermal_file> <max_sleep_ms> [touch_window_ms] [poll_ms] [gears_csv]
#
# 双源前台触发器:
#   1. 触摸零延迟 (getevent): 触屏瞬间拉到 max_sleep, 松手后 touch_window 内保持
#   2. 非触摸高载兆底: /proc/stat 每 poll_ms 检测, 突增时压至 mid 挡
#      注意: gpubusy 是读后清零计数器, 本脚本不读它 (否则废掉 sampler 1Hz 数据);
#      GPU 高载检测由慢环 gpu_ema 兆底。
#
# 仲裁: sleep_final = max(thermal, fg); thermal=-2 时直接透传 (合作停载)
# 租约: 5s, 每 poll_ms 刷新; 快环死亡后 PowerServe 自动暂停

CTL="$1"
THERMAL="$2"
MAX_MS="${3:-80}"
TOUCH_WINDOW_MS="${4:-2000}"
POLL_MS="${5:-100}"
GEARS_CSV="${6:-0,5,10,20,40,80}"
MID_MS=$((MAX_MS / 2))
LEASE_MS=5000
CPU_HIGH_PCT=60
TOUCH_FILE="${CTL}.touch"
LOG="${CTL}.fast.log"

# --- 触摸监听 (后台常驻) ---
getevent -lt 2>/dev/null | while IFS= read -r line; do
    case "$line" in
        *ABS_MT_POSITION_X*|*ABS_MT_POSITION_Y*|*BTN_TOUCH*DOWN*)
            awk '{printf "%.0f\n", $1 * 1000}' /proc/uptime > "${TOUCH_FILE}.tmp" && mv "${TOUCH_FILE}.tmp" "$TOUCH_FILE"
            ;;
    esac
done &
TOUCH_PID=$!

# --- 清理 ---
cleanup() {
    kill "$TOUCH_PID" 2>/dev/null
    wait "$TOUCH_PID" 2>/dev/null
    rm -f "$TOUCH_FILE"
}
trap cleanup EXIT INT TERM

# --- 挡位量化: 向上取整到最近标定挡 (保证不低于意图限流) ---
quantize() {
    local val=$1 best=$MAX_MS g
    local IFS=','
    for g in $GEARS_CSV; do
        if [ "$g" -ge "$val" ] && [ "$g" -lt "$best" ]; then
            best=$g
        fi
    done
    echo $best
}

# --- CPU 差分初始化 ---
read_cpu() {
    awk '/^cpu /{idle=$5+$6; total=0; for(i=2;i<=NF;i++) total+=$i; print total, idle}' /proc/stat
}
prev_cpu=$(read_cpu)
prev_total=${prev_cpu%% *}
prev_idle=${prev_cpu##* }

# --- GPU 检测已移除: gpubusy 读后清零, 10Hz 读会破坏 sampler 1Hz 数据 ---
# GPU 高载由慢环 gpu_ema 兆底

# --- 恢复状态 ---
recovering=0
recover_start=0
last_fg_ms=0

echo "$(awk '{printf "%.0f", $1*1000}' /proc/uptime) START max=$MAX_MS window=$TOUCH_WINDOW_MS poll=$POLL_MS" >> "$LOG"

# --- 主循环 ---
while :; do
    now_ms=$(awk '{printf "%.0f", $1 * 1000}' /proc/uptime)

    # 读慢环热挡位 + 租约校验
    # 文件缺失/不可读/空 → 安全暂停 -1 (与租约过期一致);
    # 不回退 MAX_MS (那会在慢环死亡/文件丢失时反而全速加热)。
    if [ -f "$THERMAL" ]; then
        thermal_ms=$(awk '{print $1}' "$THERMAL" 2>/dev/null)
        thermal_deadline=$(awk '{print $2}' "$THERMAL" 2>/dev/null)
    else
        thermal_ms=""
        thermal_deadline=""
    fi
    thermal_ms=${thermal_ms:--1}
    thermal_deadline=${thermal_deadline:-0}
    # 慢环租约过期 (12s) → 视为失效, 安全失效进入暂停 -1 (停止推理),
    # 不回退 MAX_MS (那会在慢环死亡时反而全速加热)。
    if [ "$thermal_deadline" -gt 0 ] && [ "$now_ms" -gt "$thermal_deadline" ]; then
        thermal_ms=-1
    fi

    # 合作停载透传
    if [ "$thermal_ms" = "-2" ]; then
        printf '%d %d\n' -2 $((now_ms + LEASE_MS)) > "${CTL}.tmp" && mv "${CTL}.tmp" "$CTL"
        echo "$now_ms STOP" >> "$LOG"
        break
    fi

    # --- 触摸检测 ---
    fg_ms=0
    touch_ms=$(cat "$TOUCH_FILE" 2>/dev/null || echo 0)
    touch_age=$((now_ms - touch_ms))
    if [ "$touch_age" -ge 0 ] && [ "$touch_age" -lt "$TOUCH_WINDOW_MS" ]; then
        fg_ms=$MAX_MS
        recovering=1
        # Bug B fix: 不在触屏活跃期每拍刷新 recover_start,
        # 只在退出触屏窗的下一拍记录一次
    elif [ "$recovering" = "1" ]; then
        # 刚退出触屏窗 → 记录恢复起点 (只执行一次)
        if [ "$recover_start" -eq 0 ]; then
            recover_start=$now_ms
        fi
        # 松手后线性恢复: TOUCH_WINDOW_MS 内从 MAX 降到 0
        elapsed=$((now_ms - recover_start))
        if [ "$elapsed" -lt 0 ]; then elapsed=0; fi
        if [ "$elapsed" -ge "$TOUCH_WINDOW_MS" ]; then
            recovering=0
            recover_start=0
            fg_ms=0
        else
            fg_ms=$(quantize $((MAX_MS * (TOUCH_WINDOW_MS - elapsed) / TOUCH_WINDOW_MS)))
        fi
    fi

    # --- 非触摸高载兜底 (每轮差分) ---
    cur_cpu=$(read_cpu)
    cur_total=${cur_cpu%% *}
    cur_idle=${cur_cpu##* }
    d_total=$((cur_total - prev_total))
    d_idle=$((cur_idle - prev_idle))
    prev_total=$cur_total
    prev_idle=$cur_idle
    cpu_pct=0
    if [ "$d_total" -gt 0 ]; then
        cpu_pct=$(( (d_total - d_idle) * 100 / d_total ))
    fi

    # 高载且非触摸恢复期 → 压至 mid 挡 (仅 CPU, 不读 gpubusy)
    if [ "$fg_ms" -eq 0 ] && [ "$recovering" = "0" ]; then
        if [ "$cpu_pct" -gt "$CPU_HIGH_PCT" ]; then
            fg_ms=$(quantize "$MID_MS")
        fi
    fi

    # --- 仲裁: max(thermal, fg) ---
    final_ms=$thermal_ms
    if [ "$fg_ms" -gt "$final_ms" ]; then
        final_ms=$fg_ms
    fi
    # -1 (热暂停) 优先于 fg
    if [ "$thermal_ms" = "-1" ]; then
        final_ms=-1
    fi

    # --- 原子写入 + 租约 ---
    printf '%d %d\n' "$final_ms" $((now_ms + LEASE_MS)) > "${CTL}.tmp" && mv "${CTL}.tmp" "$CTL"

    # 日志 (仅 fg 变化时记录, 防 IO 抖动)
    if [ "$fg_ms" != "$last_fg_ms" ]; then
        echo "$now_ms FG=$fg_ms TH=$thermal_ms FINAL=$final_ms CPU=$cpu_pct" >> "$LOG"
        last_fg_ms=$fg_ms
    fi

    # --- 节拍 ---
    sleep_frac=$(awk "BEGIN{printf \"%.3f\", $POLL_MS/1000}")
    sleep "$sleep_frac"
done