#!/system/bin/sh
# HeatInfer 性能余量探针: 1Hz 记录温度节点 + CPU 频率上限/当前值。
# 用于标定 "温度→性能上限" 映射与厂商温控迟滞阈值。
# 用法: sh perf_probe.sh <输出csv> [间隔秒]
# 温度列输出原始毫摄氏度 (与 sampler.sh 一致), 频率列输出 KHz。
OUT=${1:-/data/local/tmp/heatinfer_perf.csv}
IV=${2:-1}
ZROOT=/sys/class/thermal
RUNFLAG=/data/local/tmp/heatinfer.perf.run

zone_path() {
  for d in $ZROOT/thermal_zone*; do
    if [ "$(cat $d/type 2>/dev/null)" = "$1" ]; then
      echo "$d/temp"
      return 0
    fi
  done
  echo "/dev/null"
}

P_QUIET=$(zone_path quiet_therm)
P_SKIN=$(zone_path skin-msm-therm)
P_C0=$(zone_path cpuss-0)
P_C1=$(zone_path cpuss-1)
P_C2=$(zone_path cpuss-2)
P_C3=$(zone_path cpuss-3)

CF0=/sys/devices/system/cpu/cpu0/cpufreq
CF4=/sys/devices/system/cpu/cpu4/cpufreq
CF5=/sys/devices/system/cpu/cpu5/cpufreq
CF7=/sys/devices/system/cpu/cpu7/cpufreq

echo "uptime,quiet,skin,cpuss_max,cpu0_cap,cpu4_cap,cpu7_cap,cpu7_cur,cpu7_hw,cpu4_hw,cpu0_hw,cpu5_cap,cpu5_hw" > "$OUT"
touch "$RUNFLAG"
echo $$ > /data/local/tmp/heatinfer.perf.pid

while [ -f "$RUNFLAG" ]; do
  UP=$(cut -d' ' -f1 /proc/uptime)
  QU=$(cat $P_QUIET 2>/dev/null)
  SK=$(cat $P_SKIN 2>/dev/null)
  C0=$(cat $P_C0 2>/dev/null); C1=$(cat $P_C1 2>/dev/null)
  C2=$(cat $P_C2 2>/dev/null); C3=$(cat $P_C3 2>/dev/null)
  # cpuss 四节点取最大 (厂商热点)
  CMAX=$(printf '%s\n' "$C0" "$C1" "$C2" "$C3" | sort -n | tail -1)
  CAP0=$(cat $CF0/scaling_max_freq 2>/dev/null)
  CAP4=$(cat $CF4/scaling_max_freq 2>/dev/null)
  CAP7=$(cat $CF7/scaling_max_freq 2>/dev/null)
  CUR7=$(cat $CF7/scaling_cur_freq 2>/dev/null)
  HW7=$(cat $CF7/cpuinfo_max_freq 2>/dev/null)
  HW4=$(cat $CF4/cpuinfo_max_freq 2>/dev/null)
  # 四频率域 (policy0/2/5/7) 独立硬件上限 + CPU5 簇上限: 供非对称热干扰
  # 标定; cpu0_hw/cpu5_hw 缺失时列空 (旧解析按列名读取, 不受影响)。
  HW0=$(cat $CF0/cpuinfo_max_freq 2>/dev/null)
  CAP5=$(cat $CF5/scaling_max_freq 2>/dev/null)
  HW5=$(cat $CF5/cpuinfo_max_freq 2>/dev/null)
  echo "$UP,$QU,$SK,$CMAX,$CAP0,$CAP4,$CAP7,$CUR7,$HW7,$HW4,$HW0,$CAP5,$HW5" >> "$OUT"
  sleep "$IV"
done