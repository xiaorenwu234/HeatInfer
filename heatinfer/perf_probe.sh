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
# GPU 热点 (gpuss-0..3 取最大, 与 cpuss 同口径): 供热模型 T1g 初值,
# 替代旧验证中用 skin 冒充 GPU 热点的近似 (评审 §9.1)。
P_G0=$(zone_path gpuss-0)
P_G1=$(zone_path gpuss-1)
P_G2=$(zone_path gpuss-2)
P_G3=$(zone_path gpuss-3)

CF0=/sys/devices/system/cpu/cpu0/cpufreq
CF4=/sys/devices/system/cpu/cpu4/cpufreq
CF5=/sys/devices/system/cpu/cpu5/cpufreq
CF7=/sys/devices/system/cpu/cpu7/cpufreq

echo "uptime,quiet,skin,cpuss_max,cpu0_cap,cpu4_cap,cpu7_cap,cpu7_cur,cpu7_hw,cpu4_hw,cpu0_hw,cpu5_cap,cpu5_hw,gpuss,cpu_idle,cpu_total" > "$OUT"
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
  G0=$(cat $P_G0 2>/dev/null); G1=$(cat $P_G1 2>/dev/null)
  G2=$(cat $P_G2 2>/dev/null); G3=$(cat $P_G3 2>/dev/null)
  GMAX=$(printf '%s\n' "$G0" "$G1" "$G2" "$G3" | sort -n | tail -1)
  # CPU 总 ticks/空闲 ticks (首行 cpu 聚合行): 供主机侧差分估前台忙率/入热,
  # 替代固定 pc/pg 近似 (评审 §9.1)。
  CPUSTAT=$(awk '/^cpu /{idle=$5+$6; total=0; for(i=2;i<=NF;i++) total+=$i; print idle, total; exit}' /proc/stat)
  CIDLE=$(echo "$CPUSTAT" | cut -d' ' -f1)
  CTOTAL=$(echo "$CPUSTAT" | cut -d' ' -f2)
  echo "$UP,$QU,$SK,$CMAX,$CAP0,$CAP4,$CAP7,$CUR7,$HW7,$HW4,$HW0,$CAP5,$HW5,$GMAX,$CIDLE,$CTOTAL" >> "$OUT"
  sleep "$IV"
done