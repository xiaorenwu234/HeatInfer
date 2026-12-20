#!/system/bin/sh
# HeatInfer 设备端采样器: 1Hz 记录温度/CPU频点驻留/GPU占用/电池信息
# 用法: sh sampler.sh <输出csv> [间隔秒]
OUT=${1:-/data/local/tmp/heatinfer.csv}
IV=${2:-1}
BATTERY=${3:-0}
BATTERY_EVERY=${4:-2}
case "$BATTERY_EVERY" in 1|2) ;; *) exit 2 ;; esac
ZROOT=/sys/class/thermal
RUNFLAG=/data/local/tmp/heatinfer.run

zone_path() {
  for d in $ZROOT/thermal_zone*; do
    if [ "$(cat $d/type 2>/dev/null)" = "$1" ]; then
      echo "$d/temp"
      return 0
    fi
  done
  echo "/dev/null"
}

P_C0=$(zone_path cpuss-0)
P_C1=$(zone_path cpuss-1)
P_C2=$(zone_path cpuss-2)
P_C3=$(zone_path cpuss-3)
P_G0=$(zone_path gpuss-0)
P_G1=$(zone_path gpuss-1)
P_G2=$(zone_path gpuss-2)
P_G3=$(zone_path gpuss-3)
P_SKIN=$(zone_path skin-msm-therm)
P_SHELL=$(zone_path tz_shell)
P_QUIET=$(zone_path quiet_therm)
P_XO=$(zone_path xo-therm)
P_BATT=$(zone_path battery)
P_N0=$(zone_path nsphvx-0)
P_N1=$(zone_path nsphvx-1)
P_M0=$(zone_path nsphmx-0)
P_M1=$(zone_path nsphmx-1)
P_M2=$(zone_path nsphmx-2)
P_M3=$(zone_path nsphmx-3)

TIS0=/sys/devices/system/cpu/cpufreq/policy0/stats/time_in_state
TIS2=/sys/devices/system/cpu/cpufreq/policy2/stats/time_in_state
TIS5=/sys/devices/system/cpu/cpufreq/policy5/stats/time_in_state
TIS7=/sys/devices/system/cpu/cpufreq/policy7/stats/time_in_state
GPUBUSY=/sys/class/kgsl/kgsl-3d0/gpubusy
# C3: 补 perf_probe.sh 的 CPU 频率上限/硬件上限字段 (只读 sysfs, 开销极小)。
# 追加在 cact 之后、电池列之前: 前 14 列位置不变 (按位置切列的旧脚本不受影响),
# 按表头名读取的 load_csv/load_sweep 自动兼容。C(t)=cpu7_cap/cpu7_hw*100。
CF0=/sys/devices/system/cpu/cpu0/cpufreq
CF4=/sys/devices/system/cpu/cpu4/cpufreq
CF5=/sys/devices/system/cpu/cpu5/cpufreq
CF7=/sys/devices/system/cpu/cpu7/cpufreq

# 每簇 CPU 活跃度 ticks (active:total)，来自 /proc/stat 各核行；
# 簇划分与 time_in_state 一致: policy0=cpu0-1, policy2=cpu2-4, policy5=cpu5-6, policy7=cpu7。
# active = total - idle - iowait，total 取 user..steal 前 8 项(不含 guest，避免重复计数)。
cpu_activity() {
  awk '/^cpu[0-7] /{
    n = substr($1, 4) + 0
    total = $2+$3+$4+$5+$6+$7+$8+$9
    active = total - $5 - $6
    g = (n <= 1) ? 0 : (n <= 4) ? 1 : (n <= 6) ? 2 : 3
    a[g] += active; t[g] += total
  } END { printf "%d:%d;%d:%d;%d:%d;%d:%d", a[0], t[0], a[1], t[1], a[2], t[2], a[3], t[3] }' /proc/stat
}

battery_current() {
  # Android 15 上电池服务返回的有符号 64 位 µA；拒绝错误码和未知布局。
  timeout 2s service call batteryproperties 1 i32 2 2>/dev/null | awk '
    $1 == "0x00000000:" { ok = ($2 == "00000000" && $3 == "00000000" && $4 == "00000001"); lo = $5 }
    $1 == "0x00000010:" { hi = $2 }
    END { if (ok && (hi == "00000000" || hi == "ffffffff") && length(lo) == 8 && lo ~ /^[0-9a-f]+$/) print hi lo }
  '
}
BHEAD=; BROW=
if [ "$BATTERY" = 1 ]; then
  BHEAD=',bts,bstatus,bplug,bci_raw'
fi
echo "uptime,c0,c1,c2,c3,g0,g1,g2,g3,skin,shell,quiet,xo,batt,tis0,tis2,tis5,tis7,gbusy,gidle,bv,bt,bl,bcc,n0,n1,m0,m1,m2,m3,cact,cpu0_cap,cpu4_cap,cpu5_cap,cpu7_cap,cpu7_cur,cpu0_hw,cpu4_hw,cpu5_hw,cpu7_hw$BHEAD" > "$OUT"
touch "$RUNFLAG"
echo $$ > /data/local/tmp/heatinfer.pid

BV=0; BT=0; BL=0; BCC=0
i=0
while [ -f "$RUNFLAG" ]; do
  if [ $((i % 10)) -eq 0 ] || { [ "$BATTERY" = 1 ] && [ $((i % BATTERY_EVERY)) -eq 0 ]; }; then
    BS=$(dumpsys -t 2 battery 2>/dev/null)
    BV=$(echo "$BS" | grep -E '^  voltage:' | tr -dc '0-9')
    BT=$(echo "$BS" | grep -E '^  temperature:' | tr -dc '0-9')
    BL=$(echo "$BS" | grep -E '^  level:' | tr -dc '0-9')
    BCC=$(echo "$BS" | grep -E '^  Charge counter:' | tr -dc '0-9')
    if [ "$BATTERY" = 1 ]; then
      BST=; BP=; BI=
      case "$BS" in
        *'UPDATES STOPPED'*) ;;
        *)
          BST=$(echo "$BS" | awk '/^  status: [2-5]$/ { print $2 }')
          BP=$(echo "$BS" | awk '/^  (AC|USB|Wireless|Dock) powered: (true|false)$/ { seen++; if ($3 == "true") on = 1 } END { if (on || seen >= 3) print on+0 }')
          BI=$(battery_current)
          ;;
      esac
      BTS=$(cut -d' ' -f1 /proc/uptime)
      BROW=",$BTS,$BST,$BP,$BI"
    fi
  fi
  UP=$(cut -d' ' -f1 /proc/uptime)
  C0=$(cat $P_C0); C1=$(cat $P_C1); C2=$(cat $P_C2); C3=$(cat $P_C3)
  G0=$(cat $P_G0); G1=$(cat $P_G1); G2=$(cat $P_G2); G3=$(cat $P_G3)
  SK=$(cat $P_SKIN); SH=$(cat $P_SHELL); QU=$(cat $P_QUIET); XO=$(cat $P_XO); BA=$(cat $P_BATT)
  N0=$(cat $P_N0); N1=$(cat $P_N1); M0=$(cat $P_M0); M1=$(cat $P_M1); M2=$(cat $P_M2); M3=$(cat $P_M3)
  T0=$(tr '\n' ';' < $TIS0 | tr ' ' ':')
  T2=$(tr '\n' ';' < $TIS2 | tr ' ' ':')
  T5=$(tr '\n' ';' < $TIS5 | tr ' ' ':')
  T7=$(tr '\n' ';' < $TIS7 | tr ' ' ':')
  GB=$(cat $GPUBUSY 2>/dev/null)
  GBUSY=$(echo $GB | cut -d' ' -f1); GIDLE=$(echo $GB | cut -d' ' -f2)
  CACT=$(cpu_activity)
  # 单次 cat 批量读 9 个 cpufreq 节点 + awk 拼接 (cpu0/4/5/7 在 8Gen3 恒存在),
  # 较逐个 cat 减少进程 spawn, 降低对采样节拍的影响。顺序:
  # cpu0_cap,cpu4_cap,cpu5_cap,cpu7_cap,cpu7_cur,cpu0_hw,cpu4_hw,cpu5_hw,cpu7_hw。
  CAPS=$(cat $CF0/scaling_max_freq $CF4/scaling_max_freq $CF5/scaling_max_freq $CF7/scaling_max_freq $CF7/scaling_cur_freq $CF0/cpuinfo_max_freq $CF4/cpuinfo_max_freq $CF5/cpuinfo_max_freq $CF7/cpuinfo_max_freq 2>/dev/null | awk '{printf "%s%s",(NR>1?",":""),$0}')
  echo "$UP,$C0,$C1,$C2,$C3,$G0,$G1,$G2,$G3,$SK,$SH,$QU,$XO,$BA,$T0,$T2,$T5,$T7,$GBUSY,$GIDLE,$BV,$BT,$BL,$BCC,$N0,$N1,$M0,$M1,$M2,$M3,$CACT,$CAPS$BROW" >> "$OUT"
  i=$((i + 1))
  sleep "$IV"
done