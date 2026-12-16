#!/system/bin/sh
# HeatInfer 设备端采样器: 1Hz 记录温度/CPU频点驻留/GPU占用/电池基础信息
# 用法: sh sampler.sh <输出csv> [间隔秒]
OUT=${1:-/data/local/tmp/heatinfer.csv}
IV=${2:-1}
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

echo "uptime,c0,c1,c2,c3,g0,g1,g2,g3,skin,shell,quiet,xo,batt,tis0,tis2,tis5,tis7,gbusy,gidle,bv,bt,bl,bcc,n0,n1,m0,m1,m2,m3,cact" > "$OUT"
touch "$RUNFLAG"
echo $$ > /data/local/tmp/heatinfer.pid

BV=0; BT=0; BL=0; BCC=0
i=0
while [ -f "$RUNFLAG" ]; do
  if [ $((i % 10)) -eq 0 ]; then
    BS=$(dumpsys -t 2 battery 2>/dev/null)
    BV=$(echo "$BS" | grep -E '^  voltage:' | tr -dc '0-9')
    BT=$(echo "$BS" | grep -E '^  temperature:' | tr -dc '0-9')
    BL=$(echo "$BS" | grep -E '^  level:' | tr -dc '0-9')
    BCC=$(echo "$BS" | grep -E '^  Charge counter:' | tr -dc '0-9')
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
  echo "$UP,$C0,$C1,$C2,$C3,$G0,$G1,$G2,$G3,$SK,$SH,$QU,$XO,$BA,$T0,$T2,$T5,$T7,$GBUSY,$GIDLE,$BV,$BT,$BL,$BCC,$N0,$N1,$M0,$M1,$M2,$M3,$CACT" >> "$OUT"
  i=$((i + 1))
  sleep "$IV"
done