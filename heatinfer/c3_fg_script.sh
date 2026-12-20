#!/system/bin/sh
# C3 前台场景驱动器 (计划 v2 §3.2): 独立进程按设备时钟发出前台动作。
# 禁用旧调度器每控制周期末尾自动滑动; 动作时刻由本脚本按 /proc/uptime 调度。
# 场景 (每 60s 周期, 滑动均 300ms 纵向交替):
#   read   : 第 8/28/48s 各一次滑动, 其余静读
#   burst  : [5,15)/[25,35)/[45,55) 每秒一次滑动
#   cpu_ui : burst 滑动 + [10,25)/[40,55) 4-7 核 CPU 负载
# 用法: sh c3_fg_script.sh <scene> <start_uptime> <duration_s> <phase_offset_s> <动作日志> [swipe_t]
# 动作日志列: uptime,planned_rel_t,actual_rel_t,type,arg  (供主机核对真实偏移)
# trans 场景 (§2.2.4 独立转场验证): 第6参 swipe_t 为首次滑动相对时刻,
#   静读 settling 后单次滑动再静读观察恢复; 覆盖刚选完挡就开始滑动。
SCENE=$1
START=$2
DUR=$3
OFFSET=$4
LOG=$5
SWIPE_T=${6:-2}
W=720; Y1=2400; Y2=800   # 1440x3200 屏信息流滑动坐标
LOAD_CORES=4,5,6,7

echo "uptime,planned_rel_t,actual_rel_t,type,arg" > "$LOG"

# 生成事件表 "rel_t type arg" (按时间排序)。swipe arg: 0=上滑 1=下滑。
events() {
  case "$SCENE" in
    read)
      awk -v d="$DUR" 'BEGIN{
        for(b=0;b<d;b+=60){
          print b+8,"swipe",0; print b+28,"swipe",1; print b+48,"swipe",0
        }}' ;;
    burst)
      awk -v d="$DUR" 'BEGIN{
        n=0
        for(b=0;b<d;b+=60){
          for(w=0;w<3;w++){
            s=b+5+w*20
            for(t=s;t<s+10;t++){ print t,"swipe",(n%2); n++ }
          }
        }}' ;;
    cpu_ui)
      awk -v d="$DUR" 'BEGIN{
        n=0
        for(b=0;b<d;b+=60){
          for(w=0;w<3;w++){
            s=b+5+w*20
            for(t=s;t<s+10;t++){ print t,"swipe",(n%2); n++ }
          }
          print b+10,"load_start",0; print b+25,"load_stop",0
          print b+40,"load_start",0; print b+55,"load_stop",0
        }}' ;;
    read_cpu_ui)
      # 标定轮 (§2.2): 前 60s read (8/28/48 滑动), 后 60s cpu_ui (burst+负载)。
      awk -v d="$DUR" 'BEGIN{
        print 8,"swipe",0; print 28,"swipe",1; print 48,"swipe",0
        print 60,"switch",0
        n=0
        for(b=60;b<d;b+=60){
          for(w=0;w<3;w++){
            s=b+5+w*20
            for(t=s;t<s+10;t++){ print t,"swipe",(n%2); n++ }
          }
          print b+10,"load_start",0; print b+25,"load_stop",0
          print b+40,"load_start",0; print b+55,"load_stop",0
        }}' ;;
    trans)
      # 独立转场 (§2.2.4): 单次滑动在 rel=SWIPE_T (OFFSET 仍为区组相位平移)。
      awk -v st="$SWIPE_T" 'BEGIN{ print st,"swipe",0 }' ;;
    *) echo "unknown scene $SCENE" >&2; exit 2 ;;
  esac
}

EVENTS=/data/local/tmp/heatinfer_c3fg_events.$$
events | sort -n > "$EVENTS"

# 按设备时钟等待并执行。sleep 小数由 toybox 支持; 等待循环防 early wake。
wait_until() {
  target=$1
  while :; do
    now=$(cut -d' ' -f1 /proc/uptime)
    left=$(awk -v a="$target" -v b="$now" 'BEGIN{printf "%.3f", a-b}')
    cmp=$(awk -v x="$left" 'BEGIN{print (x>0.02)?1:0}')
    [ "$cmp" = 0 ] && break
    sleep "$left"
  done
}

while read -r rel type arg; do
  [ -z "$rel" ] && continue
  # 超出请求时长 DUR 的事件不执行 (read/burst 末块 b+48 可能 overshoot DUR,
  # 否则 fg 脚本跑到 START+DUR 之外, 主机 wait 超时且动作完成率虚高)。
  over=$(awk -v r="$rel" -v d="$DUR" 'BEGIN{print (r>=d)?1:0}')
  [ "$over" = 1 ] && continue
  abs=$(awk -v s="$START" -v o="$OFFSET" -v r="$rel" 'BEGIN{printf "%.3f", s+o+r}')
  wait_until "$abs"
  now=$(cut -d' ' -f1 /proc/uptime)
  actual=$(awk -v n="$now" -v s="$START" -v o="$OFFSET" 'BEGIN{printf "%.3f", n-s-o}')
  case "$type" in
    swipe)
      if [ "$arg" = 0 ]; then
        input swipe $W $Y1 $W $Y2 300
      else
        input swipe $W $Y2 $W $Y1 300
      fi ;;
    load_start)
      sh /data/local/tmp/load.sh "$LOAD_CORES" >/dev/null 2>&1 & ;;
    load_stop)
      sh /data/local/tmp/stop_load.sh >/dev/null 2>&1 ;;
    switch) : ;;  # 场景切换标记 (仅记录时刻) ;;
  esac
  echo "$now,$rel,$actual,$type,$arg" >> "$LOG"
done < "$EVENTS"

# 收尾确保负载停止。
sh /data/local/tmp/stop_load.sh >/dev/null 2>&1
rm -f "$EVENTS"