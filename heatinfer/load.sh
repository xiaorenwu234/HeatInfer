#!/system/bin/sh
# 用法: sh load.sh <cpu列表,逗号分隔>  (前台运行, 由主机保持 adb 会话)
# 每个指定核绑定一个 busy-loop, 产生纯 CPU 满载阶跃激励
PIDS=/data/local/tmp/heatinfer_load.pids
: > "$PIDS"
OLDIFS=$IFS
IFS=','
for c in $1; do
  MASK=$(printf '%x' $((1 << c)))
  taskset "$MASK" sh -c 'while :; do :; done' >/dev/null 2>&1 &
  echo $! >> "$PIDS"
done
IFS=$OLDIFS
wait