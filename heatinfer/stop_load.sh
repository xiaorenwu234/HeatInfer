#!/system/bin/sh
# 停止所有 CPU 负载
if [ -f /data/local/tmp/heatinfer_load.pids ]; then
  kill $(cat /data/local/tmp/heatinfer_load.pids) 2>/dev/null
  rm /data/local/tmp/heatinfer_load.pids
fi
# 兜底: 清理残留 busy-loop
pkill -f 'while :; do :; done' 2>/dev/null
exit 0