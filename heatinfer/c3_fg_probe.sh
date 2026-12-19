#!/system/bin/sh
# C3 前台/帧统计探针 (计划 v2 §2.3/§3.4): 独立进程 1Hz, 按 uptime 与热采样对齐。
# 记录焦点包名/焦点校验/显示刷新率/gfxinfo 累计帧与卡顿帧。
# 与 sampler.sh 分离运行, 避免 dumpsys 开销拖慢热采样 1Hz 节拍。
# gfxinfo 读累计总计 (Total frames rendered / Janky frames), 主机侧差分得每拍增量;
# 不读清零型 framestats (禁重复读清零计数器), 故只报卡顿帧占比, 不声称端到端延迟。
# 用法: sh c3_fg_probe.sh <输出csv> <目标包名> [间隔秒]
OUT=${1:-/data/local/tmp/heatinfer_c3fg.csv}
TARGET=${2:-com.android.settings}
IV=${3:-1}
RUNFLAG=/data/local/tmp/heatinfer.c3fg.run

echo "uptime,fg_pkg,focus_ok,refresh_hz,gfx_total,gfx_janky" > "$OUT"
touch "$RUNFLAG"
echo $$ > /data/local/tmp/heatinfer.c3fg.pid

RH=
i=0
while [ -f "$RUNFLAG" ]; do
  UP=$(cut -d' ' -f1 /proc/uptime)
  FOCUS=$(timeout 2s dumpsys window 2>/dev/null | grep 'mCurrentFocus=Window' | head -1)
  FGPKG=$(echo "$FOCUS" | awk '{for(k=1;k<=NF;k++) if($k ~ /\//){split($k,a,"/"); print a[1]; exit}}')
  case "$FOCUS" in
    *"$TARGET/"*) FOK=1 ;;
    *) FOK=0 ;;
  esac
  # 刷新率变化缓慢, 每 5 拍读一次 (ZOH 保持), 降低 dumpsys display 开销。
  if [ $((i % 5)) -eq 0 ] || [ -z "$RH" ]; then
    RH=$(timeout 2s dumpsys display 2>/dev/null | grep -o 'renderFrameRate [0-9.]*' | head -1 | awk '{print $2}')
  fi
  # 仅在焦点命中目标时读 gfxinfo (累计总计, 读取不清零)。
  GT=; GJ=
  if [ "$FOK" = 1 ]; then
    GFX=$(timeout 2s dumpsys gfxinfo "$TARGET" 2>/dev/null)
    GT=$(echo "$GFX" | awk '/Total frames rendered:/{print $4; exit}')
    GJ=$(echo "$GFX" | awk '/Janky frames:/{print $3; exit}')
  fi
  echo "$UP,$FGPKG,$FOK,$RH,$GT,$GJ" >> "$OUT"
  i=$((i + 1))
  sleep "$IV"
done