#!/bin/sh
# 用 NDK 编译原生 GPU 负载 (EGL/GLES2 离屏渲染).
# NDK 路径可用 HEATINFER_NDK 覆盖.
set -e
NDK=${HEATINFER_NDK:-/home/xht/sereno/sdk/android-ndk-r27c}
CC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang
cd "$(dirname "$0")"
$CC -O2 egl_probe.c -o egl_probe -lEGL -lGLESv2 -lm
echo "built: $(pwd)/egl_probe"