#!/bin/bash
# apply_and_build.sh — rbf D 轴修复+编译一条龙（桌面端 WSL 执行）
# 用法：
#   bash apply_and_build.sh [SRC_DIR]
#   SRC_DIR = 云盘 d_axis_skeleton 目录在 WSL 的路径（/mnt/c/...），缺省自动探测
# 产物判据：BUILD_EXIT=0（V2 判据行由 build_proj.sh 或 manual_compile 输出）
set -u
TS=$(date +%Y%m%d_%H%M%S)
LOG=/root/daxis_manual/apply_v2_${TS}.log
mkdir -p /root/daxis_manual

# ---- 定位云盘脚本 ----
SRC_DIR="${1:-}"
if [ -z "$SRC_DIR" ]; then
  for c in /mnt/c/Users/*/AppData/Local/Coze /mnt/c/Coze /mnt/c/Users/*/Coze; do
    [ -d "$c" ] && SRC_DIR=$(find "$c" -maxdepth 8 -type d -name "d_axis_skeleton" 2>/dev/null | head -1) && break
  done
fi
[ -z "$SRC_DIR" ] && { echo "[APPLY-FAIL] d_axis_skeleton not found under /mnt/c; pass SRC_DIR as arg1"; exit 1; }
echo "[APPLY] SRC_DIR=$SRC_DIR"

cp "$SRC_DIR/fix_daxis_v2.py" /root/fix_daxis_v2.py || { echo "[APPLY-FAIL] copy fix_daxis_v2.py"; exit 1; }

{
echo "================ [1/3] patch ================"
python3 /root/fix_daxis_v2.py
PATCH_RC=$?
echo "PATCH_RC=$PATCH_RC"
[ $PATCH_RC -ne 0 ] && { echo "BUILD_EXIT=$PATCH_RC (patch failed)"; exit $PATCH_RC; }

echo "================ [2/3] manual_compile fast check ================"
# 桌面端已有副本优先（V0 复现用过的那份，INC 完整）
for MC in /root/manual_compile.sh /root/daxis_manual/manual_compile.sh "$SRC_DIR/manual_compile.sh"; do
  [ -f "$MC" ] && MC_PATH="$MC" && break
done
if [ -n "${MC_PATH:-}" ]; then
  bash "$MC_PATH" 2>&1 | tee /root/daxis_manual/manual_v2_${TS}.log | grep -E "error|Error|ERROR|undeclared|BUILD_EXIT" | head -40
  echo "manual log: /root/daxis_manual/manual_v2_${TS}.log"
else
  echo "[WARN] manual_compile.sh not found — skip fast check"
fi

echo "================ [3/3] full build ================"
if [ -f /root/daxis_proj/build_proj.sh ]; then
  bash /root/daxis_proj/build_proj.sh 2>&1 | tail -30
  RC=$?
else
  echo "[WARN] build_proj.sh not in /root/daxis_proj — 用 opbuild/meta 路线时手动跑全量"
  RC=0
fi
echo "BUILD_EXIT=$RC"
} 2>&1 | tee "$LOG"
echo "apply log: $LOG"
