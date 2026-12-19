#!/bin/bash
# 对比备份与当前：CopyIn/LoadCentersOnce 定义是否存在 + R7/R9 替换段
BK=/root/daxis_backup_20261218_234303_arch22.cpp.bak
CU=/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.cpp
echo "=== 备份中的函数清单 ==="
grep -n "__aicore__ inline\|inline void\|inline uint32_t" $BK | grep -v "^\s*//" | head -15
echo "=== 备份 CopyIn 定义 ==="
BKLINE=$(grep -n "inline void CopyIn" $BK | head -1 | cut -d: -f1)
echo "CopyIn at backup L$BKLINE"
sed -n "${BKLINE},$((BKLINE+45))p" $BK
