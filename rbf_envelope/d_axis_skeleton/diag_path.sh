#!/bin/bash
# 诊断：PATH 与 asc_opc 可达性
source /usr/local/Ascend/ascend-toolkit/set_env.sh
echo "=== PATH 中的 ascend 条目 ==="
echo "$PATH" | tr ':' '\n' | grep -i 'cann\|ascend'
echo "=== which asc_opc ==="
which asc_opc || echo "NOT_IN_PATH"
echo "=== set_env.sh 的 bin 相关行 ==="
grep -n 'bin' /usr/local/Ascend/ascend-toolkit/set_env.sh | head -10
