#!/bin/bash
# 单 key 手跑 + 抢救 meta 目录（失败后 opbuild 会清理，需在编译后立即拷贝）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCENDC_BUILD_LOG_DIR=/root/daxis_buildlog
mkdir -p /root/daxis_buildlog
cd /root/daxis_proj/build_out/op_kernel/RbfEnvelopeOpDef_ascend910b/kernel_7
bash ../bin_param/RbfEnvelopeOpDef-rbf_envelope_op_def-3.sh \
  --kernel-src=/root/daxis_proj/op_kernel/rbf_envelope_op_def.cpp \
  /root/daxis_proj/build_out/op_kernel/RbfEnvelopeOpDef_ascend910b/dynamic/RbfEnvelopeOpDef.py \
  /root/daxis_proj/build_out/op_kernel/ascendc_kernels/binary/ascend910b/rbf_envelope_op_def \
  dummy 2>&1 | tail -3
# 立即抢救 meta（后台监控期间持续拷贝——清理可能随时发生）
mkdir -p /root/daxis_meta_rescue
for i in $(seq 1 30); do
  for d in /root/daxis_proj/build_out/op_kernel/RbfEnvelopeOpDef_ascend910b/kernel_*/kernel_meta_*; do
    [ -d "$d" ] && cp -r "$d" "/root/daxis_meta_rescue/$(basename $d)_try${i}" 2>/dev/null
  done
  sleep 0.2
done
echo '=== 抢救结果 ==='
ls /root/daxis_meta_rescue/ | head -5
echo '=== 编译日志文件 ==='
find /root/daxis_buildlog -type f 2>/dev/null | head -5
