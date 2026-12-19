#!/bin/bash
# D轴 Step 1: arch22 kernel 单编（官方 ASC 编译规则：--asc-aicore-lang，判据 BUILD_EXIT=0）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
H=${ASCEND_HOME_PATH}
T=$H/x86_64-linux/tikcpp/tikcfw
cd "/mnt/c/Users/Designer/Coze/Drive/编程专家/rbf_envelope/d_axis_skeleton"
echo "--- Step1 编译 arch22 (ccec dav-c220-vec --asc-aicore-lang) ---"
ccec -c -O2 --std=c++17 \
  -DOPSGNN_DAV_2201 -D__CCE_AICORE__=220 \
  --cce-aicore-arch=dav-c220-vec \
  --cce-aicore-only \
  -mllvm -cce-aicore-stack-size=0x8000 \
  -mllvm -cce-aicore-function-stack-size=0x8000 \
  -mllvm -cce-aicore-record-overflow=true \
  -mllvm -cce-aicore-addr-transform \
  -mllvm -cce-aicore-dcci-insert-for-scalar=false \
  -I$T \
  -I$T/impl \
  -I$T/lib \
  -I$T/interface \
  -I$T/kernel_tiling \
  -I$H/include \
  -I$H/x86_64-linux/include \
  -I./csrc/npu/rbf_envelope/op_host \
  -I./csrc/npu/rbf_envelope/op_kernel \
  --asc-aicore-lang \
  csrc/npu/rbf_envelope/op_kernel/arch22/rbf_envelope_arch22.cpp \
  -o rbf_envelope_arch22.o > /root/build_step1.log 2>&1
echo "BUILD_EXIT=$?"
echo "--- 输出尾部 ---"
tail -40 /root/build_step1.log
