#!/bin/bash
# D轴 cmake 构建 v3：op_host 最小 def + kernel 编译
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCENDC_BUILD_LOG_DIR=/root/daxis_buildlog  # 开启 cce 编译日志（错误不再进黑洞）
PROJ=/root/daxis_proj
SKEL='/mnt/c/Users/Designer/Coze/Drive/编程专家/rbf_envelope/d_axis_skeleton'
cd "$PROJ"
# 修复目录结构：嵌套 op_host/op_host 的 CMakeLists 挪回，业务 cpp 移出工程
if [ -d op_host/op_host ]; then mv op_host/op_host/CMakeLists.txt op_host/ && rm -rf op_host/op_host; fi
mkdir -p /root/daxis_host_disabled
mv op_host/rbf_envelope_host.cpp op_host/rbf_envelope_host.h op_host/rbf_envelope_tiling.h /root/daxis_host_disabled/ 2>/dev/null
cp "$SKEL/minimal_op_def.cpp" op_host/minimal_op_def.cpp
# op_kernel/CMakeLists.txt 的 TILING_LIBRARY 必须指回 cust_optiling（op_host 恢复后该目标存在）
sed -i 's/TILING_LIBRARY ""/TILING_LIBRARY cust_optiling/' op_kernel/CMakeLists.txt
# kernel 编译需要 tiling 头（arch22.cpp include ../../op_host/rbf_envelope_tiling.h）；.h 不进 aux_source_directory
cp /root/daxis_host_disabled/rbf_envelope_tiling.h op_host/rbf_envelope_tiling.h
# opbuild 按算子名找平铺入口源文件（opFile.value=rbf_envelope_op_def → rbf_envelope_op_def.cpp）
# 入口约定：extern "C" __global__ __aicore__ void <op蛇形名> + TILING_KEY_IS(字面量) 分发
# key 编码 = mode*3 + dtype（0..5）——Step 2 host 侧 SetTilingKey 必须同编码
cat > op_kernel/rbf_envelope_op_def.cpp <<'EOF'
// D轴工程入口：opbuild 按算子名平铺定位 kernel 源 + tilingkey 分发
// key = mode*3 + dtype（0..5）：0 bessel/fp32, 1 bessel/fp16, 2 bessel/bf16,
//                              3 gaussian/fp32, 4 gaussian/fp16, 5 gaussian/bf16
#include "arch22/rbf_envelope_arch22.cpp"

extern "C" __global__ __aicore__ void rbf_envelope_op_def(
    GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR tiling)
{
    // key = mode*3 + dtype；kernel 为 arch22.cpp RBF_DEF_KERNEL 生成的具名函数
    if (TILING_KEY_IS(0))      { rbf_env_k_m0_d0(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(1)) { rbf_env_k_m0_d1(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(2)) { rbf_env_k_m0_d2(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(3)) { rbf_env_k_m1_d0(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(4)) { rbf_env_k_m1_d1(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(5)) { rbf_env_k_m1_d2(dist, centers_or_freq, out, tiling); }
}
EOF
rm -rf build_out
echo '=== cmake configure ==='
cmake -S . -B build_out \
  -DASCEND_COMPUTE_UNIT=ascend910b \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.0.0 \
  -Dvendor_name=rbfenv \
  -DENABLE_TEST=FALSE \
  -DENABLE_SOURCE_PACKAGE=TRUE \
  -DENABLE_BINARY_PACKAGE=TRUE \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > /root/daxis_conf.log 2>&1
echo "CONF_EXIT=$?"
tail -20 /root/daxis_conf.log
echo '=== build ==='
cmake --build build_out --target binary package -j8 > /root/daxis_build.log 2>&1
echo "BUILD_EXIT=$?"
tail -60 /root/daxis_build.log
