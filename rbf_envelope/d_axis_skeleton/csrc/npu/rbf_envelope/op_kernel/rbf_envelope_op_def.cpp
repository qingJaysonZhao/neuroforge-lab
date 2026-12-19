// D轴工程入口：opbuild 按算子名平铺定位 kernel 源 + tilingkey 分发
// key = mode*3 + dtype（0..5）：0 bessel/fp32, 1 bessel/fp16, 2 bessel/bf16,
//                              3 gaussian/fp32, 4 gaussian/fp16, 5 gaussian/bf16
#include "arch22/rbf_envelope_arch22.cpp"

extern "C" __global__ __aicore__ void rbf_envelope_op_def(
    GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    // key = mode*3 + dtype；kernel 为 arch22.cpp RBF_DEF_KERNEL 生成的具名函数
    if (TILING_KEY_IS(0))      { rbf_env_k_m0_d0(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(1)) { rbf_env_k_m0_d1(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(2)) { rbf_env_k_m0_d2(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(3)) { rbf_env_k_m1_d0(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(4)) { rbf_env_k_m1_d1(dist, centers_or_freq, out, tiling); }
    else if (TILING_KEY_IS(5)) { rbf_env_k_m1_d2(dist, centers_or_freq, out, tiling); }
}
