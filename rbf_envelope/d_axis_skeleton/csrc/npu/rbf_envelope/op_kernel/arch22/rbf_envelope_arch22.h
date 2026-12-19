// D轴骨架 — rbf_envelope arch22 (A2/A3) kernel header
//
// 移植来源与参考：
//   1. ops-gnn backward_segment_cmp/op_kernel/arch22/ — AIV 向量模型完整范式
//      （TPipe / double buffer / event sync / kernel launch）
//   2. ops-gnn binary_elewise/op_kernel/arch22/ — AIV kernel 结构
//      （Init/Process 两阶段、GetBlockIdx 分核、DataCopyPad 非对齐）
//   3. ops-gnn csrmm/op_kernel/arch22/ — 复杂 AIV kernel 范例
//   4. B轴设计文档 §3.2.2 — rbf_envelope kernel 侧设计
//
// 移植决策要点：
//   - arch22 使用 AIV 向量编程模型（非 SIMT）
//   - 每 AIV core 处理 [tileStartE, tileEndE) 行 × K 列的输出
//   - double buffer 流水：CopyIn ↔ Compute ↔ CopyOut 三段重叠
//   - 写主导负载：Store 流水优先，让写出缓冲尽早释放
//   - 非 32B 对齐尾块通过 DataCopyPad 处理
//   - fp16/bf16 输出用 Cast + RoundMode::CAST_RINT 单次舍回
//
// 目标 SoC：HiDevLab 真机 Ascend910_9382 = A3 = arch22 世代
// 验证：真机（非模拟器）

#pragma once
#include <cstdint>
#include <acl/acl.h>

// 前向声明 TilingData（定义在 op_host/rbf_envelope_tiling.h）
namespace opsgnn { struct TilingData; }

namespace opsgnn {
namespace arch22 {

// ─────────────────────────────────────────────
// Kernel 入口（arch22 AIV 向量 kernel）
//
// 模板参数在编译期固定 mode × dtype 组合：
//   MODE: 0=bessel, 1=gaussian
//   DTYPE: 0=fp32, 1=fp16, 2=bf16
//
// 函数签名遵循 ops-gnn arch22 kernel 范式：
//   __attribute__((aiv)) __global__ __aicore__
//   参考：backward_segment_cmp_kernel.h L204-222
// ─────────────────────────────────────────────

template <uint32_t MODE, uint32_t DTYPE>
__attribute__((aiv)) __global__ __aicore__ void RbfEnvelopeKernelArch22(
    __gm__ const void* dist,        // GM: 输入 dist (E elems, 原始 dtype)
    __gm__ const float* centers,    // GM: centers_or_freq (K elems, fp32)
    __gm__ void* out,               // GM: 输出 (E×K elems, 原始 dtype)
    const TilingData tiling);       // tiling 参数（值传递，参考 bsc 模式）

// ─────────────────────────────────────────────
// Launch 接口（host 侧调用）
//
// 负责：
//   1. 根据 tiling.mode × tiling.dtype 选择模板实例化
//   2. 计算 grid 大小（= activeCoreNum）
//   3. 以 <<<cores, nullptr, stream>>> 发射 kernel
//
// 参考：backward_segment_cmp.cpp L20-33 的 launch 范式
// ─────────────────────────────────────────────

aclError RbfEnvelopeLaunchArch22(
    void* dist_ptr,
    void* centers_ptr,
    void* out_ptr,
    const TilingData& tiling,
    aclrtStream stream);

}  // namespace arch22
}  // namespace opsgnn
