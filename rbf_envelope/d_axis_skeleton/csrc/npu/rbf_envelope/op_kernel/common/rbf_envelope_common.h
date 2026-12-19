// D轴骨架 — rbf_envelope 公共常量与数据结构
//
// 来源：C轴骨架 common/rbf_envelope_common.h + B轴设计文档 §3.2.2
// 本文件为 arch 无关的共享定义，arch22/arch35 均 include。
//
// 移植决策：
//   - kRbfEps / kRbfPi 源自 B轴设计文档计算公式（golden.py 语义）
//   - K_MAX 源自 B轴 §3.2.1 "centers 常驻 UB 要求 K≤64"
//   - BUFFER_NUM_DEFAULT 源自 B轴 §3.2.1 "开启 double buffer (BUFFER_NUM≥2)"
//   - RbfEnvelopeDtypeTraits 源自 C轴骨架 common 的 IsHalfPrecision，
//     扩展为完整 dtype trait（含 byte_size / needs_cast_back）

#pragma once
#include <cstdint>

namespace opsgnn {
namespace rbf_common {

// ─────────────────────────────────────────────
// 数学常量（B轴设计文档 §计算公式，golden.py 语义）
// ─────────────────────────────────────────────

constexpr float kRbfEps       = 1e-8f;                      // bessel d=0 除法保护
constexpr float kRbfPi        = 3.14159265358979323846f;    // envelope cos(pi*x)
constexpr float kRbfHalf      = 0.5f;                       // envelope 0.5*(cos+1)
constexpr float kRbfOne       = 1.0f;                       // clamp 上界

// ─────────────────────────────────────────────
// 容量约束（B轴 §3.2.1）
// ─────────────────────────────────────────────

constexpr uint32_t K_MAX              = 64;   // centers 常驻 UB，K≤64
constexpr uint32_t BUFFER_NUM_DEFAULT = 2;    // double buffer
constexpr uint32_t UB_RESERVED_BYTES  = 2048; // scalar/event bookkeeping，保守估计
constexpr uint32_t BYTE_ALIGN         = 32;   // 32B 对齐（边界语义第5条）

// ─────────────────────────────────────────────
// Mode / Dtype 编码（B轴 §3.2.1 tilingkey 规划）
// ─────────────────────────────────────────────

enum RbfMode : uint32_t {
    kRbfBessel   = 0,
    kRbfGaussian = 1,
};

enum RbfDtype : uint32_t {
    kRbfFloat32  = 0,
    kRbfFloat16  = 1,
    kRbfBFloat16 = 2,
};

// ─────────────────────────────────────────────
// Dtype trait（arch 无关）
// 来源：C轴骨架 IsHalfPrecision + 扩展
// ─────────────────────────────────────────────

template <RbfDtype D>
struct RbfDtypeTraits;

template <>
struct RbfDtypeTraits<kRbfFloat32> {
    static constexpr uint32_t byte_size      = 4;
    static constexpr bool     needs_cast_back = false;   // fp32 直写
    static constexpr bool     is_half_prec    = false;
};

template <>
struct RbfDtypeTraits<kRbfFloat16> {
    static constexpr uint32_t byte_size      = 2;
    static constexpr bool     needs_cast_back = true;    // fp32→fp16 CAST_RINT
    static constexpr bool     is_half_prec    = true;
};

template <>
struct RbfDtypeTraits<kRbfBFloat16> {
    static constexpr uint32_t byte_size      = 2;
    static constexpr bool     needs_cast_back = true;    // fp32→bf16 CAST_NONE
    static constexpr bool     is_half_prec    = true;
};

// ─────────────────────────────────────────────
// 对齐辅助
// 来源：backward_segment_cmp_kernel.h AlignUp 模式
//   ops-gnn/csrc/npu/backward_segment_cmp/op_kernel/arch22/
// ─────────────────────────────────────────────

__aicore__ inline uint32_t AlignUp32(uint32_t bytes) {
    return (bytes + BYTE_ALIGN - 1) / BYTE_ALIGN * BYTE_ALIGN;
}

// ─────────────────────────────────────────────
// UB 预算计算（B轴 §3.2.1 内存优化策略）
//
//   Total UB per tile:
//     bufferNum * E_chunk * (K + 1 + 1) * sizeof(fp32)   // out + dist + env/temp
//     + K * sizeof(fp32)                                    // centers resident
//     + UB_RESERVED_BYTES
//     <= ubBytes
//
//   Solve for E_chunk:
//     E_chunk = (ubBytes - UB_RESERVED_BYTES - K*sizeof(fp32))
//             / (bufferNum * (K + 2) * sizeof(fp32))
//
// 注意：具体字节数以运行时 GetCoreMemSize 查询为准，
//       此处仅给出构成式（B轴 §3.2.1 "估算值"）。
// ─────────────────────────────────────────────

__aicore__ inline uint64_t ComputeEChunk(
    uint32_t ubBytes, uint32_t K, uint32_t bufferNum)
{
    const uint32_t fp32 = sizeof(float);
    const uint32_t resident = K * fp32 + UB_RESERVED_BYTES;
    if (ubBytes <= resident) return 1;   // UB 不够，保底 1 行
    const uint32_t perRowPerBuf = (K + 2) * fp32;  // out_row + dist + env/temp
    const uint32_t denom = bufferNum * perRowPerBuf;
    if (denom == 0) return 1;
    uint64_t chunk = (ubBytes - resident) / denom;
    return chunk >= 1 ? chunk : 1;
}

}  // namespace rbf_common
}  // namespace opsgnn
