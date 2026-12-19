// D轴骨架 — rbf_envelope arch22 (A2/A3) kernel 移植件
//
// ═══════════════════════════════════════════════════════════════
// 移植总述
// ═══════════════════════════════════════════════════════════════
//
// 参考源（ops-gnn arch22 算子，均为只读参考）：
//   [REF-BSC]  backward_segment_cmp/op_kernel/arch22/backward_segment_cmp_kernel.h
//              AIV kernel 范式：TPipe / double buffer / event / DataCopyPad
//   [REF-BIN]  binary_elewise/op_kernel/arch22/binary_elewise.cpp
//              AIV kernel 结构：Init/Process、GetBlockIdx 分核、chunk 循环
//   [REF-COA2] coalesce/op_kernel/arch22/coalesce.cpp
//              arch22 segment reduce 范式
//   [REF-CSRMM] csrmm/op_kernel/arch22/csrmm_kernel.h
//              复杂 AIV kernel（多 buffer / 多阶段流水）
//
// knn arch35 参考（ops-gnn knn/op_kernel/arch35/）：
//   [REF-KNN]  knn_kernel.cpp — SIMT 模型，仅 arch35
//              注意：knn 无 arch22 实现；rbf_envelope arch22 移植不直接转换 knn，
//              而是参照已有 arch22 算子（BSC/BIN/COA2/CSRMM）的 AIV 向量模型
//              实现 rbf_envelope 的计算逻辑
//
// 目标 SoC：Ascend910_9382 = A3 = arch22 世代
// 编程模型：AIV 向量（非 SIMT）
// 验证：真机（非模拟器）
//
// ═══════════════════════════════════════════════════════════════
// API 差异点（arch35 SIMT → arch22 AIV 适配）
// ═══════════════════════════════════════════════════════════════
//
// | 维度             | arch35 SIMT [REF-KNN]           | arch22 AIV (本文件)              |
// |------------------|----------------------------------|----------------------------------|
// | 执行模型         | __simt_vf__ + Simt::VF_CALL     | __attribute__((aiv)) + TPipe     |
// | 线程/核心        | GetBlockIdx/GetThreadIdx         | GetBlockIdx (每 block = 1 AIV)   |
// | 数据搬运         | __gm__ 直接读写                  | DataCopyPad + TQue/GlobalTensor  |
// | 同步             | asc_syncthreads                  | SetFlag/WaitFlag + PipeBarrier   |
// | buffer 管理      | 本地数组                          | TPipe::InitBuffer + TQue/TBuf    |
// | 非对齐处理       | 天然支持（标量循环）              | DataCopyPad + 尾块特殊处理       |
// | 数学函数         | sinf/cosf/expf/sqrtf             | Sin/Cos/Exp/Sqrt (向量指令)      |
// | 类型转换         | static_cast<float>               | Cast + RoundMode                 |
// | 分核             | blocks + threads 二维            | GetBlockNum/GetBlockIdx 一维     |
//
// 以下标记 [待编译实证] 的 API 差异点，需在 CANN 9.0.0 x86_64 草稿位编译时验证。
//
// ═══════════════════════════════════════════════════════════════


// ── 编译期 arch 守卫 ──
// 来源：[REF-BSC] L14-16, [REF-BIN] L22-24
// 确保本文件仅在 dav-2201 (A2/A3) 目标下编译。
#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/rbf_envelope_arch22.cpp must be compiled for dav-2201 (A2/A3)"
#endif

// ── CANN Ascend C 头文件 ──
// 来源：[REF-BSC] L13, [REF-BIN] L20
// 注意：以下头文件仅在 CANN SDK 编译环境中可用。
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "rbf_envelope_arch22.h"
#include "../../op_host/rbf_envelope_tiling.h"
#include "../common/rbf_envelope_common.h"

using namespace AscendC;

namespace opsgnn {
namespace arch22 {
namespace {

// ═══════════════════════════════════════════════════════════════
// 常量
// ═══════════════════════════════════════════════════════════════

// 来源：[REF-BSC] L21-28（buffer 数量 / 对齐 / UB 保留）
constexpr uint32_t RBF_BYTE_ALIGN       = rbf_common::BYTE_ALIGN;         // 32B
constexpr uint32_t RBF_UB_RESERVED     = rbf_common::UB_RESERVED_BYTES;   // 2048B
constexpr uint32_t RBF_BUFFER_NUM      = rbf_common::BUFFER_NUM_DEFAULT;  // 2 (double buffer)

// ═══════════════════════════════════════════════════════════════
// Kernel 类
//
// 设计来源：
//   - 类结构：[REF-BSC] KernelBackwardSegmentCmp — Init/Process 两阶段
//   - buffer 管理：TPipe + TQue(VECIN) + TBuf(VECCALC)
//     来源：[REF-BSC] L175-177, [REF-BIN] L102-103
//   - 分核：GetBlockIdx/GetBlockNum
//     来源：[REF-BIN] L73-76
//   - 事件同步：AllocEventID + SetFlag/WaitFlag
//     来源：[REF-BSC] L89-91, L164-171
//
// 移植适配：
//   - rbf_envelope 为写主导负载（E×K 输出），双流水设计让 Store 尽早释放
//   - 每个 AIV core 处理 [tileStartE, tileEndE) 行 × K 列
//   - centers 常驻 UB（K≤64，全程仅一次搬入）
//   - dist 按 tile 搬入，fp16/bf16 → fp32 转换
//   - 输出 fp32 → fp16/bf16 单次舍回（CAST_RINT）
// ═══════════════════════════════════════════════════════════════

using rbf_common::AlignUp32;

template <uint32_t MODE, uint32_t DTYPE>
class RbfEnvelopeAivKernel {
public:
    // ─────────────────────────────────────────────
    // Init: 解析 tiling，初始化 buffer 与指针
    //
    // 来源：[REF-BSC] L41-91 (Init 范式)
    // 适配：
    //   - UB 大小从 tiling.ubBytes 获取（host 侧已用 GetCoreMemSize 查询填入）
    //   - E_chunk 由 host 侧计算（使用 rbf_common::ComputeEChunk）
    //   - centers 常驻 buffer 在 Init 中分配
    // ─────────────────────────────────────────────
    __aicore__ inline void Init(
        __gm__ const void* dist,
        __gm__ const void* centers,
        __gm__ void* out,
        const opsgnn::TilingData& tiling,
        TPipe* pipe)
    {
        pipe_ = pipe;

        // ── 解析 tiling 参数 ──
        E_          = tiling.E;
        K_          = tiling.K;
        tileStartE_ = tiling.tileStartE;
        tileEndE_   = tiling.tileEndE;
        E_chunk_    = tiling.E_chunk;
        bufferNum_  = tiling.bufferNum >= 2 ? tiling.bufferNum : RBF_BUFFER_NUM;
        cutoff_     = tiling.cutoff;
        gamma_      = tiling.gamma;
        coeffBessel_ = tiling.coeff_bessel;  // sqrt(2/cutoff)，host 预计算

        // ── 本核行范围校验 ──
        myRows_ = tileEndE_ > tileStartE_ ? tileEndE_ - tileStartE_ : 0;
        if (myRows_ == 0) return;

        // ── 设置 GlobalTensor ──
        // 来源：[REF-BSC] L64-66 (SetGlobalBuffer)
        // 注意：dist/out 为 void*，需根据 DTYPE 转换
        // [待编译实证] void* → __gm__ T* 的 reinterpret 是否在 asc 编译器中合法
        // 备选方案：改为模板参数传入具体类型指针
        SetGlobalBuffers(dist, centers, out);

        // ── 初始化 UB buffer ──
        // 来源：[REF-BSC] L85-87 (InitBuffer)
        //
        // buffer 布局：
        //   distQueue_   : TQue<VECIN, BUFFER_NUM>    — dist 输入 (E_chunk × fp32)
        //   centersBuf_  : TBuf<VECCALC>              — centers 常驻 (K × fp32)
        //   envBuf_      : TBuf<VECCALC>              — envelope 中间量 (E_chunk × fp32)
        //   outQueue_    : TQue<VECOUT, BUFFER_NUM>    — 输出 (E_chunk × K × fp32)
        //
        // [待编译实证] 以下 InitBuffer 调用是否需要处理 32B 对齐
        // 参考 [REF-BSC] 的 rowAlignedBytes_ 计算

        const uint32_t distBufBytes = static_cast<uint32_t>(E_chunk_) * sizeof(float);
        const uint32_t distAligned  = AlignUp32(distBufBytes);
        pipe_->InitBuffer(distQueue_, bufferNum_, distAligned);

        const uint32_t centersBytes = static_cast<uint32_t>(K_) * sizeof(float);
        const uint32_t centersAligned = AlignUp32(centersBytes);
        pipe_->InitBuffer(centersBuf_, centersAligned);

        const uint32_t envBufBytes = static_cast<uint32_t>(E_chunk_) * sizeof(float);
        const uint32_t envAligned  = AlignUp32(envBufBytes);
        pipe_->InitBuffer(envBuf_, envAligned);

        const uint32_t outRowBytes = static_cast<uint32_t>(K_) * sizeof(float);
        const uint32_t outRowAligned = AlignUp32(outRowBytes);
        pipe_->InitBuffer(outQueue_, bufferNum_, E_chunk_ * outRowAligned);
        pipe_->InitBuffer(xBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(float));
        {
            const uint32_t sc = E_chunk_ > K_ ? static_cast<uint32_t>(E_chunk_) : static_cast<uint32_t>(K_);
            pipe_->InitBuffer(scratchBuf_, sc * sizeof(float));
        }
        if constexpr (DTYPE != 0) {
            pipe_->InitBuffer(rawBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(uint16_t));
            pipe_->InitBuffer(castOutBuf_, static_cast<uint32_t>(E_chunk_) * static_cast<uint32_t>(K_) * sizeof(uint16_t));
        }

        // ── 分配事件 ID ──
        // 来源：[REF-BSC] L89-91
        evMte2V_   = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        evVS_      = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
        evVMte3_   = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        evMte3S_   = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_S>());

        // ── 加载 centers 常驻 UB ──
        // 来源：B轴 §3.2.2 "centers_or_freq 在首个 tile 前一次性搬入并常驻 UB"
        LoadCentersOnce();
    }

    // ─────────────────────────────────────────────
    // Process: 主循环，tile-by-tile
    //
    // 来源：[REF-BSC] L93-107 (Process 循环)
    // 适配：
    //   - 外层循环按 E_chunk 步长遍历 [tileStartE, tileEndE)
    //   - 每个 tile 执行 CopyIn → Compute → CopyOut
    //   - double buffer 使 CopyIn 与上一 tile 的 CopyOut 重叠
    // ─────────────────────────────────────────────
    __aicore__ inline void Process()
    {
        if (myRows_ == 0) return;

        for (uint64_t row = tileStartE_; row < tileEndE_; row += E_chunk_) {
            const uint64_t remaining = tileEndE_ - row;
            const uint32_t rows = remaining > E_chunk_
                ? static_cast<uint32_t>(E_chunk_)
                : static_cast<uint32_t>(remaining);

            CopyIn(row, rows);
            Compute(rows);
            CopyOut(row, rows);
        }

        // ── 流水排空 ──
        // 来源：[REF-BSC] L104-106
        PipeBarrier<PIPE_ALL>();
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_S>(evMte3S_);
    }

private:
    // ─────────────────────────────────────────────
    // SetGlobalBuffers: 根据 DTYPE 设置 GM 指针
    //
    // [待编译实证] void* → 类型化 __gm__ 指针的转换
    // 若编译不通过，改为模板参数传入具体类型
    // ─────────────────────────────────────────────
    __aicore__ inline void SetGlobalBuffers(
        __gm__ const void* dist, __gm__ const void* centers, __gm__ void* out)
    {
        centersGm_.SetGlobalBuffer((__gm__ float*)centers, K_);

        // [待编译实证] 根据 DTYPE 选择正确的 GlobalTensor 类型
        // DTYPE=0 (fp32):  T = float
        // DTYPE=1 (fp16):  T = half (uint16_t 存储)
        // DTYPE=2 (bf16):  T = bfloat16_t (uint16_t 存储)
        if constexpr (DTYPE == 0) {
            distGm_f32_.SetGlobalBuffer((__gm__ float *)(
                const_cast<__gm__ void*>(dist)), E_);
            outGm_f32_.SetGlobalBuffer((__gm__ float *)(out), E_ * K_);
        } else if constexpr (DTYPE == 1) {
            distGm_f16_.SetGlobalBuffer((__gm__ half *)(
                const_cast<__gm__ void*>(dist)), E_);
            outGm_f16_.SetGlobalBuffer((__gm__ half *)(
                const_cast<__gm__ void*>(out)), E_ * K_);
        } else {
            distGm_bf16_.SetGlobalBuffer((__gm__ bfloat16_t *)(
                const_cast<__gm__ void*>(dist)), E_);
            outGm_bf16_.SetGlobalBuffer((__gm__ bfloat16_t *)(
                const_cast<__gm__ void*>(out)), E_ * K_);
        }
    }

    // ─────────────────────────────────────────────
    // Compute: 核心计算（全 fp32）
    //
    // 数学公式（B轴 §计算公式，golden.py 语义）：
    //   x   = clamp(d / cutoff, max=1.0)
    //   env = 0.5 * (cos(pi * x) + 1) * (d < cutoff)
    //
    //   bessel:  base = sqrt(2/cutoff) * sin(cf * d) / (d + 1e-8)
    //   gaussian: base = exp(-gamma * (d - cf)^2)
    //
    //   out[e,k] = base[e,k] * env[e]
    //
    // Ascend C 向量指令映射：
    //   - Muls: 标量×向量乘法（d/cutoff, pi*x, cf*d, gamma*diff 等）
    //   - Min: 逐元素取小（clamp max=1.0）
    //   - Cos/Sin/Exp: 向量超越函数
    //   - Adds: 向量+标量加法
    //   - Subs: 向量-向量/标量减法
    //   - Divs: 向量÷向量除法
    //   - Cmp: 向量比较（d < cutoff → mask）
    //   - Sel: 按 mask 选择（env *= mask）
    //   - Sqrt: 向量开方
    //   - Cast: 类型转换（fp32→fp16/bf16，CopyOut 中使用）
    //
    // [待编译实证] 以上向量指令在 CANN 9.0.0 中的精确签名
    // 参考竞赛代码中 GroupNorm/QuantBatchMatMul 的用法
    // ─────────────────────────────────────────────
    __aicore__ inline void LoadCentersOnce()
    {
        LocalTensor<float> centersLocal = centersBuf_.Get<float>();
        const uint32_t count = static_cast<uint32_t>(K_);
        DataCopyExtParams params = {
            static_cast<uint16_t>(1), static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0
        };
        DataCopyPadExtParams<float> padParams = {false, 0, 0, 0.0f};
        DataCopyPad(centersLocal, centersGm_[0], params, padParams);
        SetFlag<HardEvent::MTE2_V>(evMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    }

    __aicore__ inline void CopyIn(uint64_t row, uint32_t rows)
    {
        LocalTensor<float> distBuf = distQueue_.AllocTensor<float>();
        const uint64_t offset = row;  // dist 1D，偏移 = 行号
        if constexpr (DTYPE == 0) {
            // fp32: 直接搬入 distBuf，MTE2 完成后即可 V/S 读
            DataCopyExtParams params = {
                static_cast<uint16_t>(1), static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0
            };
            DataCopyPadExtParams<float> pad = {false, 0, 0, 0.0f};
            DataCopyPad(distBuf, distGm_f32_[offset], params, pad);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
        } else if constexpr (DTYPE == 1) {
            // fp16 → fp32: rawBuf_ half 视图承接，Cast 到 distBuf
            LocalTensor<half> rawH = rawBuf_.Get<half>();
            DataCopyExtParams params = {
                static_cast<uint16_t>(1), static_cast<uint32_t>(rows * sizeof(uint16_t)), 0, 0, 0
            };
            DataCopyPadExtParams<half> pad = {false, 0, 0, 0};
            DataCopyPad(rawH, distGm_f16_[offset], params, pad);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
            Cast(distBuf, rawH, RoundMode::CAST_NONE, rows);
            PipeBarrier<PIPE_V>();
        } else {
            // bf16 → fp32: rawBuf_ bfloat16_t 视图承接，Cast 到 distBuf
            LocalTensor<bfloat16_t> rawB = rawBuf_.Get<bfloat16_t>();
            DataCopyExtParams params = {
                static_cast<uint16_t>(1), static_cast<uint32_t>(rows * sizeof(uint16_t)), 0, 0, 0
            };
            DataCopyPadExtParams<bfloat16_t> pad = {false, 0, 0, 0};
            DataCopyPad(rawB, distGm_bf16_[offset], params, pad);
            SetFlag<HardEvent::MTE2_V>(evMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evMte2V_);
            Cast(distBuf, rawB, RoundMode::CAST_NONE, rows);
            PipeBarrier<PIPE_V>();
        }
        distQueue_.EnQue(distBuf);
    }

    __aicore__ inline void Compute(uint32_t rows)
    {
        LocalTensor<float> distBuf = distQueue_.DeQue<float>();
        LocalTensor<float> envBuf  = envBuf_.Get<float>();
        LocalTensor<float> outBuf  = outQueue_.AllocTensor<float>();
        LocalTensor<float> centersLocal = centersBuf_.Get<float>();

        // 等待 dist 搬入完成
        PipeBarrier<PIPE_MTE2>();

        const uint32_t K = static_cast<uint32_t>(K_);
        const float inv_cutoff = 1.0f / cutoff_;

        // ── env 向量链（编译实证 2026-12-18：AIV 无标量 sinf/cosf/expf，全向量指令）──
        // x = min(d/cutoff, 1); env = (cos(pi*x)+1)/2
        // 偏差注记：d>=cutoff 时 x=1 → env≈0（Cos 多项式在 π 处残差 ~1e-7，
        // fp16/bf16 输出舍入为 0；fp32 输出残留 ~1e-7，数值容差内）
        LocalTensor<float> xBuf = xBuf_.Get<float>();
        LocalTensor<float> scratch = scratchBuf_.Get<float>();

        Muls(xBuf, distBuf, inv_cutoff, rows);      // x = d/cutoff
        Mins(xBuf, xBuf, 1.0f, rows);               // clamp max=1（原地）
        Muls(xBuf, xBuf, rbf_common::kRbfPi, rows); // x *= pi
        Cos(envBuf, xBuf, rows);                    // src/dst 不重叠
        Adds(envBuf, envBuf, 1.0f, rows);
        Muls(envBuf, envBuf, rbf_common::kRbfHalf, rows);

        // ── 逐行 base 向量链（每行 K 元素，行连续写 outBuf）──
        // bessel:   out = coeff_bessel * sin(cf*d)/(d+eps) * env
        // gaussian: out = exp(-gamma*(d-cf)^2) * env
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evVS_);
        WaitFlag<HardEvent::V_S>(evVS_);
        for (uint32_t e = 0; e < rows; ++e) {
            const float d = distBuf.GetValue(e);
            const float env = envBuf.GetValue(e);
            LocalTensor<float> outRow = outBuf[e * K];  // 行切片（operator[] 子视图）

            if constexpr (MODE == 0) {
                // scratch = cf*d → Sin 写 outRow → 标量因子合并 coeff/(d+eps)*env
                const float scale = coeffBessel_ / (d + rbf_common::kRbfEps) * env;
                Muls(scratch, centersLocal, d, K);
                Sin(outRow, scratch, K);
                Muls(outRow, outRow, scale, K);
            } else {
                // diff=d-cf → 平方 → *-gamma → Exp → *env
                Muls(outRow, centersLocal, -1.0f, K);
                Adds(outRow, outRow, d, K);
                Mul(outRow, outRow, outRow, K);  // 原地平方
                Muls(outRow, outRow, -gamma_, K);
                Exp(scratch, outRow, K);  // src/dst 不重叠
                Muls(outRow, scratch, env, K);
            }
        }

        // 释放 dist buffer（centersBuf_/envBuf_ 为 TBuf 静态分配，无需 FreeTensor）
        distQueue_.FreeTensor(distBuf);
        SetFlag<HardEvent::V_MTE3>(evVMte3_);

        // 等待计算完成
        PipeBarrier<PIPE_ALL>();
        outQueue_.EnQue(outBuf);
    }

    // ─────────────────────────────────────────────
    // CopyOut: 写出输出，fp32 → fp16/bf16 舍回
    //
    // 来源：[REF-BSC] L161-172 (Flush — DataCopyPad + event sync)
    // 适配：
    //   - fp32: 直接 DataCopy 到 GM
    //   - fp16: Cast(out_f32, RoundMode::CAST_RINT) → DataCopy
    //     CAST_RINT 来源：kernel_operator.h RoundMode 枚举
    //     竞赛实证：[REF-GN] L174, [REF-CDGR] L447/466/482 等
    //   - bf16: Cast(out_f32, RoundMode::CAST_NONE) → DataCopy
    //     [待编译实证] bf16 是否需要 CAST_RINT 或 CAST_NONE
    //
    // 非对齐尾块：
    //   - 输出行宽 = K * sizeof(T)，K 不保证 32B 对齐
    //   - DataCopyPad 处理非对齐尾部
    //   - 来源：[REF-BIN] L88-89, [REF-BSC] L120-121
    //
    // 写主导流水：
    //   - Store 优先，尽早释放写出缓冲
    //   - double buffer 使本 tile CopyOut 与下一 tile CopyIn 重叠
    //   - 来源：B轴 §3.2.2 "Store 优先流水"
    // ─────────────────────────────────────────────
    __aicore__ inline void CopyOut(uint64_t row, uint32_t rows)
    {
        LocalTensor<float> outBuf = outQueue_.DeQue<float>();
        WaitFlag<HardEvent::V_MTE3>(evVMte3_);
        const uint32_t K = static_cast<uint32_t>(K_);
        const uint64_t outOffset = row * K;

        // 写出总字节 = rows * K * sizeof(output_dtype)
        const uint32_t outBytesPerRow = K * GetDtypeBytes();
        const uint32_t totalBytes = rows * outBytesPerRow;

        if constexpr (DTYPE == 0) {
            // fp32: 直接写出（编译实证：UB→GM 方向 DataCopyPad 仅 3 参重载）
            DataCopyExtParams params = {
                static_cast<uint16_t>(rows),
                outBytesPerRow, 0, 0, 0
            };
            DataCopyPad(outGm_f32_[outOffset], outBuf, params);
        } else if constexpr (DTYPE == 1) {
            // fp16: fp32 → fp16 CAST_RINT（RNE，对齐 golden PyTorch 舍入）
            LocalTensor<half> castBuf = castOutBuf_.Get<half>();
            Cast(castBuf, outBuf, RoundMode::CAST_RINT, rows * K);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams params = {
                static_cast<uint16_t>(rows),
                outBytesPerRow, 0, 0, 0
            };
            DataCopyPad(outGm_f16_[outOffset], castBuf, params);
        } else {
            // bf16: fp32 → bf16 CAST_RINT（末端单次舍回）
            LocalTensor<bfloat16_t> castBuf = castOutBuf_.Get<bfloat16_t>();
            Cast(castBuf, outBuf, RoundMode::CAST_RINT, rows * K);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams params = {
                static_cast<uint16_t>(rows),
                outBytesPerRow, 0, 0, 0
            };
            DataCopyPad(outGm_bf16_[outOffset], castBuf, params);
        }

        // 等待写出完成，释放 buffer
        SetFlag<HardEvent::MTE3_S>(evMte3S_);
        WaitFlag<HardEvent::MTE3_S>(evMte3S_);
        outQueue_.FreeTensor(outBuf);
    }

    // ─────────────────────────────────────────────
    // 辅助函数
    // ─────────────────────────────────────────────

    __aicore__ inline uint32_t GetDtypeBytes() const {
        if constexpr (DTYPE == 0) return 4;
        else return 2;  // fp16 / bf16
    }

    __aicore__ inline uint32_t Align(uint32_t bytes) const {
        return (bytes + RBF_BYTE_ALIGN - 1) / RBF_BYTE_ALIGN * RBF_BYTE_ALIGN;
    }

    // ─────────────────────────────────────────────
    // 成员变量
    // ─────────────────────────────────────────────

    TPipe* pipe_ = nullptr;

    // ── UB buffer ──
    // 来源：[REF-BSC] L175-177
    TQue<TPosition::VECIN, RBF_BUFFER_NUM>   distQueue_;     // dist 输入（double buffer）
    TBuf<TPosition::VECCALC>                  centersBuf_;    // centers 常驻
    TBuf<TPosition::VECCALC>                  envBuf_;        // envelope 中间量
    TQue<TPosition::VECOUT, RBF_BUFFER_NUM>   outQueue_;      // 输出（double buffer）

    // ── GlobalTensor（按 DTYPE 选择）──
    // [待编译实证] 以下条件编译是否在 AIV kernel 中合法
    GlobalTensor<float>    centersGm_;
    GlobalTensor<float>    distGm_f32_;
    GlobalTensor<float>    outGm_f32_;
    GlobalTensor<half>     distGm_f16_;
    GlobalTensor<half>     outGm_f16_;
    GlobalTensor<bfloat16_t> distGm_bf16_;
    GlobalTensor<bfloat16_t> outGm_bf16_;

    // ── 向量化计算辅助 buffer（编译实证 2026-12-18）──
    TBuf<TPosition::VECCALC> xBuf_;        // clamp 中间（E_chunk fp32）
    TBuf<TPosition::VECCALC> scratchBuf_;  // sin 输入 / exp 输出
    TBuf<TPosition::VECCALC> rawBuf_;      // fp16/bf16 搬入原始数据
    TBuf<TPosition::VECCALC> castOutBuf_;  // fp16/bf16 写出转换
    // ── 事件 ──
    event_t evMte2V_ = static_cast<event_t>(0);
    event_t evVS_ = static_cast<event_t>(0);
    event_t evVMte3_ = static_cast<event_t>(0);
    event_t evMte3S_ = static_cast<event_t>(0);

    // ── Tiling 参数 ──
    uint64_t E_          = 0;
    uint64_t K_          = 0;
    uint64_t tileStartE_ = 0;
    uint64_t tileEndE_   = 0;
    uint64_t E_chunk_    = 0;
    uint64_t myRows_     = 0;
    uint32_t bufferNum_  = RBF_BUFFER_NUM;
    float    cutoff_     = 0.0f;
    float    gamma_      = 0.0f;
    float    coeffBessel_ = 0.0f;
};

}  // anonymous namespace

// ═══════════════════════════════════════════════════════════════
// Kernel 实例化（6 个 mode × dtype 组合）
//
// 来源：[REF-BSC] L204-222（模板 kernel 全局函数）
// 适配：6 个实例化对应 tilingkey 的全部 (mode, dtype) 组合
// ═══════════════════════════════════════════════════════════════

// 编译实证 2026-12-18：cce 前端只认具体函数为 kernel func——模板声明/模板特化
// 上的 aiv 属性均报 "needs to appear with cce kernel func"。
// 改为宏生成 6 个具名 kernel 函数，入口文件按 TILING_KEY 分发调用。
#define RBF_DEF_KERNEL(MODE, DTYPE, SUFFIX)                                     \
    __global__ __aicore__ void rbf_env_k_##SUFFIX(        \
        GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR tiling)     \
    {                                                                           \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
        REGISTER_TILING_DEFAULT(opsgnn::TilingData);                                 \
        GET_TILING_DATA_WITH_STRUCT(opsgnn::TilingData, tilingData, tiling); \
        TPipe pipe;                                                             \
        RbfEnvelopeAivKernel<MODE, DTYPE> kernel;                               \
        kernel.Init(dist, centers_or_freq, out,                                 \
            tilingData, &pipe);               \
        kernel.Process();                                                       \
    }

// 6 combinations: mode ∈ {bessel=0, gaussian=1} × dtype ∈ {fp32=0, fp16=1, bf16=2}
RBF_DEF_KERNEL(0, 0, m0_d0)  // bessel, fp32
RBF_DEF_KERNEL(0, 1, m0_d1)  // bessel, fp16
RBF_DEF_KERNEL(0, 2, m0_d2)  // bessel, bf16
RBF_DEF_KERNEL(1, 0, m1_d0)  // gaussian, fp32
RBF_DEF_KERNEL(1, 1, m1_d1)  // gaussian, fp16
RBF_DEF_KERNEL(1, 2, m1_d2)  // gaussian, bf16

#undef RBF_DEF_KERNEL


}  // namespace arch22
}  // namespace opsgnn

using opsgnn::arch22::rbf_env_k_m0_d0;
using opsgnn::arch22::rbf_env_k_m0_d1;
using opsgnn::arch22::rbf_env_k_m0_d2;
using opsgnn::arch22::rbf_env_k_m1_d0;
using opsgnn::arch22::rbf_env_k_m1_d1;
using opsgnn::arch22::rbf_env_k_m1_d2;
