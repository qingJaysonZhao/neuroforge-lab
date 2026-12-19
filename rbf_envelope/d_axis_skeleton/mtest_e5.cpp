// 变体 E5：E4 + common.h 同款 namespace 作用域 __aicore__ inline 函数（类定义之前）
#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"

using namespace AscendC;

struct TilingData5 {
    uint64_t E;
    uint64_t K;
    uint64_t tileStartE;
    uint64_t tileEndE;
    uint64_t E_chunk;
    uint32_t bufferNum;
    float cutoff;
    float gamma;
    float coeff_bessel;
};

// === common.h 同款：namespace 作用域 __aicore__ inline ===
namespace rbf_common5 {
constexpr uint32_t BYTE_ALIGN = 32;

__aicore__ inline uint32_t AlignUp32(uint32_t bytes) {
    return (bytes + BYTE_ALIGN - 1) / BYTE_ALIGN * BYTE_ALIGN;
}

__aicore__ inline uint64_t ComputeEChunk(
    uint32_t ubBytes, uint32_t K, uint32_t bufferNum)
{
    const uint32_t fp32 = sizeof(float);
    const uint32_t resident = K * fp32 + 2048;
    if (ubBytes <= resident) return 1;
    const uint32_t perRowPerBuf = (K + 2) * fp32;
    const uint32_t denom = bufferNum * perRowPerBuf;
    if (denom == 0) return 1;
    uint64_t chunk = (ubBytes - resident) / denom;
    return chunk >= 1 ? chunk : 1;
}
}

namespace {
constexpr uint32_t RBF_BUFFER_NUM5 = 2;

template <uint32_t MODE, uint32_t DTYPE>
class K5 {
public:
    __aicore__ inline void Init(
        __gm__ const void* dist,
        __gm__ const float* centers,
        __gm__ void* out,
        const TilingData5& tiling,
        TPipe* pipe)
    {
        pipe_ = pipe;

        E_ = tiling.E;
        K_ = tiling.K;
        tileStartE_ = tiling.tileStartE;
        tileEndE_ = tiling.tileEndE;
        E_chunk_ = tiling.E_chunk;
        bufferNum_ = tiling.bufferNum >= 2 ? tiling.bufferNum : RBF_BUFFER_NUM5;
        cutoff_ = tiling.cutoff;
        gamma_ = tiling.gamma;
        coeffBessel_ = tiling.coeff_bessel;

        myRows_ = tileEndE_ > tileStartE_ ? tileEndE_ - tileStartE_ : 0;
        if (myRows_ == 0) return;

        const uint32_t distBufBytes = static_cast<uint32_t>(E_chunk_) * sizeof(float);
        const uint32_t distAligned = rbf_common5::AlignUp32(distBufBytes);
        pipe_->InitBuffer(distQueue_, bufferNum_, distAligned);
        pipe_->InitBuffer(centersBuf_, static_cast<uint32_t>(K_) * sizeof(float));
        pipe_->InitBuffer(xBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(float));

        if constexpr (DTYPE != 0) {
            pipe_->InitBuffer(rawBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(uint16_t));
        }

        evMte2S_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
        (void)dist; (void)centers; (void)out;
    }

private:
    TPipe* pipe_ = nullptr;

    TQue<TPosition::VECIN, RBF_BUFFER_NUM5> distQueue_;
    TBuf<TPosition::VECCALC> centersBuf_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> rawBuf_;

    event_t evMte2S_ = static_cast<event_t>(0);

    uint64_t E_ = 0;
    uint64_t K_ = 0;
    uint64_t tileStartE_ = 0;
    uint64_t tileEndE_ = 0;
    uint64_t E_chunk_ = 0;
    uint64_t myRows_ = 0;
    uint32_t bufferNum_ = RBF_BUFFER_NUM5;
    float cutoff_ = 0.0f;
    float gamma_ = 0.0f;
    float coeffBessel_ = 0.0f;
};
}

__attribute__((aiv)) __global__ __aicore__ void k5(
    GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    K5<0, 0> kernel;
    kernel.Init(dist, centers_or_freq, out,
        *reinterpret_cast<const TilingData5*>(tiling), &pipe);
}
