// 变体 E4：照抄真实 Init 骨架——TBuf/GlobalTensor/TilingData/if constexpr/4参数kernel
#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"

using namespace AscendC;

struct TilingData4 {
    uint64_t E;
    uint64_t K;
    uint64_t tileStartE;
    uint64_t tileEndE;
    uint64_t E_chunk;
    uint32_t mode;
    uint32_t dtype;
    uint32_t coreNum;
    uint32_t bufferNum;
    uint32_t ubBytes;
    float cutoff;
    float gamma;
    float coeff_bessel;
    uint32_t reserved[2];
};

namespace {
constexpr uint32_t RBF_BUFFER_NUM4 = 2;

template <uint32_t MODE, uint32_t DTYPE>
class K4 {
public:
    __aicore__ inline void Init(
        __gm__ const void* dist,
        __gm__ const float* centers,
        __gm__ void* out,
        const TilingData4& tiling,
        TPipe* pipe)
    {
        pipe_ = pipe;

        E_ = tiling.E;
        K_ = tiling.K;
        tileStartE_ = tiling.tileStartE;
        tileEndE_ = tiling.tileEndE;
        E_chunk_ = tiling.E_chunk;
        bufferNum_ = tiling.bufferNum >= 2 ? tiling.bufferNum : RBF_BUFFER_NUM4;
        cutoff_ = tiling.cutoff;
        gamma_ = tiling.gamma;
        coeffBessel_ = tiling.coeff_bessel;

        myRows_ = tileEndE_ > tileStartE_ ? tileEndE_ - tileStartE_ : 0;
        if (myRows_ == 0) return;

        centersGm_.SetGlobalBuffer(centers, K_);

        const uint32_t distBufBytes = static_cast<uint32_t>(E_chunk_) * sizeof(float);
        pipe_->InitBuffer(distQueue_, bufferNum_, distBufBytes);
        pipe_->InitBuffer(centersBuf_, static_cast<uint32_t>(K_) * sizeof(float));
        pipe_->InitBuffer(xBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(float));

        if constexpr (DTYPE != 0) {
            pipe_->InitBuffer(rawBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(uint16_t));
        }

        evMte2S_ = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
    }

private:
    TPipe* pipe_ = nullptr;

    TQue<TPosition::VECIN, RBF_BUFFER_NUM4> distQueue_;
    TBuf<TPosition::VECCALC> centersBuf_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> rawBuf_;
    GlobalTensor<float> centersGm_;

    event_t evMte2S_ = static_cast<event_t>(0);

    uint64_t E_ = 0;
    uint64_t K_ = 0;
    uint64_t tileStartE_ = 0;
    uint64_t tileEndE_ = 0;
    uint64_t E_chunk_ = 0;
    uint64_t myRows_ = 0;
    uint32_t bufferNum_ = RBF_BUFFER_NUM4;
    float cutoff_ = 0.0f;
    float gamma_ = 0.0f;
    float coeffBessel_ = 0.0f;
};
}

__attribute__((aiv)) __global__ __aicore__ void k4(
    GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    K4<0, 0> kernel;
    kernel.Init(dist, reinterpret_cast<const float*>(centers_or_freq), out,
        *reinterpret_cast<const TilingData4*>(tiling), &pipe);
}
