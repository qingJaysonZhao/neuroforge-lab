// 变体 E3：E2 基础 + RBF_DEF_KERNEL 同款 aiv 属性 kernel
#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"

using namespace AscendC;

namespace {
template <uint32_t MODE, uint32_t DTYPE>
class KE3 {
public:
    __aicore__ inline void Init(TPipe* pipe) {
        pipe_ = pipe;
        E_ = 1;
        if (E_ == 0) return;
        pipe_->InitBuffer(que_, 2, 1024);
    }
private:
    TPipe* pipe_ = nullptr;
    uint32_t E_ = 0;
    TQue<TPosition::VECIN, 2> que_;
};
}

__attribute__((aiv)) __global__ __aicore__ void k_e3(GM_ADDR x) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    KE3<0, 0> kernel;
    kernel.Init(&pipe);
}
