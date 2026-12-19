// 变体 E：完整模拟真实形态——模板类+__aicore__成员+成员变量赋值+kernel内实例化
#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"

using namespace AscendC;

namespace {
template <uint32_t MODE, uint32_t DTYPE>
class KE {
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

__global__ __aicore__ void k_e0(GM_ADDR x) {
    TPipe pipe;
    KE<0, 0> kernel;
    kernel.Init(&pipe);
}
