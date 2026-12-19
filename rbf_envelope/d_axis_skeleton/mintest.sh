#!/bin/bash
# 最小复现：pipe_ undeclared 根因定位
B=/usr/local/Ascend/cann-9.0.0/bin/bisheng
T=/root/daxis_mintest
mkdir -p $T
cd $T

INC="-x cce -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../ascendc/act -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/impl/adv_api -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/impl/basic_api -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/impl/basic_api/reg_compute -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/impl/simt_api -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/impl/utils -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/include -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/include/adv_api -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/include/basic_api -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/include/utils -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../../include -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../../include/ascendc -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../tikcpp -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../tikcpp/tikcfw -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../tikcpp/tikcfw/impl -I/usr/local/Ascend/cann-9.0.0/x86_64-linux/asc/../tikcpp/tikcfw/interface --cce-aicore-arch=dav-c220-vec --cce-aicore-only -std=c++17"

# ── 变体 A：匿名 namespace + __aicore__ 成员函数（当前写法）──
cat > ta.cpp <<'EOF'
#include "kernel_operator.h"
using namespace AscendC;
namespace opsgnn { namespace arch22 { namespace {
template <uint32_t MODE, uint32_t DTYPE>
class K {
public:
    __aicore__ inline void Init(int a) { v_ = a; }
private:
    int v_ = 0;
};
}}}
EOF
echo "=== A: anon namespace + __aicore__ 成员 ==="
$B -c $INC ta.cpp -o ta.o 2>&1 | grep -m3 'error\|warning' || echo 'A: PASS'

# ── 变体 B：普通命名空间 + __aicore__ 成员 ──
cat > tb.cpp <<'EOF'
#include "kernel_operator.h"
using namespace AscendC;
namespace opsgnn { namespace arch22 {
template <uint32_t MODE, uint32_t DTYPE>
class K {
public:
    __aicore__ inline void Init(int a) { v_ = a; }
private:
    int v_ = 0;
};
}}
EOF
echo "=== B: 普通 namespace + __aicore__ 成员 ==="
$B -c $INC tb.cpp -o tb.o 2>&1 | grep -m3 'error\|warning' || echo 'B: PASS'

# ── 变体 C：匿名 namespace + 无 __aicore__ 成员 ──
cat > tc.cpp <<'EOF'
#include "kernel_operator.h"
using namespace AscendC;
namespace opsgnn { namespace arch22 { namespace {
template <uint32_t MODE, uint32_t DTYPE>
class K {
public:
    inline void Init(int a) { v_ = a; }
private:
    int v_ = 0;
};
}}}
EOF
echo "=== C: anon namespace + 无 __aicore__ ==="
$B -c $INC tc.cpp -o tc.o 2>&1 | grep -m3 'error\|warning' || echo 'C: PASS'

# ── 变体 D：__global__ __aicore__ 具名 kernel（无 aiv 属性）──
cat > td.cpp <<'EOF'
#include "kernel_operator.h"
using namespace AscendC;
namespace opsgnn { namespace arch22 { namespace {
template <uint32_t MODE, uint32_t DTYPE>
class K {
public:
    __aicore__ inline void Init(int a) { v_ = a; }
private:
    int v_ = 0;
};
}}}
__global__ __aicore__ void rbf_env_k_m0_d0(GM_ADDR dist, GM_ADDR out, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
}
EOF
echo "=== D: 具名 kernel __global__ __aicore__（无 aiv）==="
$B -c $INC td.cpp -o td.o 2>&1 | grep -m3 'error\|warning' || echo 'D: PASS'

echo '=== 测试完成 ==='
