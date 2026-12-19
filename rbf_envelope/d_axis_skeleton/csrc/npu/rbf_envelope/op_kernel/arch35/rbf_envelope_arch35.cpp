// D轴骨架 — rbf_envelope arch35 kernel 占位
//
// 说明：D轴聚焦 arch22 移植。arch35 后续轴次填充。
//
// 参考（后续实现时）：
//   - ops-gnn knn/op_kernel/arch35/knn_kernel.cpp — SIMT 执行模型
//   - ops-gnn coalesce/op_kernel/arch35/coalesce_kernel.h — SIMT segment reduce
//   - B轴设计文档 §3.2.2 — 每线程处理一个 out[e,k] 元素

#include "rbf_envelope_arch35.h"

namespace opsgnn {
namespace arch35 {

aclError RbfEnvelopeLaunchArch35(
    void* dist_ptr,
    void* centers_ptr,
    void* out_ptr,
    const void* tiling,
    aclrtStream stream)
{
    // TODO: 后续轴次实现 SIMT kernel
    (void)dist_ptr;
    (void)centers_ptr;
    (void)out_ptr;
    (void)tiling;
    (void)stream;
    return 0;  // placeholder
}

}  // namespace arch35
}  // namespace opsgnn
