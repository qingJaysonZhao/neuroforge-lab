// D轴骨架 — rbf_envelope arch35 占位
//
// 说明：本文件为 arch35 (Ascend 950, arch35) kernel 占位。
// D轴任务聚焦 arch22 移植；arch35 将在后续轴次填充。
//
// 移植决策：
//   - arch35 将采用 SIMT 执行模型（参考 ops-gnn knn/op_kernel/arch35/）
//   - 与 arch22 AIV 向量模型完全不同，需要独立实现
//   - 设计文档 §3.2.2 已给出 arch35 的每线程计算模型
//   - 验证方式：模拟器验证（非真机）

#pragma once
#include <acl/acl.h>
#include <cstdint>
#include "../common/rbf_envelope_common.h"

namespace opsgnn {
namespace arch35 {

// Forward declaration — 后续轴次实现
struct TilingData;

aclError RbfEnvelopeLaunchArch35(
    void* dist_ptr,
    void* centers_ptr,
    void* out_ptr,
    const void* tiling,   // TilingData* — 避免循环依赖
    aclrtStream stream);

}  // namespace arch35
}  // namespace opsgnn
