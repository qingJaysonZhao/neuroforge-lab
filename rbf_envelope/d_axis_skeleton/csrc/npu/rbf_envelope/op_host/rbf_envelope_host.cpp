// D轴骨架 — rbf_envelope host-side 实现
//
// 来源：C轴骨架 op_host/rbf_envelope.cpp
// 移植决策：
//   - 保留 C轴骨架的完整验证 + tiling 计算框架
//   - 补全 dist 非负校验挂点（存疑②）
//   - 新增 ubBytes 运行时查询并填入 TilingData
//   - 条件编译：OPSGNN_DAV_2201 → arch22, else → arch35
//
// 存疑② dist 非负校验方案：
//   方案 A（当前选择）：host 侧 dist.min() → CPU 检查
//     - 优点：语义最清晰，非法输入立即报错
//     - 缺点：device-to-host 同步开销
//   方案 B（可选）：kernel 侧 clamp(dist, min=0) 静默修正
//     - 优点：无同步开销
//     - 缺点：掩盖上游 bug，与 golden.py 行为不一致
//   方案 C（可选）：kernel 侧检测 + host 侧异步回传
//     - 复杂度高，不推荐首版使用
//
//   真机验证判据行（写入验证步骤）：
//     dist = torch.tensor([-0.1, 0.0, 1.0], device='npu:0')
//     try: rbf_envelope(dist, centers, 5.0)  # 应抛 RuntimeError
//     except RuntimeError as e: assert "non-negative" in str(e)

#include "rbf_envelope_host.h"
#include "rbf_envelope_tiling.h"
#include "../op_kernel/common/rbf_envelope_common.h"

#ifdef OPSGNN_DAV_2201
#include "../op_kernel/arch22/rbf_envelope_arch22.h"
#else
#include "../op_kernel/arch35/rbf_envelope_arch35.h"
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

// CANN / torch_npu headers（编译时可用）
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const kApi = "rbf_envelope";

// ═══════════════════════════════════════════════════════════════
// 输入验证
//
// 来源：C轴骨架 ValidateInputs
// 新增：dist 非负校验挂点（存疑②）
// ═══════════════════════════════════════════════════════════════

void ValidateInputs(
    const torch::Tensor& dist,
    const torch::Tensor& centers_or_freq,
    double cutoff,
    const std::string& mode)
{
    // ── dist 基础校验 ──
    TORCH_CHECK(dist.defined(), kApi, ": dist must be defined");
    TORCH_CHECK(dist.device().type() == c10::DeviceType::PrivateUse1,
                kApi, ": dist must be an NPU tensor");
    TORCH_CHECK(dist.scalar_type() == at::kFloat ||
                dist.scalar_type() == at::kHalf ||
                dist.scalar_type() == at::kBFloat16,
                kApi, ": dist must be float32, float16, or bfloat16");
    TORCH_CHECK(dist.dim() == 1, kApi, ": dist must be 1D");

    // ── centers_or_freq 基础校验 ──
    TORCH_CHECK(centers_or_freq.defined(), kApi, ": centers_or_freq must be defined");
    TORCH_CHECK(centers_or_freq.device() == dist.device(),
                kApi, ": centers_or_freq must be on same NPU device");
    TORCH_CHECK(centers_or_freq.dim() == 1,
                kApi, ": centers_or_freq must be 1D");
    TORCH_CHECK(centers_or_freq.scalar_type() == at::kFloat,
                kApi, ": centers_or_freq must be float32");

    // ── K 容量检查 ──
    TORCH_CHECK(centers_or_freq.size(0) <= static_cast<int64_t>(rbf_common::K_MAX),
                kApi, ": K must be <= ", rbf_common::K_MAX,
                ", got ", centers_or_freq.size(0));

    // ── cutoff 校验 ──
    TORCH_CHECK(cutoff > 0.0 && std::isfinite(cutoff),
                kApi, ": cutoff must be > 0 and finite, got ", cutoff);

    // ── mode 校验 ──
    TORCH_CHECK(mode == "bessel" || mode == "gaussian",
                kApi, ": mode must be 'bessel' or 'gaussian', got '", mode, "'");

    // ── dist 非负校验（存疑② 挂点）──
    // 方案 A：host 侧 min → CPU 检查
    // 注意：需要 device-to-host 同步，有性能开销
    // 生产环境可考虑方案 B/C（见文件头注释）
    //
    // [待编译实证] dist.min().item<float>() 是否阻塞 NPU stream
    //   若阻塞：可接受，因为此处在 kernel launch 前
    //   若不阻塞：需额外 sync
    //
    // TODO: 取消注释以下代码以启用 dist 非负校验
    // if (dist.numel() > 0) {
    //     const float dist_min = dist.min().item<float>();
    //     TORCH_CHECK(dist_min >= 0.0f,
    //                 kApi, ": dist must be non-negative, found min=", dist_min);
    // }
}

// ═══════════════════════════════════════════════════════════════
// 设备能力查询
//
// 来源：C轴骨架 QueryDeviceCaps
// 补全：实际调用 PlatformAscendCManager API
//
// B轴 §3.2.1："核数获取：通过平台信息接口运行时动态获取核心数量，
//              不预设编译期常量"
//              "UB内存大小获取：通过 GetCoreMemSize 函数运行时获取"
// ═══════════════════════════════════════════════════════════════

struct DeviceCaps {
    uint32_t coreNum;   // AIV 核数
    uint32_t ubBytes;   // 每核 UB 大小（bytes）
};

DeviceCaps QueryDeviceCaps() {
    DeviceCaps caps{0, 0};

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kApi, ": platform info unavailable");

    caps.coreNum = platform->GetCoreNumAiv();
    if (caps.coreNum == 0) caps.coreNum = 1;  // 保底

    // [待编译实证] GetCoreMemSize API 签名
    // 参考：platform_ascendc.h 中 CoreMemType::UB 枚举
    // 可能的签名：platform->GetCoreMemSize(CoreMemType::UB, &ubBytes)
    // 或：platform->GetCoreMemSize(CoreMemType::UB) 返回 uint64_t
    // 需在 CANN 9.0.0 编译时确认
    platform->GetCoreMemSize(
        platform_ascendc::CoreMemType::UB,
        reinterpret_cast<uint64_t&>(caps.ubBytes));

    TORCH_CHECK(caps.ubBytes > rbf_common::UB_RESERVED_BYTES,
                kApi, ": UB too small: ", caps.ubBytes, " bytes");

    return caps;
}

// ═══════════════════════════════════════════════════════════════
// Tiling 计算
//
// 来源：B轴 §3.2.1 分核策略 + 数据分块
// 来源：C轴骨架 ComputeTiling
// ═══════════════════════════════════════════════════════════════

struct TilingResult {
    uint32_t coreNum;
    uint64_t E_chunk;
    uint32_t bufferNum;
};

TilingResult ComputeTiling(
    const DeviceCaps& caps, int64_t E, int64_t K, uint32_t dtype)
{
    TilingResult result;

    // ── 分核策略（B轴 §3.2.1）──
    // "优先使用满核的原则：按输出元素总数 total = E×K 与运行时查询的核数均分"
    // "cores = min(caps.coreNum, E)  — 不超过行数"
    result.coreNum = static_cast<uint32_t>(
        std::min(static_cast<int64_t>(caps.coreNum), E));
    if (result.coreNum == 0) result.coreNum = 1;

    // ── E_chunk 计算（B轴 §3.2.1 内存优化策略）──
    // 使用 rbf_common::ComputeEChunk（arch 无关，见 common header）
    result.E_chunk = rbf_common::ComputeEChunk(
        caps.ubBytes, static_cast<uint32_t>(K), rbf_common::BUFFER_NUM_DEFAULT);

    // ── buffer 数 ──
    result.bufferNum = rbf_common::BUFFER_NUM_DEFAULT;

    // ── 若 E_chunk 算出 0，保底为 1 ──
    if (result.E_chunk == 0) result.E_chunk = 1;

    // ── 若单核行数 < E_chunk，缩小 E_chunk ──
    const uint64_t rowsPerCore = (E + result.coreNum - 1) / result.coreNum;
    if (result.E_chunk > rowsPerCore) {
        result.E_chunk = rowsPerCore;
    }

    return result;
}

// ═══════════════════════════════════════════════════════════════
// TilingData 构造（含 tilingkey 编码）
//
// B轴 §3.2.1："tilingkey 编码两维（mode/dtype）不含 arch 位"
// ═══════════════════════════════════════════════════════════════

TilingData BuildTilingData(
    int64_t E, int64_t K,
    uint32_t coreNum, uint64_t E_chunk, uint32_t bufferNum,
    uint32_t ubBytes,
    const std::string& mode, at::ScalarType dtype,
    double cutoff, double gamma,
    uint64_t tileStartE, uint64_t tileEndE)
{
    TilingData t{};
    t.E          = static_cast<uint64_t>(E);
    t.K          = static_cast<uint64_t>(K);
    t.tileStartE = tileStartE;
    t.tileEndE   = tileEndE;
    t.E_chunk    = E_chunk;
    t.coreNum    = coreNum;
    t.bufferNum  = bufferNum;
    t.ubBytes    = ubBytes;
    t.cutoff     = static_cast<float>(cutoff);
    t.gamma      = static_cast<float>(gamma);

    // tilingkey: mode × dtype 两维
    t.mode = (mode == "bessel")
        ? rbf_common::kRbfBessel
        : rbf_common::kRbfGaussian;

    switch (dtype) {
        case at::kFloat:     t.dtype = rbf_common::kRbfFloat32;  break;
        case at::kHalf:      t.dtype = rbf_common::kRbfFloat16;  break;
        case at::kBFloat16:  t.dtype = rbf_common::kRbfBFloat16; break;
        default:
            TORCH_CHECK(false, kApi, ": unsupported dtype");
    }

    return t;
}

}  // anonymous namespace

// ═══════════════════════════════════════════════════════════════
// Host 入口
//
// 来源：C轴骨架 RbfEnvelopeForward
// 移植决策：
//   - 补全 ubBytes 传入 TilingData
//   - 补全 per-core tileStartE/tileEndE 分配
//   - arch 分发通过条件编译
// ═══════════════════════════════════════════════════════════════

torch::Tensor RbfEnvelopeForward(
    torch::Tensor dist,
    torch::Tensor centers_or_freq,
    double cutoff,
    const std::string& mode,
    double gamma)
{
    // Step 1: 输入验证
    ValidateInputs(dist, centers_or_freq, cutoff, mode);

    // Step 2: contiguous 化
    auto dist_c = dist.is_contiguous() ? dist : dist.contiguous();
    auto centers_c = centers_or_freq.is_contiguous()
        ? centers_or_freq : centers_or_freq.contiguous();

    const int64_t E = dist_c.size(0);
    const int64_t K = centers_c.size(0);

    // Step 3: 空输入处理（边界语义）
    const auto output_dtype = dist_c.scalar_type();
    if (E == 0 || K == 0) {
        return torch::empty({E, K}, dist_c.options());
    }

    // Step 4: 分配输出
    auto output = torch::empty({E, K}, dist_c.options());

    // Step 5: 查询设备
    DeviceCaps caps = QueryDeviceCaps();

    // Step 6: 计算 tiling
    uint32_t dtypeCode = 0;
    switch (output_dtype) {
        case at::kFloat:    dtypeCode = 0; break;
        case at::kHalf:     dtypeCode = 1; break;
        case at::kBFloat16: dtypeCode = 2; break;
        default: break;
    }
    TilingResult tiling = ComputeTiling(caps, E, K, dtypeCode);

    // Step 7: 构造 per-core TilingData
    // B轴 §3.2.1："如果核间不能均分，需要将余出的数据块分配到前几个核上"
    //
    // 注意：当前实现使用单 TilingData（所有 core 共享同一 tiling），
    // 由 kernel 内部 GetBlockIdx 计算本核行范围。
    // 若需 per-core 独立 TilingData，需改用 CANN SetTiling 接口。
    //
    // [待编译实证] CANN tiling 传递方式：
    //   方案 A：kernel 参数直接传递 TilingData（参考 [REF-BSC]）
    //   方案 B：CANN SetTilingData / GetTilingData 接口
    const uint64_t rowsPerCore = (E + tiling.coreNum - 1) / tiling.coreNum;

    TilingData t = BuildTilingData(
        E, K, tiling.coreNum, tiling.E_chunk, tiling.bufferNum,
        caps.ubBytes, mode, output_dtype, cutoff, gamma,
        /*tileStartE=*/0,
        /*tileEndE=*/static_cast<uint64_t>(E));

    // Step 8: 获取 stream 并 launch
    const aclrtStream stream =
        c10_npu::getCurrentNPUStream(dist_c.device().index()).stream();

#ifdef OPSGNN_DAV_2201
    aclError status = arch22::RbfEnvelopeLaunchArch22(
        dist_c.data_ptr(), centers_c.data_ptr(), output.data_ptr(), t, stream);
#else
    aclError status = arch35::RbfEnvelopeLaunchArch35(
        dist_c.data_ptr(), centers_c.data_ptr(), output.data_ptr(), &t, stream);
#endif

    TORCH_CHECK(status == ACL_SUCCESS,
                kApi, ": kernel launch failed, status=", status);

    return output;
}

}  // namespace opsgnn
