// 草稿—待 maintainer 审定
/**
 * rbf_envelope — host-side implementation.
 *
 * Reference: B-axis design document §3.2.1 (host-side design: core partitioning,
 * data partitioning & memory optimisation, tilingkey planning).
 *
 * Responsibilities:
 *   1. Input validation (dist non-negative, cutoff > 0, K == len(centers))
 *   2. Tiling computation (core partitioning, E_chunk, buffer sizing)
 *   3. TilingData construction and kernel dispatch
 */
#include "rbf_envelope.h"
#include "tiling.h"

#ifdef OPSGNN_DAV_2201
#include "op_kernel/arch22/rbf_envelope_arch22.h"
#else
#include "op_kernel/arch35/rbf_envelope_arch35.h"
#endif

#include <algorithm>
#include <stdexcept>
#include <string>

// NOTE: The following CANN / torch_npu headers are required at compile time
// but are not available in this skeleton environment:
// #include "tiling/platform/platform_ascendc.h"      // PlatformAscendCManager
// #include "torch_npu/csrc/core/npu/NPUStream.h"    // getCurrentNPUStream
// #include <c10/core/DeviceGuard.h>                  // DeviceGuard
// #include <ATen/Functions.h>                        // torch::empty, etc.

namespace opsgnn {
namespace {

const char* const kApi = "rbf_envelope";

// ============================================================================
// Input validation (§3.2.1 data detection)
// ============================================================================

void ValidateInputs(
    const torch::Tensor& dist,
    const torch::Tensor& centers_or_freq,
    double cutoff,
    const std::string& mode)
{
    // dist must be defined and on NPU
    TORCH_CHECK(dist.defined(), kApi, ": dist must be defined");
    TORCH_CHECK(dist.device().type() == c10::DeviceType::PrivateUse1,
                kApi, ": dist must be an NPU tensor");

    // dist dtype must be fp32, fp16, or bf16
    TORCH_CHECK(dist.scalar_type() == at::kFloat ||
                dist.scalar_type() == at::kHalf ||
                dist.scalar_type() == at::kBFloat16,
                kApi, ": dist must be float32, float16, or bfloat16");

    // dist must be 1D
    TORCH_CHECK(dist.dim() == 1, kApi, ": dist must be 1D, got shape ", dist.sizes());

    // centers_or_freq must be defined and on same NPU
    TORCH_CHECK(centers_or_freq.defined(), kApi, ": centers_or_freq must be defined");
    TORCH_CHECK(centers_or_freq.device() == dist.device(),
                kApi, ": centers_or_freq must be on same NPU device as dist");

    // centers_or_freq must be 1D
    TORCH_CHECK(centers_or_freq.dim() == 1, kApi,
                ": centers_or_freq must be 1D, got shape ", centers_or_freq.sizes());

    // centers_or_freq dtype: fp32 (per pre-resolution)
    TORCH_CHECK(centers_or_freq.scalar_type() == at::kFloat,
                kApi, ": centers_or_freq must be float32");

    // cutoff must be > 0
    TORCH_CHECK(cutoff > 0.0, kApi, ": cutoff must be > 0, got ", cutoff);

    // mode must be "bessel" or "gaussian"
    TORCH_CHECK(mode == "bessel" || mode == "gaussian",
                kApi, ": mode must be 'bessel' or 'gaussian', got '", mode, "'");

    // TODO [§3.2.1 data detection]: dist non-negative check
    //   - Transfer dist.min() to CPU and verify >= 0
    //   - This requires a device-to-host sync; document cost
    //   TORCH_CHECK(dist_min >= 0, kApi, ": dist must be non-negative");
}

// ============================================================================
// Device capability query (§3.2.1 core partitioning)
// ============================================================================

struct DeviceCaps {
    uint32_t coreNum;    // number of available AIV cores
    uint64_t ubBytes;    // UB memory size per core (bytes)
};

DeviceCaps QueryDeviceCaps() {
    // TODO [§3.2.1 core partitioning]:
    //   - Get platform info via PlatformAscendCManager::GetInstance()
    //   - Query core count: platform->GetCoreNumAiv()
    //   - Query UB size: platform->GetCoreMemSize(CoreMemType::UB, ubBytes)
    //   - TORCH_CHECK platform != nullptr
    //   - TORCH_CHECK coreNum >= 1
    //   - TORCH_CHECK ubBytes > reserveBytes

    // Placeholder: actual implementation requires CANN runtime
    DeviceCaps caps{0, 0};

    // TODO [runtime]: uncomment when CANN headers available
    // auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    // TORCH_CHECK(platform != nullptr, kApi, ": platform information unavailable");
    // caps.coreNum = std::max<uint32_t>(1, platform->GetCoreNumAiv());
    // platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, caps.ubBytes);

    return caps;
}

// ============================================================================
// Tiling computation (§3.2.1 data partitioning & memory optimisation)
// ============================================================================

struct TilingResult {
    uint32_t coreNum;
    uint64_t E_chunk;      // rows per tile per core
    uint32_t bufferNum;    // double-buffer count
};

TilingResult ComputeTiling(const DeviceCaps& caps, int64_t E, int64_t K, at::ScalarType dtype) {
    // TODO [§3.2.1 data partitioning and memory optimisation]:
    //
    // UB budget calculation (all sizes in bytes, runtime-dependent):
    //   itemBytes = (dtype == fp32) ? 4 : 2
    //   reserveBytes = 8 * 1024  (scalar/event bookkeeping, conservative)
    //
    //   Per-tile buffers (double-buffered, BUFFER_NUM copies):
    //     dist_buf:   BUFFER_NUM * E_chunk * sizeof(fp32)     // dist segment in fp32
    //     env_buf:    BUFFER_NUM * E_chunk * sizeof(fp32)     // envelope factor (reusable)
    //     out_buf:    BUFFER_NUM * E_chunk * K * sizeof(fp32) // compute output in fp32
    //   Resident buffers (loaded once):
    //     centers_buf: K * sizeof(fp32)                        // K <= 64, always fits
    //
    //   Total UB per tile:
    //     bufferNum * E_chunk * (sizeof(fp32) + sizeof(fp32) + K * sizeof(fp32))
    //     + K * sizeof(fp32)
    //     + reserveBytes
    //     <= ubBytes
    //
    //   Solve for E_chunk:
    //     E_chunk = (ubBytes - reserveBytes - K * sizeof(fp32))
    //             / (bufferNum * (2 + K) * sizeof(fp32))
    //
    //   Clamp E_chunk >= 1 (at least one row per tile).
    //
    // Core partitioning (§3.2.1):
    //   - total = E * K
    //   - cores = min(caps.coreNum, E)  // don't over-subscribe
    //   - If E <= cores, each core gets 1 row (or 0 if E=0)
    //   - If E > cores, distribute rows evenly; remainder to first cores
    //   - total == 0 (E=0 or K=0): skip kernel launch, return empty tensor

    TilingResult result{0, 0, 2}; // bufferNum default = 2 (double buffer)

    // TODO [runtime]: implement actual tiling computation
    // result.coreNum = ...;
    // result.E_chunk = ...;

    (void)caps;
    (void)E;
    (void)K;
    (void)dtype;

    return result;
}

// ============================================================================
// TilingData construction (§3.2.1 tilingkey planning)
// ============================================================================

TilingData BuildTilingData(
    int64_t E, int64_t K,
    uint32_t coreNum, uint64_t E_chunk, uint32_t bufferNum,
    const std::string& mode, at::ScalarType dtype,
    double cutoff, double gamma,
    uint64_t tileStartE, uint64_t tileEndE)
{
    TilingData t{};
    t.E = static_cast<uint64_t>(E);
    t.K = static_cast<uint64_t>(K);
    t.tileStartE = tileStartE;
    t.tileEndE = tileEndE;
    t.E_chunk = E_chunk;
    t.coreNum = coreNum;
    t.bufferNum = bufferNum;
    t.cutoff = static_cast<float>(cutoff);
    t.gamma = static_cast<float>(gamma);

    // TODO [§3.2.1 tilingkey planning]: encode mode
    t.mode = (mode == "bessel") ? kRbfBessel : kRbfGaussian;

    // TODO [§3.2.1 tilingkey planning]: encode dtype
    switch (dtype) {
        case at::kFloat:     t.dtype = kRbfFloat32;  break;
        case at::kHalf:      t.dtype = kRbfFloat16;  break;
        case at::kBFloat16:  t.dtype = kRbfBFloat16; break;
        default: break; // should not reach here after validation
    }

    return t;
}

} // anonymous namespace

// ============================================================================
// Host entry point
// ============================================================================

torch::Tensor RbfEnvelopeForward(
    torch::Tensor dist,
    torch::Tensor centers_or_freq,
    double cutoff,
    const std::string& mode,
    double gamma)
{
    // Step 1: Input validation (§3.2.1 data detection)
    ValidateInputs(dist, centers_or_freq, cutoff, mode);

    // Step 2: Ensure contiguous (§3.2.1 — non-contiguous auto .contiguous())
    auto dist_c = dist.is_contiguous() ? dist : dist.contiguous();
    auto centers_c = centers_or_freq.is_contiguous() ? centers_or_freq : centers_or_freq.contiguous();

    const int64_t E = dist_c.size(0);
    const int64_t K = centers_c.size(0);

    // Step 3: Handle empty input (§3.2.1 — E=0 or K=0 returns empty tensor)
    const auto output_dtype = dist_c.scalar_type();
    if (E == 0 || K == 0) {
        return torch::empty({E, K}, dist_c.options());
    }

    // Step 4: Allocate output tensor (E, K), same dtype and device as dist
    auto output = torch::empty({E, K}, dist_c.options());

    // Step 5: Query device capabilities (§3.2.1 core partitioning)
    DeviceCaps caps = QueryDeviceCaps();
    TORCH_CHECK(caps.coreNum >= 1, kApi, ": invalid core count");

    // Step 6: Compute tiling (§3.2.1 data partitioning & memory optimisation)
    TilingResult tiling = ComputeTiling(caps, E, K, output_dtype);
    TORCH_CHECK(tiling.coreNum >= 1, kApi, ": tiling produced zero cores");

    // Step 7: Build TilingData and launch kernel
    //   Each core gets a contiguous range of rows [tileStartE, tileEndE).
    //   For simplicity in this skeleton, we build one TilingData per core
    //   and pass via the CANN tiling mechanism.
    //
    // TODO [§3.2.1]: implement per-core TilingData distribution
    //   - Distribute E rows across tiling.coreNum cores
    //   - Remainder rows go to first cores (per §3.2.1)
    //   - Build TilingData for each core with tileStartE/tileEndE
    //   - Pass to kernel via CANN tiling API (SetTiling / kernel parameter)

    // TODO [§3.2.1 tilingkey planning]:
    //   - Encode mode and dtype into tilingkey
    //   - Kernel selects computation path based on tilingkey

    // Placeholder: build a single TilingData for all cores (simplified)
    TilingData t = BuildTilingData(
        E, K, tiling.coreNum, tiling.E_chunk, tiling.bufferNum,
        mode, output_dtype, cutoff, gamma,
        /*tileStartE=*/0, /*tileEndE=*/static_cast<uint64_t>(E));

    // Step 8: Get current NPU stream and launch kernel
    // TODO [runtime]: uncomment when CANN/torch_npu headers available
    // const aclrtStream stream = c10_npu::getCurrentNPUStream(dist_c.device().index()).stream();

    aclrtStream stream = nullptr; // placeholder

#ifdef OPSGNN_DAV_2201
    // TODO [§3.2.1]: arch22 launch
    auto status = arch22::RbfEnvelopeLaunchArch22(
        dist_c.data_ptr(), centers_c.data_ptr(), output.data_ptr(), t, stream);
#else
    // TODO [§3.2.1]: arch35 launch (Ascend 950 simulator)
    auto status = arch35::RbfEnvelopeLaunchArch35(
        dist_c.data_ptr(), centers_c.data_ptr(), output.data_ptr(), t, stream);
#endif

    // TODO [runtime]: TORCH_CHECK(status == ACL_SUCCESS, kApi, ": kernel launch failed, status ", status);
    (void)stream;

    return output;
}

} // namespace opsgnn
