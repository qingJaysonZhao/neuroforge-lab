// 草稿—待 maintainer 审定
/**
 * rbf_envelope — arch22 (A2/A3) kernel header.
 *
 * Reference: B-axis design document §3.2.2, §4 (hardware support: arch22 A2/A3).
 *
 * This header declares the arch22-specific AIV vector kernel entry point.
 * Architecture: Ascend 220 (A2 series) / Ascend 230 (A3 series).
 * Verification: real-device (not simulator).
 *
 * Core computation is left as TODO stubs.
 */
#pragma once
#include "tiling.h"

typedef void* aclrtStream;
typedef int aclError;

namespace opsgnn {
namespace arch22 {

// AIV vector kernel for arch22 (A2/A3).
//
// Each AIV core processes a contiguous tile of output rows [tileStartE, tileEndE).
// Within a tile, the kernel:
//   1. Loads dist segment and broadcasts across K columns
//   2. Computes envelope and radial basis in fp32
//   3. Writes output with single rounding to target dtype
//
// TODO [§3.2.2 arch22]:
//   - Template parameters: T={float, half, bfloat16}, MODE={bessel, gaussian}
//   - Use AscendC::TPipe with double-buffer
//   - Vector instructions: Muls, Adds, Sin, Cos, Exp, Cmp, Select, Cast
//   - UB buffer layout: dist_buf (E_chunk fp32) + centers_buf (K fp32, resident)
//     + env_buf (E_chunk fp32) + out_buf (E_chunk * K fp32)
//
// Kernel function signature (skeleton):
//   template <typename T, uint32_t MODE>
//   __global__ __aicore__ void RbfEnvelopeKernelArch22(
//       GM_ADDR dist, GM_ADDR centers, GM_ADDR out, TilingData tiling);

// Launch function declaration (called by host):
aclError RbfEnvelopeLaunchArch22(
    void* dist_ptr,
    void* centers_ptr,
    void* out_ptr,
    const TilingData& tiling,
    aclrtStream stream);

} // namespace arch22
} // namespace opsgnn
