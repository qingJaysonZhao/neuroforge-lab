// 草稿—待 maintainer 审定
/**
 * rbf_envelope — arch35 (Ascend 950) kernel header.
 *
 * Reference: B-axis design document §3.2.2, §4 (hardware support: arch35 Ascend 950).
 *
 * This header declares the arch35-specific SIMT kernel entry point.
 * Architecture: Ascend 950 (arch35).
 * Verification: simulator (not real-device).
 *
 * Core computation is left as TODO stubs.
 */
#pragma once
#include "tiling.h"

typedef void* aclrtStream;
typedef int aclError;

namespace opsgnn {
namespace arch35 {

// SIMT kernel for arch35 (Ascend 950).
//
// Each SIMT thread processes one output element out[e, k].
// Grid is capped at AIV core count; threads stride over the output.
//
// TODO [§3.2.2 arch35]:
//   - Template parameters: T={float, half, bfloat16}, MODE={bessel, gaussian}
//   - Use Simt::VF_CALL for SIMT execution model
//   - Each thread: load d_e and cf_k, compute base and env in fp32, store result
//   - Single rounding at store time (fp32 -> T if needed)
//
// Kernel function signature (skeleton):
//   template <typename T, typename I, uint32_t MODE>
//   __simt_vf__ __aicore__ __launch_bounds__(THREADS_PER_BLOCK)
//   void RbfEnvelopeComputeArch35(
//       __gm__ const T* dist, __gm__ const float* centers,
//       __gm__ T* out, TilingData tiling);

// Launch function declaration (called by host):
aclError RbfEnvelopeLaunchArch35(
    void* dist_ptr,
    void* centers_ptr,
    void* out_ptr,
    const TilingData& tiling,
    aclrtStream stream);

} // namespace arch35
} // namespace opsgnn
