// 草稿—待 maintainer 审定
/**
 * rbf_envelope — kernel header.
 *
 * Reference: B-axis design document §3.2.2 (kernel-side design).
 *
 * Declares the kernel entry point called by host. Core computation is left
 * as TODO stubs per §3.2.2 Init/CopyIn/Compute/CopyOut stages.
 */
#pragma once
#include <cstdint>

// Forward-declare aclrtStream; actual type comes from CANN runtime headers.
typedef void* aclrtStream;
typedef int aclError;

namespace opsgnn {

// Forward declaration of TilingData (defined in tiling.h, included by kernel .cpp).
struct TilingData;

// Kernel entry point: launches the rbf_envelope computation on NPU.
//
// Parameters:
//   dist_ptr   — GM pointer to input dist tensor (E elements, fp32/fp16/bf16)
//   centers_ptr — GM pointer to centers_or_freq tensor (K elements, fp32)
//   out_ptr    — GM pointer to output tensor (E*K elements, same dtype as dist)
//   tiling     — TilingData struct with partition parameters
//   stream     — NPU stream handle
//
// Reference: §3.2.2 Init/CopyIn/Compute/CopyOut.
aclError RbfEnvelopeLaunch(
    void* dist_ptr,
    void* centers_ptr,
    void* out_ptr,
    const TilingData& tiling,
    aclrtStream stream);

} // namespace opsgnn
