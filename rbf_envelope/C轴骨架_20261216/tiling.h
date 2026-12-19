// 草稿—待 maintainer 审定
/**
 * rbf_envelope — TilingData structure shared by host and kernel.
 *
 * Reference: B-axis design document §3.2.1 (tiling strategy) and §3.2.2 (kernel protocol).
 *
 * This header defines the tiling parameters passed from host to kernel via the
 * CANN tiling mechanism. All core computation is left as TODO stubs.
 */
#pragma once
#include <cstdint>

namespace opsgnn {

// Mode encoding for tilingkey dispatch (§3.2.1 tilingkey planning).
enum RbfMode : uint32_t {
    kRbfBessel   = 0,
    kRbfGaussian = 1,
};

// Dtype encoding for tilingkey dispatch (§3.2.1 tilingkey planning).
enum RbfDtype : uint32_t {
    kRbfFloat32   = 0,
    kRbfFloat16   = 1,
    kRbfBFloat16  = 2,
};

// TilingData: host→kernel parameter block.
//
// Fields encode the tiling partition described in §3.2.1 (data partitioning and
// memory optimisation) and the mode/dtype dispatch described in §3.2.1
// (tilingkey planning).
struct TilingData {
    uint64_t E;              // number of edges (input dist length)
    uint64_t K;              // number of radial basis functions (centers_or_freq length)
    uint64_t tileStartE;     // start row index for this core's tile (inclusive)
    uint64_t tileEndE;       // end row index for this core's tile (exclusive)
    uint64_t E_chunk;        // rows per tile (UB budget-derived, see §3.2.1)
    uint32_t mode;           // RbfMode: 0=bessel, 1=gaussian (§3.2.1 tilingkey)
    uint32_t dtype;          // RbfDtype: 0=fp32, 1=fp16, 2=bf16 (§3.2.1 tilingkey)
    uint32_t coreNum;        // actual number of cores used (§3.2.1 core partitioning)
    uint32_t bufferNum;      // double-buffer count (≥2) (§3.2.1 memory optimisation)
    // Scalar parameters passed by value (Python float → fp32 on host):
    float    cutoff;         // cutoff distance, must be > 0
    float    gamma;          // gaussian width coefficient (ignored in bessel branch)
    uint32_t reserved[4];    // alignment / future use
};

// Compile-time size guard: must fit CANN tiling parameter limit.
static_assert(sizeof(TilingData) <= 256, "TilingData exceeds 256-byte tiling limit");

} // namespace opsgnn
