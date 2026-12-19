// 草稿—待 maintainer 审定
/**
 * rbf_envelope — common utilities shared across arch22 and arch35.
 *
 * Reference: B-axis design document §3.2.2.
 *
 * This header contains shared constants, type traits, and utility functions
 * used by both arch22 (AIV vector) and arch35 (SIMT) kernel implementations.
 */
#pragma once
#include <cstdint>
#include "tiling.h"

namespace opsgnn {
namespace common {

// TODO [§3.2.2]: shared constants
constexpr float kRbfEps = 1e-8f;       // division protection for bessel d=0
constexpr float kRbfPi  = 3.14159265358979323846f;

// TODO [§3.2.2]: shared type traits
template <typename T>
struct IsHalfPrecision {
    static constexpr bool value = false;
};

// Specialisations for half and bfloat16 would be provided by CANN headers
// at compile time. Placeholder:
// template <> struct IsHalfPrecision<half>      { static constexpr bool value = true; };
// template <> struct IsHalfPrecision<bfloat16>  { static constexpr bool value = true; };

// TODO [§3.2.2]: shared inline helpers
//
// Envelope factor computation (shared between arch22 and arch35):
//   x   = clamp(d / cutoff, max=1.0)
//   env = 0.5 * (cos(pi * x) + 1) * (d < cutoff)
//
// inline __aicore__ float ComputeEnvelope(float d, float cutoff) {
//     float x = d / cutoff;
//     if (x > 1.0f) x = 1.0f;
//     // TODO: use platform cos() intrinsic
//     float cosVal = 0.0f; // placeholder for cos(pi * x)
//     float mask = (d < cutoff) ? 1.0f : 0.0f;
//     return 0.5f * (cosVal + 1.0f) * mask;
// }

} // namespace common
} // namespace opsgnn
