// 草稿—待 maintainer 审定
/**
 * rbf_envelope — host-side header.
 *
 * Reference: B-axis design document §3.2.1 (host-side design).
 */
#pragma once
#include <torch/extension.h>

namespace opsgnn {

// Host-side entry point for rbf_envelope operator.
//
// Parameters:
//   dist             — input distance tensor, shape (E,), dtype fp32/fp16/bf16
//   centers_or_freq  — radial basis centres/frequencies, shape (K,), dtype fp32
//   cutoff           — cutoff distance (Python float, must be > 0)
//   mode             — "bessel" or "gaussian" (std::string)
//   gamma            — gaussian width coefficient (Python float, default 1.0)
//
// Returns:
//   output tensor, shape (E, K), dtype/device same as dist
torch::Tensor RbfEnvelopeForward(
    torch::Tensor dist,
    torch::Tensor centers_or_freq,
    double cutoff,
    const std::string& mode,
    double gamma);

} // namespace opsgnn
