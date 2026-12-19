// D轴骨架 — rbf_envelope host-side header
//
// 来源：C轴骨架 op_host/rbf_envelope.h
// 接口不变；实现见 rbf_envelope_host.cpp

#pragma once
#include <torch/extension.h>
#include <string>

namespace opsgnn {

torch::Tensor RbfEnvelopeForward(
    torch::Tensor dist,
    torch::Tensor centers_or_freq,
    double cutoff,
    const std::string& mode,
    double gamma);

}  // namespace opsgnn
