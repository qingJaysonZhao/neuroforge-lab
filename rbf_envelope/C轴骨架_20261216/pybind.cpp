// 草稿—待 maintainer 审定
/**
 * rbf_envelope — pybind11 entry point for torch extension.
 *
 * Reference: B-axis design document §3 (implementation plan — torch-extension
 * route, pybind entry, reference knn structure from ops-gnn).
 *
 * This file registers the rbf_envelope operator with PyTorch's pybind11
 * module, following the pattern established by ops-gnn's knn operator.
 *
 * Usage from Python:
 *   import _pybind
 *   output = _pybind.rbf_envelope(dist, centers_or_freq, cutoff, mode, gamma)
 */
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "op_host/rbf_envelope.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "ops-gnn NPU operators: rbf_envelope";

    // Register rbf_envelope operator.
    //
    // Python signature:
    //   rbf_envelope(
    //       dist: torch.Tensor,           # (E,), fp32/fp16/bf16, non-negative
    //       centers_or_freq: torch.Tensor, # (K,), fp32
    //       cutoff: float,                 # > 0
    //       mode: str = "bessel",          # "bessel" or "gaussian"
    //       gamma: float = 1.0             # ignored in bessel branch
    //   ) -> torch.Tensor                  # (E, K), same dtype/device as dist
    //
    m.def("rbf_envelope",
          &opsgnn::RbfEnvelopeForward,
          "RBF envelope fusion operator for SchNet/DimeNet radial basis expansion.\n\n"
          "Computes out[e,k] = base(d_e, cf_k) * env(d_e) where:\n"
          "  env = 0.5 * (cos(pi * clamp(d/cutoff, max=1)) + 1) * (d < cutoff)\n"
          "  bessel: base = sqrt(2/cutoff) * sin(cf*d) / (d + 1e-8)\n"
          "  gaussian: base = exp(-gamma * (d - cf)^2)\n\n"
          "All internal computation in fp32; output rounded once to input dtype.\n",
          py::arg("dist"),
          py::arg("centers_or_freq"),
          py::arg("cutoff"),
          py::arg("mode") = "bessel",
          py::arg("gamma") = 1.0);
}
