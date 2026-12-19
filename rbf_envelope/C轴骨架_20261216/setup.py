# 草稿—待 maintainer 审定
"""
rbf_envelope — setup.py for torch extension build.

Reference: B-axis design document §3 (implementation plan — torch-extension route).

This setup.py follows the ops-gnn knn pattern for building NPU operators
as PyTorch C++ extensions via torch.utils.cpp_extension.

Build:
    python setup.py build_ext --inplace

Install:
    pip install -e .

NOTE: Requires CANN >= 9.1.0 SDK and torch_npu >= 2.7.
"""

import os
import sys
from setuptools import setup, find_packages

# TODO [build]: import torch and torch_npu for extension building
# import torch
# from torch.utils.cpp_extension import BuildExtension, CppExtension

# ============================================================================
# Source configuration
# ============================================================================

# TODO [build]: define source files and include directories
# SOURCES = [
#     "pybind.cpp",
#     "op_host/rbf_envelope.cpp",
#     "op_kernel/rbf_envelope_kernel.cpp",
# ]
#
# # Architecture-specific sources
# # TODO [build]: detect architecture via environment variable or flag
# ARCH = os.environ.get("RBF_ARCH", "arch35")  # "arch22" or "arch35"
# if ARCH == "arch22":
#     SOURCES.append("op_kernel/arch22/rbf_envelope_arch22.cpp")
# else:
#     SOURCES.append("op_kernel/arch35/rbf_envelope_arch35.cpp")
#
# INCLUDE_DIRS = [
#     os.path.dirname(os.path.abspath(__file__)),
#     os.path.join(os.path.dirname(os.path.abspath(__file__)), "op_host"),
#     os.path.join(os.path.dirname(os.path.abspath(__file__)), "op_kernel"),
# ]
#
# # CANN SDK paths
# ASCEND_HOME = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
# INCLUDE_DIRS += [
#     os.path.join(ASCEND_HOME, "include"),
# ]
#
# LIBRARY_DIRS = [
#     os.path.join(ASCEND_HOME, "lib64"),
# ]
#
# EXTRA_COMPILE_ARGS = ["-O2", "-std=c++17"]
# EXTRA_LINK_ARGS = []
# DEFINE_MACROS = []
#
# if ARCH == "arch22":
#     DEFINE_MACROS.append(("OPSGNN_DAV_2201", "1"))

# ============================================================================
# Extension definition
# ============================================================================

# TODO [build]: uncomment when CANN SDK and torch_npu are available
# ext_modules = [
#     CppExtension(
#         name="_pybind",
#         sources=SOURCES,
#         include_dirs=INCLUDE_DIRS,
#         library_dirs=LIBRARY_DIRS,
#         libraries=["ascendcl", "runtime", "torch_npu"],
#         extra_compile_args=EXTRA_COMPILE_ARGS,
#         extra_link_args=EXTRA_LINK_ARGS,
#         define_macros=DEFINE_MACROS,
#     ),
# ]

ext_modules = []  # placeholder — skeleton state

# ============================================================================
# Package setup
# ============================================================================

setup(
    name="rbf_envelope",
    version="0.1.0-skeleton",
    description="RBF envelope fusion operator for Ascend NPU (skeleton — not yet implemented)",
    long_description=(
        "This package provides the rbf_envelope operator for SchNet/DimeNet "
        "radial basis function expansion with smooth cutoff envelope, "
        "implemented as a fused NPU operator via CANN Ascend C.\n\n"
        "STATUS: Skeleton only — core computation not yet implemented. "
        "See B-axis design document for details."
    ),
    author="ops-gnn community",
    license="Apache-2.0",
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=ext_modules,
    # TODO [build]: uncomment when extension is buildable
    # cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.8",
    install_requires=[
        # TODO [build]: add torch and torch_npu version requirements
        # "torch>=2.7",
        # "torch_npu>=2.7",
    ],
    classifiers=[
        "Development Status :: 2 - Pre-Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
