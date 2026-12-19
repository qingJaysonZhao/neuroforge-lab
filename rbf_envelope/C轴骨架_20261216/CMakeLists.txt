# 草稿—待 maintainer 审定
#
# rbf_envelope — CMake build configuration for torch extension.
#
# Reference: B-axis design document §3 (implementation plan).
# Build system follows the ops-gnn knn pattern: single shared library (_pybind)
# with all operator sources aggregated, using torch-extension route.
#
# NOTE: This CMakeLists.txt is a skeleton. The actual build requires:
#   - CANN >= 9.1.0 SDK (ASCEND_HOME_PATH environment variable)
#   - torch_npu >= 2.7 (for NPU device support)
#   - PyTorch >= 2.7 with C++ ABI compatible headers
#
cmake_minimum_required(VERSION 3.18)
project(rbf_envelope LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================================
# Find PyTorch and torch_npu
# ============================================================================
# TODO [build]: detect torch and torch_npu via Python
#   execute_process(COMMAND python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
#     OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
#   list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
#   find_package(Torch REQUIRED)

# TODO [build]: detect torch_npu include/lib paths
#   execute_process(COMMAND python3 -c "import torch_npu; print(torch_npu.__path__[0])"
#     OUTPUT_VARIABLE TORCH_NPU_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
#   set(TORCH_NPU_INCLUDE "${TORCH_NPU_PATH}/include")
#   set(TORCH_NPU_LIB_DIR "${TORCH_NPU_PATH}/lib")

# ============================================================================
# Find CANN SDK
# ============================================================================
# TODO [build]: detect CANN SDK
#   set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
#   set(CANN_INCLUDE "${ASCEND_HOME_PATH}/include")
#   set(CANN_LIB_DIR "${ASCEND_HOME_PATH}/lib64")

# ============================================================================
# Architecture detection
# ============================================================================
# TODO [build]: detect target architecture (arch22 vs arch35)
#   - OPSGNN_DAV_2201 macro for arch22 (A2/A3)
#   - Default to arch35 (Ascend 950) if not set
#   option(OPSGNN_DAV_2201 "Build for arch22 (A2/A3)" OFF)

# ============================================================================
# Source files
# ============================================================================
set(RBF_ENVELOPE_SOURCES
    pybind.cpp
    op_host/rbf_envelope.cpp
    op_kernel/rbf_envelope_kernel.cpp
)

# TODO [build]: add architecture-specific sources
# if(OPSGNN_DAV_2201)
#     list(APPEND RBF_ENVELOPE_SOURCES
#         op_kernel/arch22/rbf_envelope_arch22.cpp
#     )
# else()
#     list(APPEND RBF_ENVELOPE_SOURCES
#         op_kernel/arch35/rbf_envelope_arch35.cpp
#     )
# endif()

# ============================================================================
# Build shared library
# ============================================================================
# TODO [build]: uncomment when dependencies are available
# add_library(_pybind MODULE ${RBF_ENVELOPE_SOURCES})
#
# target_include_directories(_pybind PRIVATE
#     ${CMAKE_CURRENT_SOURCE_DIR}
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
#     ${TORCH_INCLUDE_DIRS}
#     ${TORCH_NPU_INCLUDE}
#     ${CANN_INCLUDE}
# )
#
# target_link_directories(_pybind PRIVATE
#     ${TORCH_NPU_LIB_DIR}
#     ${CANN_LIB_DIR}
# )
#
# target_link_libraries(_pybind PRIVATE
#     ${TORCH_LIBRARIES}
#     torch_npu
#     ascendcl
#     runtime
# )
#
# if(OPSGNN_DAV_2201)
#     target_compile_definitions(_pybind PRIVATE OPSGNN_DAV_2201)
# endif()
#
# target_compile_options(_pybind PRIVATE
#     -O2
#     -Wall
#     -Wno-unused-parameter
# )

# Placeholder: message for skeleton state
message(STATUS "rbf_envelope: skeleton CMakeLists.txt — build rules commented out pending CANN SDK")
