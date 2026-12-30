cmake_minimum_required(VERSION 3.16)
project(causal_wam_kernels LANGUAGES CXX C)

set(SOC_VERSION "Ascend910_9392" CACHE STRING "SoC version")
set(RUN_MODE "npu" CACHE STRING "Run mode")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.1.0" CACHE PATH "CANN package path")
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type")

include(${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(causal_wam_ascendc_kernels STATIC
    kernels/fused_relu2_fwd.cpp
    kernels/fused_relu2_bwd.cpp
    kernels/fused_dual_gather_kv.cpp
    kernels/fused_csr_reduce_kv.cpp
    kernels/fused_rope_fwd.cpp
    kernels/fused_rope_bwd.cpp
    kernels/fused_channel_rmsnorm_silu.cpp
    kernels/fused_qk_rmsnorm_rope_fwd.cpp
    kernels/fused_qk_rmsnorm_rope_bwd.cpp
)

add_library(causal_wam_kernels SHARED
    csrc/kernel_launcher.cpp
)
target_include_directories(causal_wam_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)
target_link_libraries(causal_wam_kernels PRIVATE
    causal_wam_ascendc_kernels
)
