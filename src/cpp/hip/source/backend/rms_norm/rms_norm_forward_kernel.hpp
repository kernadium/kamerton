#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

// contract: the attested fixed_binary_tree_256 reduction of this route's
// RMSNorm. Each row's squares fold into 256 lanes in ascending column order,
// then one fixed binary tree; changing the lane count changes mean_square bits
// (the 256-lane known-answer test pins them). It is the reduction's shape, not
// a value tuned for a GPU, and fits every HIP device's workgroup limit.
inline constexpr std::uint32_t device_rms_norm_workgroup_size = 256U;

/** Borrowed operands; no allocation, copy, conversion or ownership transfer. */
struct RmsNormForwardOperands final {
  DeviceMatrixView residual;
  DeviceVectorView scale;
  DeviceComputeWritePointer normalized;
  float *mean_square{};
  float *inverse_root_mean_square{};
};

struct RmsNormForwardDimensions final {
  std::uint32_t rows{};
  std::uint64_t width{};
  float epsilon{};
};

void launch_device_rms_norm_forward(RmsNormForwardOperands operands,
                                    RmsNormForwardDimensions dimensions,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream);

} // namespace kamerton::hip::backend::detail
