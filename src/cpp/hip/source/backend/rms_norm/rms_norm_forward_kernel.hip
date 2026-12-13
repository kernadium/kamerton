#include "rms_norm_forward_kernel.hpp"

#include <cmath>
#include <cstdint>

#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

__global__ void
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One RMS workgroup keeps ascending lane folds and fixed tree barriers adjacent to finite checks and stores; owner=CPP HIP
device_rms_norm_forward_kernel(RmsNormForwardOperands operands,
                               RmsNormForwardDimensions dimensions,
                               std::uint32_t *nonfinite_status) {
  const auto &residual = operands.residual;
  const auto &scale = operands.scale;
  const auto width = dimensions.width;
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  __shared__ float shared_values[device_rms_norm_workgroup_size];
  __shared__ float shared_inverse_root_mean_square;

  const std::uint64_t row = blockIdx.x;
  // inverse = 1 / sqrt(mean(residual^2) + epsilon);
  // normalized = (residual * inverse) * scale. Lane folds and tree are fixed.
  float partial_square_sum = 0.0F;
  for (std::uint64_t column = threadIdx.x; column < width;
       column += device_rms_norm_workgroup_size) {
    const std::uint64_t storage_index = residual.offset +
                                        (row * residual.row_stride) +
                                        (column * residual.column_stride);
    const float value = residual.values[storage_index];
    record_nonfinite(value,
                     status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                     nonfinite_status);
    const float square = value * value;
    record_nonfinite(
        square, status_mask(NonFiniteDeviceStatusBit::rms_square_nonfinite),
        nonfinite_status);
    partial_square_sum = partial_square_sum + square;
    record_nonfinite(partial_square_sum,
                     status_mask(NonFiniteDeviceStatusBit::rms_sum_nonfinite),
                     nonfinite_status);
  }

  const float square_sum = fixed_workgroup_sum<device_rms_norm_workgroup_size>(
      partial_square_sum, &shared_values[0U],
      status_mask(NonFiniteDeviceStatusBit::rms_sum_nonfinite),
      nonfinite_status);
  if (threadIdx.x == 0U) {
    const float row_mean_square = square_sum / static_cast<float>(width);
    record_nonfinite(row_mean_square,
                     status_mask(NonFiniteDeviceStatusBit::rms_mean_nonfinite),
                     nonfinite_status);
    const float root = sqrtf(row_mean_square + dimensions.epsilon);
    record_nonfinite(root,
                     status_mask(NonFiniteDeviceStatusBit::rms_root_nonfinite),
                     nonfinite_status);
    const float inverse = 1.0F / root;
    record_nonfinite(
        inverse, status_mask(NonFiniteDeviceStatusBit::rms_inverse_nonfinite),
        nonfinite_status);
    if (operands.mean_square != nullptr) {
      operands.mean_square[row] = row_mean_square;
    }
    if (operands.inverse_root_mean_square != nullptr) {
      operands.inverse_root_mean_square[row] = inverse;
    }
    shared_inverse_root_mean_square = inverse;
  }
  __syncthreads();

  for (std::uint64_t column = threadIdx.x; column < width;
       column += device_rms_norm_workgroup_size) {
    const std::uint64_t residual_index = residual.offset +
                                         (row * residual.row_stride) +
                                         (column * residual.column_stride);
    const std::uint64_t scale_index = scale.offset + (column * scale.stride);
    const float residual_value = residual.values[residual_index];
    const float scale_value = scale.values[scale_index];
    record_nonfinite(residual_value,
                     status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                     nonfinite_status);
    record_nonfinite(scale_value,
                     status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                     nonfinite_status);
    float normalized_value = residual_value * shared_inverse_root_mean_square;
    record_nonfinite(
        normalized_value,
        status_mask(NonFiniteDeviceStatusBit::rms_normalized_nonfinite),
        nonfinite_status);
    normalized_value = normalized_value * scale_value;
    record_nonfinite(
        normalized_value,
        status_mask(NonFiniteDeviceStatusBit::rms_normalized_nonfinite),
        nonfinite_status);
    operands.normalized[(row * width) + column] = normalized_value;
    if (operands.normalized.storage() == ComputeStorage::bfloat16) {
      record_nonfinite(operands.normalized.load((row * width) + column),
                       status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                       nonfinite_status);
    }
  }
  // NOLINTEND(readability-static-accessed-through-instance)
}

} // namespace

void launch_device_rms_norm_forward(RmsNormForwardOperands operands,
                                    RmsNormForwardDimensions dimensions,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream) {
  device_rms_norm_forward_kernel<<<
      dimensions.rows, device_rms_norm_workgroup_size, 0U, stream>>>(
      operands, dimensions, nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
