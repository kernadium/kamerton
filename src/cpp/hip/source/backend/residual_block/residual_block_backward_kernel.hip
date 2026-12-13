#include "residual_block_backward_kernel.hpp"

#include <cmath>
#include <cstdint>

#include "../device_storage/device_tensor_index_device.hpp"
#include "../hip_device/hip_device_resources.hpp"
#include "../hip_device/hip_device_types.hpp"
#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

__device__ float vector_value(DeviceVectorView view, std::uint64_t index) {
  return view.values[view.offset + (index * view.stride)];
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI names the residual and down-projection gradient outputs.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void
device_residual_backward_kernel(DeviceMatrixView result_gradient,
                                DeviceComputeWritePointer residual_gradient,
                                DeviceComputeWritePointer down_gradient,
                                std::uint64_t rows, std::uint64_t width,
                                std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(width);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t row = element.row;
  const std::uint64_t column = element.column;
  const std::uint64_t index = element.index;
  const float gradient = matrix_value(result_gradient, row, column);
  record_nonfinite(
      gradient, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  record_nonfinite(
      gradient,
      status_mask(NonFiniteDeviceStatusBit::residual_backward_nonfinite),
      nonfinite_status);
  checked_compute_store(residual_gradient, index, gradient, nonfinite_status);
  checked_compute_store(down_gradient, index, gradient, nonfinite_status);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders up/gate inputs and their matching gradient
// outputs.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void
device_swiglu_backward_kernel(DeviceComputeReadPointer up_projection,
                              DeviceComputeReadPointer gate_projection,
                              DeviceComputeReadPointer result_gradient,
                              DeviceComputeWritePointer up_gradient,
                              DeviceComputeWritePointer gate_gradient,
                              std::uint64_t rows, std::uint64_t width,
                              std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(width);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t index = element.index;
  const float up = up_projection[index];
  const float gate = gate_projection[index];
  const float gradient = result_gradient[index];
  record_nonfinite(
      up, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  record_nonfinite(
      gate, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  record_nonfinite(
      gradient, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  // d(up * SiLU(gate)): du = dy * SiLU(gate),
  // dg = (dy * up) * (sigmoid(gate) + SiLU(gate) * (1 - sigmoid(gate))).
  const auto mask =
      status_mask(NonFiniteDeviceStatusBit::swiglu_gate_gradient_nonfinite);
  const auto terms = stable_silu_terms(gate);
  const auto gate_derivative = silu_derivative_terms(terms);
  const float scaled_up = gradient * up;
  record_silu_gate_status(terms, mask, nonfinite_status);
  record_nonfinite(gate_derivative.correction, mask, nonfinite_status);
  record_nonfinite(gate_derivative.derivative, mask, nonfinite_status);
  record_nonfinite(scaled_up, mask, nonfinite_status);
  const float up_value = gradient * terms.silu;
  const float gate_value = scaled_up * gate_derivative.derivative;
  record_nonfinite(
      up_value,
      status_mask(NonFiniteDeviceStatusBit::swiglu_up_gradient_nonfinite),
      nonfinite_status);
  record_nonfinite(
      gate_value,
      status_mask(NonFiniteDeviceStatusBit::swiglu_gate_gradient_nonfinite),
      nonfinite_status);
  checked_compute_store(up_gradient, index, up_value, nonfinite_status);
  checked_compute_store(gate_gradient, index, gate_value, nonfinite_status);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders addends, width, then operation status.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_gradient_add_kernel(
    DeviceComputeReadPointer left, DeviceComputeReadPointer right,
    DeviceComputeWritePointer result, std::uint64_t rows, std::uint64_t width,
    std::uint32_t operation_status_mask, std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(width);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t index = element.index;
  const float left_value = left[index];
  const float right_value = right[index];
  const float sum = checked_sum(
      left_value, right_value,
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      operation_status_mask, nonfinite_status);
  checked_compute_store(result, index, sum, nonfinite_status);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders the row count before the row width.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_rms_projection_kernel(
    DeviceMatrixView residual_stream, DeviceVectorView normalization_scale,
    DeviceMatrixView result_gradient, float *projection, std::uint64_t rows,
    std::uint64_t width, std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  __shared__ float shared_values[device_rms_backward_projection_lanes];
  const std::uint64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  float lane_sum = 0.0F;
  const std::uint32_t input_mask =
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite);
  const std::uint32_t operation_mask =
      status_mask(NonFiniteDeviceStatusBit::rms_backward_projection_nonfinite);
  for (std::uint64_t column = threadIdx.x; column < width;
       column += device_rms_backward_projection_lanes) {
    const float gradient = matrix_value(result_gradient, row, column);
    const float scale = vector_value(normalization_scale, column);
    const float residual = matrix_value(residual_stream, row, column);
    record_nonfinite(gradient, input_mask, nonfinite_status);
    record_nonfinite(scale, input_mask, nonfinite_status);
    record_nonfinite(residual, input_mask, nonfinite_status);
    // P[row] = fixed_256_tree_sum(dy * scale * residual) / width.
    const float scaled_gradient = gradient * scale;
    const float contribution = scaled_gradient * residual;
    record_nonfinite(scaled_gradient, operation_mask, nonfinite_status);
    record_nonfinite(contribution, operation_mask, nonfinite_status);
    lane_sum = lane_sum + contribution;
    record_nonfinite(lane_sum, operation_mask, nonfinite_status);
  }
  const float sum = fixed_workgroup_sum<device_rms_backward_projection_lanes>(
      lane_sum, &shared_values[0U], operation_mask, nonfinite_status);
  if (threadIdx.x == 0U) {
    const float result = sum / static_cast<float>(width);
    record_nonfinite(result, operation_mask, nonfinite_status);
    projection[row] = result;
  }
  // NOLINTEND(readability-static-accessed-through-instance)
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI separates saved inverse RMS from backward projection.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_rms_input_gradient_kernel(
    DeviceMatrixView residual_stream, DeviceVectorView normalization_scale,
    DeviceMatrixView result_gradient, const float *inverse_root_mean_square,
    const float *projection, DeviceComputeWritePointer input_gradient,
    std::uint64_t rows, std::uint64_t width, std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(width);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t row = element.row;
  const std::uint32_t input_mask =
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite);
  const std::uint32_t operation_mask = status_mask(
      NonFiniteDeviceStatusBit::rms_backward_input_gradient_nonfinite);
  const float inverse = inverse_root_mean_square[row];
  const float row_projection = projection[row];
  record_nonfinite(inverse, input_mask, nonfinite_status);
  record_nonfinite(row_projection, input_mask, nonfinite_status);
  // dx = (dy * scale) * inverse - ((residual * inverse^3) * P[row]).
  // The explicit intermediates below retain the original checks/association.
  const float inverse_squared = inverse * inverse;
  const float inverse_cubed = inverse_squared * inverse;
  record_nonfinite(inverse_squared, operation_mask, nonfinite_status);
  record_nonfinite(inverse_cubed, operation_mask, nonfinite_status);
  const std::uint64_t column = element.column;
  const float gradient = matrix_value(result_gradient, row, column);
  const float scale = vector_value(normalization_scale, column);
  const float residual = matrix_value(residual_stream, row, column);
  record_nonfinite(gradient, input_mask, nonfinite_status);
  record_nonfinite(scale, input_mask, nonfinite_status);
  record_nonfinite(residual, input_mask, nonfinite_status);
  const float scaled_gradient = gradient * scale;
  float projected_residual = residual * inverse_cubed;
  record_nonfinite(projected_residual, operation_mask, nonfinite_status);
  projected_residual = projected_residual * row_projection;
  const float scaled_inverse = scaled_gradient * inverse;
  const float result = scaled_inverse - projected_residual;
  record_nonfinite(scaled_gradient, operation_mask, nonfinite_status);
  record_nonfinite(projected_residual, operation_mask, nonfinite_status);
  record_nonfinite(scaled_inverse, operation_mask, nonfinite_status);
  record_nonfinite(result, operation_mask, nonfinite_status);
  checked_compute_store(input_gradient, element.index, result,
                        nonfinite_status);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders residual input before incoming result gradient.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_rms_scale_gradient_tile_kernel(
    DeviceMatrixView residual_stream, DeviceMatrixView result_gradient,
    const float *inverse_root_mean_square, float *destination,
    std::uint64_t rows, std::uint64_t width, std::uint32_t split_count,
    std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  const std::uint64_t column =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::uint64_t split_index = blockIdx.y;
  // NOLINTEND(readability-static-accessed-through-instance)
  if (column >= width || split_index >= split_count) {
    return;
  }
  const std::uint64_t row_begin =
      split_index * device_rms_backward_scale_row_tile;
  const std::uint64_t tile_limit =
      row_begin + device_rms_backward_scale_row_tile;
  const std::uint64_t row_end = tile_limit < rows ? tile_limit : rows;
  const std::uint32_t input_mask =
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite);
  const std::uint32_t operation_mask = status_mask(
      NonFiniteDeviceStatusBit::rms_backward_scale_gradient_nonfinite);
  float sum = 0.0F;
  for (std::uint64_t row = row_begin; row < row_end; ++row) {
    const float gradient = matrix_value(result_gradient, row, column);
    const float residual = matrix_value(residual_stream, row, column);
    const float inverse = inverse_root_mean_square[row];
    record_nonfinite(gradient, input_mask, nonfinite_status);
    record_nonfinite(residual, input_mask, nonfinite_status);
    record_nonfinite(inverse, input_mask, nonfinite_status);
    // dscale_tile[s, column] = ascending_sum((dy * residual) * inverse).
    float contribution = gradient * residual;
    record_nonfinite(contribution, operation_mask, nonfinite_status);
    contribution = contribution * inverse;
    record_nonfinite(contribution, operation_mask, nonfinite_status);
    sum = sum + contribution;
    record_nonfinite(sum, operation_mask, nonfinite_status);
  }
  destination[(split_index * width) + column] = sum;
}

struct RmsScaleCombineShape final {
  std::uint64_t width;
  std::uint32_t split_count;
};

__global__ void device_rms_scale_gradient_combine_kernel(
    const float *partials, float *scale_gradient, RmsScaleCombineShape shape,
    std::uint32_t *nonfinite_status) {
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  const std::uint64_t column =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  // NOLINTEND(readability-static-accessed-through-instance)
  if (column >= shape.width) {
    return;
  }
  const std::uint32_t operation_mask = status_mask(
      NonFiniteDeviceStatusBit::rms_backward_scale_gradient_nonfinite);
  float sum = 0.0F;
  for (std::uint32_t split_index = 0U; split_index < shape.split_count;
       ++split_index) {
    sum =
        sum + partials[(static_cast<std::uint64_t>(split_index) * shape.width) +
                       column];
    record_nonfinite(sum, operation_mask, nonfinite_status);
  }
  scale_gradient[column] = sum;
}

} // namespace

void launch_device_residual_backward(
    DeviceMatrixView result_gradient,
    DeviceComputeWritePointer residual_gradient,
    DeviceComputeWritePointer down_gradient, std::uint32_t rows,
    std::uint32_t width, std::uint32_t *nonfinite_status, hipStream_t stream) {
  launch_occupancy_element_kernel<device_residual_backward_kernel>(
      matrix_element_request(rows, width, "residual backward",
                             "residual backward elements"),
      stream, result_gradient, residual_gradient, down_gradient, rows, width,
      nonfinite_status);
}

void launch_device_swiglu_backward(DeviceComputeReadPointer up_projection,
                                   DeviceComputeReadPointer gate_projection,
                                   DeviceComputeReadPointer result_gradient,
                                   DeviceComputeWritePointer up_gradient,
                                   DeviceComputeWritePointer gate_gradient,
                                   std::uint32_t rows, std::uint32_t width,
                                   std::uint32_t *nonfinite_status,
                                   hipStream_t stream) {
  launch_occupancy_element_kernel<device_swiglu_backward_kernel>(
      matrix_element_request(rows, width, "SwiGLU backward",
                             "SwiGLU backward elements"),
      stream, up_projection, gate_projection, result_gradient, up_gradient,
      gate_gradient, rows, width, nonfinite_status);
}

void launch_device_gradient_add(DeviceComputeReadPointer left,
                                DeviceComputeReadPointer right,
                                DeviceComputeWritePointer result,
                                std::uint32_t rows, std::uint32_t width,
                                std::uint32_t operation_status_mask,
                                std::uint32_t *nonfinite_status,
                                hipStream_t stream) {
  launch_occupancy_element_kernel<device_gradient_add_kernel>(
      matrix_element_request(rows, width, "gradient add",
                             "gradient add elements"),
      stream, left, right, result, rows, width, operation_status_mask,
      nonfinite_status);
}

void launch_device_rms_projection(
    DeviceMatrixView residual_stream, DeviceVectorView normalization_scale,
    DeviceMatrixView result_gradient, float *projection, std::uint32_t rows,
    std::uint32_t width, std::uint32_t *nonfinite_status, hipStream_t stream) {
  if (rows == 0U || width == 0U) {
    return;
  }
  device_rms_projection_kernel<<<rows, device_rms_backward_projection_lanes, 0U,
                                 stream>>>(residual_stream, normalization_scale,
                                           result_gradient, projection, rows,
                                           width, nonfinite_status);
}

void launch_device_rms_input_gradient(
    DeviceMatrixView residual_stream, DeviceVectorView normalization_scale,
    DeviceMatrixView result_gradient, const float *inverse_root_mean_square,
    const float *projection, DeviceComputeWritePointer input_gradient,
    std::uint32_t rows, std::uint32_t width, std::uint32_t *nonfinite_status,
    hipStream_t stream) {
  launch_occupancy_element_kernel<device_rms_input_gradient_kernel>(
      matrix_element_request(rows, width, "RMSNorm input gradient",
                             "RMSNorm input-gradient elements"),
      stream, residual_stream, normalization_scale, result_gradient,
      inverse_root_mean_square, projection, input_gradient, rows, width,
      nonfinite_status);
}

void launch_device_rms_scale_gradient(DeviceMatrixView residual_stream,
                                      DeviceMatrixView result_gradient,
                                      const float *inverse_root_mean_square,
                                      RmsScaleGradientOutputs outputs,
                                      std::uint32_t rows, std::uint32_t width,
                                      std::uint32_t *nonfinite_status,
                                      hipStream_t stream) {
  if (rows == 0U || width == 0U) {
    return;
  }
  const std::uint32_t split_count = device_rms_scale_gradient_split_count(rows);
  const std::uint32_t column_blocks =
      ((width - 1U) / device_rms_backward_scale_workgroup_size) + 1U;
  if (split_count == 1U) {
    device_rms_scale_gradient_tile_kernel<<<
        dim3(column_blocks, 1U, 1U), device_rms_backward_scale_workgroup_size,
        0U, stream>>>(residual_stream, result_gradient,
                      inverse_root_mean_square, outputs.scale_gradient, rows,
                      width, 1U, nonfinite_status);
    return;
  }
  if (outputs.partials == nullptr) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::runtime_failure,
        "RMSNorm scale-gradient split reduction requires partial workspace");
  }
  device_rms_scale_gradient_tile_kernel<<<
      dim3(column_blocks, split_count, 1U),
      device_rms_backward_scale_workgroup_size, 0U, stream>>>(
      residual_stream, result_gradient, inverse_root_mean_square,
      outputs.partials, rows, width, split_count, nonfinite_status);
  DeviceContext::require_successful_launch(
      "RMSNorm scale-gradient tile launch");
  device_rms_scale_gradient_combine_kernel<<<
      column_blocks, device_rms_backward_scale_workgroup_size, 0U, stream>>>(
      outputs.partials, outputs.scale_gradient,
      RmsScaleCombineShape{.width = width, .split_count = split_count},
      nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
