#include "residual_block_forward_kernel.hpp"

#include <cmath>
#include <cstdint>

#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders the row count before the row width.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void
device_silu_forward_kernel(DeviceComputeReadPointer gate_projection,
                           DeviceComputeWritePointer silu_gate,
                           std::uint64_t rows, std::uint64_t columns,
                           std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(columns);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t index = element.index;
  const float gate = gate_projection[index];
  const auto mask = status_mask(NonFiniteDeviceStatusBit::silu_nonfinite);
  record_nonfinite(gate, mask, nonfinite_status);
  const float exponential = stable_gate_exponential(gate);
  record_nonfinite(exponential, mask, nonfinite_status);
  const float sigmoid = stable_gate_sigmoid(gate, exponential);
  record_nonfinite(sigmoid, mask, nonfinite_status);
  const float silu = gate * sigmoid;
  record_nonfinite(silu, mask, nonfinite_status);
  checked_compute_store(silu_gate, index, silu, nonfinite_status);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders up projection before gate projection.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void
device_swiglu_forward_kernel(DeviceComputeReadPointer up_projection,
                             DeviceComputeReadPointer gate_projection,
                             DeviceComputeWritePointer gated_activation,
                             std::uint64_t rows, std::uint64_t columns,
                             std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(columns);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t index = element.index;
  const float up = up_projection[index];
  const float gate = gate_projection[index];
  const auto mask = status_mask(NonFiniteDeviceStatusBit::swiglu_nonfinite);
  record_nonfinite(up, mask, nonfinite_status);
  record_nonfinite(gate, mask, nonfinite_status);
  const auto terms = stable_silu_terms(gate);
  record_silu_gate_status(terms, mask, nonfinite_status);
  const float result = up * terms.silu;
  record_nonfinite(result, mask, nonfinite_status);
  checked_compute_store(gated_activation, index, result, nonfinite_status);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders the residual layout, the row count, then the row
// width.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_residual_forward_kernel(
    DeviceComputeReadPointer residual_stream, std::uint64_t residual_offset,
    std::uint64_t residual_row_stride, std::uint64_t residual_column_stride,
    DeviceComputeReadPointer down_projection,
    DeviceComputeWritePointer next_residual_stream, std::uint64_t rows,
    std::uint64_t width, std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(width);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t row = element.row;
  const std::uint64_t column = element.column;
  const std::uint64_t residual_index = residual_offset +
                                       (row * residual_row_stride) +
                                       (column * residual_column_stride);
  const std::uint64_t output_index = element.index;
  const float residual = residual_stream[residual_index];
  const float delta = down_projection[output_index];
  const float result =
      checked_sum(residual, delta,
                  status_mask(NonFiniteDeviceStatusBit::residual_nonfinite),
                  status_mask(NonFiniteDeviceStatusBit::residual_nonfinite),
                  status_mask(NonFiniteDeviceStatusBit::residual_nonfinite),
                  nonfinite_status);
  checked_compute_store(next_residual_stream, output_index, result,
                        nonfinite_status);
}

} // namespace

void launch_device_silu_forward(DeviceComputeReadPointer gate_projection,
                                DeviceComputeWritePointer silu_gate,
                                std::uint32_t rows, std::uint32_t columns,
                                std::uint32_t *nonfinite_status,
                                hipStream_t stream) {
  launch_occupancy_element_kernel<device_silu_forward_kernel>(
      matrix_element_request(rows, columns, "SiLU forward",
                             "SiLU forward elements"),
      stream, gate_projection, silu_gate, rows, columns, nonfinite_status);
}

void launch_device_swiglu_forward(DeviceComputeReadPointer up_projection,
                                  DeviceComputeReadPointer gate_projection,
                                  DeviceComputeWritePointer gated_activation,
                                  std::uint32_t rows, std::uint32_t columns,
                                  std::uint32_t *nonfinite_status,
                                  hipStream_t stream) {
  launch_occupancy_element_kernel<device_swiglu_forward_kernel>(
      matrix_element_request(rows, columns, "SwiGLU forward",
                             "SwiGLU forward elements"),
      stream, up_projection, gate_projection, gated_activation, rows, columns,
      nonfinite_status);
}

void launch_device_residual_forward(
    DeviceComputeReadPointer residual_stream, std::uint64_t residual_offset,
    std::uint64_t residual_row_stride, std::uint64_t residual_column_stride,
    DeviceComputeReadPointer down_projection,
    DeviceComputeWritePointer next_residual_stream, std::uint32_t rows,
    std::uint32_t width, std::uint32_t *nonfinite_status, hipStream_t stream) {
  launch_occupancy_element_kernel<device_residual_forward_kernel>(
      matrix_element_request(rows, width, "residual forward",
                             "residual forward elements"),
      stream, residual_stream, residual_offset, residual_row_stride,
      residual_column_stride, down_projection, next_residual_stream, rows,
      width, nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
