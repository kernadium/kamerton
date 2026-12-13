#include "residual_block/residual_block_backward_kernel.hpp"

#include <cmath>
#include <cstdint>

#include "hip_device/kernel_launch.hpp"
#include "nonfinite_device_status/nonfinite_device_status.hpp"
#include "nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders gate input before incoming result gradient.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void
device_silu_backward_kernel(DeviceComputeReadPointer gate_projection,
                            DeviceComputeReadPointer result_gradient,
                            DeviceComputeWritePointer gate_gradient,
                            std::uint64_t rows, std::uint64_t width,
                            std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto element = launched_matrix_element(width);
  if (element.row >= rows) {
    return;
  }
  const std::uint64_t index = element.index;
  const float gate = gate_projection[index];
  const float gradient = result_gradient[index];
  record_nonfinite(
      gate, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  record_nonfinite(
      gradient, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  // dSiLU(x) = sigmoid(x) + (x * sigmoid(x)) * (1 - sigmoid(x)).
  // Each primitive and its existing finite check keep their original order.
  const std::uint32_t mask =
      status_mask(NonFiniteDeviceStatusBit::silu_gradient_nonfinite);
  const auto terms = stable_silu_terms(gate);
  record_nonfinite(terms.silu, mask, nonfinite_status);
  const auto gate_derivative = silu_derivative_terms(terms);
  const float result = gradient * gate_derivative.derivative;
  record_nonfinite(terms.exponential, mask, nonfinite_status);
  record_nonfinite(terms.sigmoid, mask, nonfinite_status);
  record_nonfinite(gate_derivative.correction, mask, nonfinite_status);
  record_nonfinite(gate_derivative.derivative, mask, nonfinite_status);
  record_nonfinite(result, mask, nonfinite_status);
  checked_compute_store(gate_gradient, index, result, nonfinite_status);
}

} // namespace

void launch_device_silu_backward(DeviceComputeReadPointer gate_projection,
                                 DeviceComputeReadPointer result_gradient,
                                 DeviceComputeWritePointer gate_gradient,
                                 std::uint32_t rows, std::uint32_t width,
                                 std::uint32_t *nonfinite_status,
                                 hipStream_t stream) {
  launch_occupancy_element_kernel<device_silu_backward_kernel>(
      matrix_element_request(rows, width, "SiLU backward",
                             "SiLU backward elements"),
      stream, gate_projection, result_gradient, gate_gradient, rows, width,
      nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
