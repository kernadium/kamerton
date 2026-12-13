#include "dense_forward_kernel.hpp"

#include <cstdint>

#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

// One thread per output element: result = matrix_result + bias.
// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders the element count before the output width.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_dense_bias_forward_kernel(
    DeviceComputeReadPointer matrix_result, DeviceVectorView bias,
    DeviceComputeWritePointer result, std::uint64_t element_count,
    std::uint64_t output_width, std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint64_t result_index = launched_element();
  if (result_index >= element_count) {
    return;
  }
  const std::uint64_t output_feature = result_index % output_width;
  const std::uint64_t bias_index = bias.offset + (output_feature * bias.stride);
  const float matrix_value = matrix_result[result_index];
  const float bias_value = bias.values[bias_index];
  const float biased_value = checked_sum(
      matrix_value, bias_value,
      status_mask(NonFiniteDeviceStatusBit::forward_projection_nonfinite),
      status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
      status_mask(NonFiniteDeviceStatusBit::forward_projection_nonfinite),
      nonfinite_status);
  checked_compute_store(result, result_index, biased_value, nonfinite_status);
}

} // namespace

void launch_device_dense_bias_forward(DeviceComputeReadPointer matrix_result,
                                      DeviceVectorView bias,
                                      DeviceComputeWritePointer result,
                                      std::uint32_t batch_size,
                                      std::uint32_t output_width,
                                      std::uint32_t *nonfinite_status,
                                      hipStream_t stream) {
  const auto request =
      matrix_element_request(batch_size, output_width, "dense bias forward",
                             "dense bias-forward elements");
  launch_occupancy_element_kernel<device_dense_bias_forward_kernel>(
      request, stream, matrix_result, bias, result, request.element_count,
      output_width, nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
