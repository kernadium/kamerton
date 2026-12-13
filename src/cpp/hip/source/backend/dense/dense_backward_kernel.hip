#include "../hip_device/kernel_launch.hpp"
#include "dense_backward_kernel.hpp"

#include <cstdint>

#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

// Each thread computes one output feature with its own ascending loop, so the
// workgroup size never changes a result bit.

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders the batch size before the output width.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_dense_bias_gradient_kernel(
    DeviceMatrixView result_gradient, float *bias_gradient,
    std::uint64_t batch_size, std::uint64_t output_width,
    std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  store_ascending_column_sum(
      launched_element(),
      ColumnSumShape{.rows = batch_size, .width = output_width},
      result_gradient,
      NonFiniteDeviceStatusBit::projection_parameter_gradient_nonfinite,
      bias_gradient, nonfinite_status,
      [](AscendingColumnStep step) -> float { return step.gradient; });
}

} // namespace

void launch_device_dense_bias_gradient(DeviceMatrixView result_gradient,
                                       float *bias_gradient,
                                       std::uint32_t batch_size,
                                       std::uint32_t output_width,
                                       std::uint32_t *nonfinite_status,
                                       hipStream_t stream) {
  launch_occupancy_element_kernel<device_dense_bias_gradient_kernel>(
      {
          .element_count = output_width,
          .occupancy_role = "dense bias gradient",
          .grid_role = "dense bias-gradient elements",
      },
      stream, result_gradient, bias_gradient, batch_size, output_width,
      nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
