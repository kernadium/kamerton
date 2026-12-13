#include "softmax_cross_entropy_backward_kernel.hpp"

#include <cstdint>

#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

// Rule: bugprone-easily-swappable-parameters
// Reason: Kernel ABI orders batch size before class/output width.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__global__ void device_softmax_cross_entropy_backward_kernel(
    const float *softmax_probability, DeviceUInt32VectorView class_index,
    DeviceTensorView loss_gradient, DeviceComputeWritePointer logits_gradient,
    std::uint64_t batch_size, std::uint64_t output_width,
    std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::uint32_t input_status =
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite);
  const std::uint32_t operation_status =
      status_mask(NonFiniteDeviceStatusBit::loss_backward_nonfinite);
  // One thread per logits-gradient element:
  // dlogits = ((probability - one_hot(class)) / batch_size) * upstream.
  const auto element = launched_matrix_element(output_width);
  if (element.row >= batch_size) {
    return;
  }
  const float upstream = loss_gradient.values[loss_gradient.offset];
  record_nonfinite(upstream, input_status, nonfinite_status);
  const float denominator = static_cast<float>(batch_size);
  const std::uint32_t selected_class =
      class_index
          .values[class_index.offset + (element.row * class_index.stride)];
  const float probability = softmax_probability[element.index];
  record_nonfinite(probability, input_status, nonfinite_status);
  const float selected =
      element.column == static_cast<std::uint64_t>(selected_class) ? 1.0F
                                                                   : 0.0F;
  float gradient = probability - selected;
  record_nonfinite(gradient, operation_status, nonfinite_status);
  gradient = gradient / denominator;
  record_nonfinite(gradient, operation_status, nonfinite_status);
  gradient = gradient * upstream;
  record_nonfinite(gradient, operation_status, nonfinite_status);
  logits_gradient[element.index] = gradient;
  if (logits_gradient.storage() == ComputeStorage::bfloat16) {
    record_nonfinite(logits_gradient.load(element.index),
                     status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                     nonfinite_status);
  }
}

} // namespace

void launch_device_softmax_cross_entropy_backward(
    const float *softmax_probability, DeviceUInt32VectorView class_index,
    DeviceTensorView loss_gradient, DeviceComputeWritePointer logits_gradient,
    std::uint64_t batch_size, std::uint64_t output_width,
    std::uint32_t *nonfinite_status, hipStream_t stream) {
  launch_occupancy_element_kernel<device_softmax_cross_entropy_backward_kernel>(
      {
          .element_count = batch_size * output_width,
          .occupancy_role = "softmax cross-entropy backward",
          .grid_role = "softmax gradient elements",
      },
      stream, softmax_probability, class_index, loss_gradient, logits_gradient,
      batch_size, output_width, nonfinite_status);
}

} // namespace kamerton::hip::backend::detail
