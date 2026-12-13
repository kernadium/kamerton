#include "mean_squared_error_state.hpp"

#include "../hip_device/hip_device_validation.hpp"
#include "mean_squared_error_kernel.hpp"

namespace kamerton::hip::backend::detail {

DeviceMeanSquaredErrorActivationCache::DeviceMeanSquaredErrorActivationCache(
    MeanSquaredErrorDimensions dimensions, const Inputs &inputs,
    DeviceContext &owner_context)
    : dimensions_(dimensions), prediction_(inputs.prediction),
      target_(inputs.target), owner_context_(&owner_context), loss_(1U),
      nonfinite_status_(1U) {}

void DeviceMeanSquaredErrorActivationCache::reset_nonfinite_status(
    DeviceContext &context) {
  nonfinite_status_.zero(context.stream(),
                         "hipMemsetAsync execution MSE status");
}

void DeviceMeanSquaredErrorActivationCache::execute_forward(
    DeviceContext &context) {
  reset_nonfinite_status(context);
  launch_device_mean_squared_error_forward(
      prediction_, target_, dimensions_.element_count, loss_.data(),
      nonfinite_status_.data(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "execution MSE forward launch");
}

void DeviceMeanSquaredErrorActivationCache::execute_backward(
    DeviceTensorView loss_gradient,
    DeviceComputeWritePointer prediction_gradient, DeviceContext &context) {
  reset_nonfinite_status(context);
  launch_device_mean_squared_error_backward(
      prediction_, target_, loss_gradient, dimensions_.element_count,
      prediction_gradient, nonfinite_status_.data(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "execution MSE backward launch");
}

bool DeviceMeanSquaredErrorActivationCache::belongs_to(
    const DeviceContext &context) const noexcept {
  return owner_context_ == &context;
}

const MeanSquaredErrorDimensions &
DeviceMeanSquaredErrorActivationCache::dimensions() const noexcept {
  return dimensions_;
}

} // namespace kamerton::hip::backend::detail
