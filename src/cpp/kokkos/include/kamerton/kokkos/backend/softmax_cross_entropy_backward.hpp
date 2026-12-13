#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/backend/softmax_cross_entropy_forward.hpp"

namespace kamerton::kokkos::backend {

/** Move-only ownership of one fresh canonical logits gradient. */
template <DeviceComputeElement Element>
class BasicDeviceSoftmaxCrossEntropyBackwardResult final {
public:
  BasicDeviceSoftmaxCrossEntropyBackwardResult(
      const BasicDeviceSoftmaxCrossEntropyBackwardResult &) = delete;
  BasicDeviceSoftmaxCrossEntropyBackwardResult &
  operator=(const BasicDeviceSoftmaxCrossEntropyBackwardResult &) = delete;
  BasicDeviceSoftmaxCrossEntropyBackwardResult(
      BasicDeviceSoftmaxCrossEntropyBackwardResult &&) noexcept = default;
  BasicDeviceSoftmaxCrossEntropyBackwardResult &
  operator=(BasicDeviceSoftmaxCrossEntropyBackwardResult &&) noexcept = default;
  ~BasicDeviceSoftmaxCrossEntropyBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &logits_gradient() const noexcept {
    return logits_gradient_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  logits_gradient_shape() const noexcept {
    return logits_gradient_shape_;
  }
  [[nodiscard]] contracts::TensorViewClass
  softmax_probability_view_class() const noexcept {
    return softmax_probability_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass
  class_index_view_class() const noexcept {
    return class_index_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass
  loss_gradient_view_class() const noexcept {
    return loss_gradient_view_class_;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  template <DeviceComputeElement Source>
  friend BasicDeviceSoftmaxCrossEntropyBackwardResult<Source>
  device_softmax_cross_entropy_backward(
      BasicDeviceSoftmaxCrossEntropyForwardResult<Source> &forward_result,
      const DeviceUInt32TensorView &class_index,
      const DeviceTensorView &loss_gradient);

  struct SourceViewClasses final {
    contracts::TensorViewClass softmax_probability;
    contracts::TensorViewClass class_index;
    contracts::TensorViewClass loss_gradient;
  };

  BasicDeviceSoftmaxCrossEntropyBackwardResult(
      DeviceStorage<Element> logits_gradient,
      ::kamerton::configuration::TensorShape logits_gradient_shape,
      SourceViewClasses source_view_classes, DeviceRouteEvidence route);

  DeviceStorage<Element> logits_gradient_;
  ::kamerton::configuration::TensorShape logits_gradient_shape_;
  contracts::TensorViewClass softmax_probability_view_class_;
  contracts::TensorViewClass class_index_view_class_;
  contracts::TensorViewClass loss_gradient_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceSoftmaxCrossEntropyBackwardResult =
    BasicDeviceSoftmaxCrossEntropyBackwardResult<float>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceSoftmaxCrossEntropyBackwardResult<Element>
device_softmax_cross_entropy_backward(
    BasicDeviceSoftmaxCrossEntropyForwardResult<Element> &forward_result,
    const DeviceUInt32TensorView &class_index,
    const DeviceTensorView &loss_gradient);

} // namespace kamerton::kokkos::backend
