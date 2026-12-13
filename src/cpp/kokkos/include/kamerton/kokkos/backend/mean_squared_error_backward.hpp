#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/backend/mean_squared_error_forward.hpp"

namespace kamerton::kokkos::backend {

/** Move-only ownership of one fresh canonical MSE prediction gradient. */
template <DeviceComputeElement Element>
class BasicDeviceMeanSquaredErrorBackwardResult final {
public:
  BasicDeviceMeanSquaredErrorBackwardResult(
      const BasicDeviceMeanSquaredErrorBackwardResult &) = delete;
  BasicDeviceMeanSquaredErrorBackwardResult &
  operator=(const BasicDeviceMeanSquaredErrorBackwardResult &) = delete;
  BasicDeviceMeanSquaredErrorBackwardResult(
      BasicDeviceMeanSquaredErrorBackwardResult &&) noexcept = default;
  BasicDeviceMeanSquaredErrorBackwardResult &
  operator=(BasicDeviceMeanSquaredErrorBackwardResult &&) noexcept = default;
  ~BasicDeviceMeanSquaredErrorBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &
  prediction_gradient() const noexcept {
    return prediction_gradient_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  prediction_gradient_shape() const noexcept {
    return prediction_gradient_shape_;
  }
  [[nodiscard]] contracts::TensorViewClass
  prediction_view_class() const noexcept {
    return source_view_classes_.prediction;
  }
  [[nodiscard]] contracts::TensorViewClass target_view_class() const noexcept {
    return source_view_classes_.target;
  }
  [[nodiscard]] contracts::TensorViewClass
  loss_gradient_view_class() const noexcept {
    return source_view_classes_.loss_gradient;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  template <DeviceComputeElement Source>
  friend BasicDeviceMeanSquaredErrorBackwardResult<Source>
  device_mean_squared_error_backward(
      BasicDeviceMeanSquaredErrorForwardResult<Source> &forward_result,
      const DeviceTensorView &loss_gradient);

  struct SourceViewClasses final {
    contracts::TensorViewClass prediction;
    contracts::TensorViewClass target;
    contracts::TensorViewClass loss_gradient;
  };

  BasicDeviceMeanSquaredErrorBackwardResult(
      DeviceStorage<Element> prediction_gradient,
      ::kamerton::configuration::TensorShape prediction_gradient_shape,
      SourceViewClasses source_view_classes, DeviceRouteEvidence route);

  DeviceStorage<Element> prediction_gradient_;
  ::kamerton::configuration::TensorShape prediction_gradient_shape_;
  SourceViewClasses source_view_classes_;
  DeviceRouteEvidence route_;
};

using DeviceMeanSquaredErrorBackwardResult =
    BasicDeviceMeanSquaredErrorBackwardResult<float>;
using DeviceBFloat16MeanSquaredErrorBackwardResult =
    BasicDeviceMeanSquaredErrorBackwardResult<DeviceBFloat16>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceMeanSquaredErrorBackwardResult<Element>
device_mean_squared_error_backward(
    BasicDeviceMeanSquaredErrorForwardResult<Element> &forward_result,
    const DeviceTensorView &loss_gradient);

} // namespace kamerton::kokkos::backend
