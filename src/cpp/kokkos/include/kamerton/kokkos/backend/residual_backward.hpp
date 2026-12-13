#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element> class BasicDeviceResidualBackwardResult;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceResidualBackwardResult<Element>
device_residual_backward(const BasicDeviceTensorView<Element> &result_gradient);

/** Move-only ownership of two fresh canonical residual gradients. */
template <DeviceComputeElement Element>
class BasicDeviceResidualBackwardResult final {
public:
  BasicDeviceResidualBackwardResult(const BasicDeviceResidualBackwardResult &) =
      delete;
  BasicDeviceResidualBackwardResult &
  operator=(const BasicDeviceResidualBackwardResult &) = delete;
  BasicDeviceResidualBackwardResult(
      BasicDeviceResidualBackwardResult &&) noexcept = default;
  BasicDeviceResidualBackwardResult &
  operator=(BasicDeviceResidualBackwardResult &&) noexcept = default;
  ~BasicDeviceResidualBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &
  residual_stream_gradient() const noexcept {
    return residual_stream_gradient_;
  }
  [[nodiscard]] const DeviceStorage<Element> &
  down_projection_gradient() const noexcept {
    return down_projection_gradient_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  residual_stream_gradient_shape() const noexcept {
    return residual_stream_gradient_shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  down_projection_gradient_shape() const noexcept {
    return down_projection_gradient_shape_;
  }
  [[nodiscard]] contracts::TensorViewClass
  result_gradient_view_class() const noexcept {
    return result_gradient_view_class_;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  template <DeviceComputeElement Source>
  friend BasicDeviceResidualBackwardResult<Source> device_residual_backward(
      const BasicDeviceTensorView<Source> &result_gradient);

  struct GradientStorage final {
    DeviceStorage<Element> residual_stream;
    DeviceStorage<Element> down_projection;
  };

  struct GradientShapes final {
    ::kamerton::configuration::TensorShape residual_stream;
    ::kamerton::configuration::TensorShape down_projection;
  };

  BasicDeviceResidualBackwardResult(
      GradientStorage gradients, GradientShapes shapes,
      contracts::TensorViewClass result_gradient_view_class,
      DeviceRouteEvidence route);

  DeviceStorage<Element> residual_stream_gradient_;
  DeviceStorage<Element> down_projection_gradient_;
  ::kamerton::configuration::TensorShape residual_stream_gradient_shape_;
  ::kamerton::configuration::TensorShape down_projection_gradient_shape_;
  contracts::TensorViewClass result_gradient_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceResidualBackwardResult = BasicDeviceResidualBackwardResult<float>;

} // namespace kamerton::kokkos::backend
