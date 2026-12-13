#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

namespace detail {
class ActivationCacheAccess;
}

template <DeviceComputeElement Element> class BasicDeviceResidualForwardResult;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceResidualForwardResult<Element>
device_residual_forward(const BasicDeviceTensorView<Element> &residual_stream,
                        const BasicDeviceTensorView<Element> &down_projection);

/** Move-only ownership of one fresh canonical residual-forward result. */
template <DeviceComputeElement Element>
class BasicDeviceResidualForwardResult final {
public:
  BasicDeviceResidualForwardResult(const BasicDeviceResidualForwardResult &) =
      delete;
  BasicDeviceResidualForwardResult &
  operator=(const BasicDeviceResidualForwardResult &) = delete;
  BasicDeviceResidualForwardResult(
      BasicDeviceResidualForwardResult &&) noexcept = default;
  BasicDeviceResidualForwardResult &
  operator=(BasicDeviceResidualForwardResult &&) noexcept = default;
  ~BasicDeviceResidualForwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &
  next_residual_stream() const noexcept {
    return next_residual_stream_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  next_residual_stream_shape() const noexcept {
    return next_residual_stream_shape_;
  }
  [[nodiscard]] contracts::TensorViewClass
  residual_stream_view_class() const noexcept {
    return residual_stream_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass
  down_projection_view_class() const noexcept {
    return down_projection_view_class_;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  friend class detail::ActivationCacheAccess;
  template <DeviceComputeElement Source>
  friend BasicDeviceResidualForwardResult<Source>
  device_residual_forward(const BasicDeviceTensorView<Source> &residual_stream,
                          const BasicDeviceTensorView<Source> &down_projection);

  struct SourceViewClasses final {
    contracts::TensorViewClass residual_stream;
    contracts::TensorViewClass down_projection;
  };

  BasicDeviceResidualForwardResult(
      DeviceStorage<Element> next_residual_stream,
      ::kamerton::configuration::TensorShape next_residual_stream_shape,
      SourceViewClasses source_view_classes, DeviceRouteEvidence route);

  DeviceStorage<Element> next_residual_stream_;
  ::kamerton::configuration::TensorShape next_residual_stream_shape_;
  contracts::TensorViewClass residual_stream_view_class_;
  contracts::TensorViewClass down_projection_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceResidualForwardResult = BasicDeviceResidualForwardResult<float>;

} // namespace kamerton::kokkos::backend
