#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

namespace detail {
class ActivationCacheAccess;
}

template <DeviceComputeElement Element>
class BasicDeviceMatrixMultiplicationResult;

template <DeviceComputeElement Element, DeviceComputeElement Output = Element>
[[nodiscard]] BasicDeviceMatrixMultiplicationResult<Output>
device_matrix_multiplication(const BasicDeviceTensorView<Element> &left,
                             const BasicDeviceTensorView<Element> &right);

/** Move-only ownership of one fresh canonical matrix product. */
template <DeviceComputeElement Element>
class BasicDeviceMatrixMultiplicationResult final {
public:
  BasicDeviceMatrixMultiplicationResult(
      const BasicDeviceMatrixMultiplicationResult &) = delete;
  BasicDeviceMatrixMultiplicationResult &
  operator=(const BasicDeviceMatrixMultiplicationResult &) = delete;
  BasicDeviceMatrixMultiplicationResult(
      BasicDeviceMatrixMultiplicationResult &&) noexcept = default;
  BasicDeviceMatrixMultiplicationResult &
  operator=(BasicDeviceMatrixMultiplicationResult &&) noexcept = default;
  ~BasicDeviceMatrixMultiplicationResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &result() const noexcept {
    return result_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] contracts::TensorViewClass left_view_class() const noexcept {
    return left_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass right_view_class() const noexcept {
    return right_view_class_;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  friend class detail::ActivationCacheAccess;
  template <DeviceComputeElement Source, DeviceComputeElement Output>
  friend BasicDeviceMatrixMultiplicationResult<Output>
  device_matrix_multiplication(const BasicDeviceTensorView<Source> &left,
                               const BasicDeviceTensorView<Source> &right);

  struct SourceViewClasses final {
    contracts::TensorViewClass left;
    contracts::TensorViewClass right;
  };

  BasicDeviceMatrixMultiplicationResult(
      DeviceStorage<Element> result,
      ::kamerton::configuration::TensorShape shape,
      SourceViewClasses source_view_classes, DeviceRouteEvidence route);

  DeviceStorage<Element> result_;
  ::kamerton::configuration::TensorShape shape_;
  contracts::TensorViewClass left_view_class_;
  contracts::TensorViewClass right_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceMatrixMultiplicationResult =
    BasicDeviceMatrixMultiplicationResult<float>;
using DeviceBFloat16MatrixMultiplicationResult =
    BasicDeviceMatrixMultiplicationResult<DeviceBFloat16>;

} // namespace kamerton::kokkos::backend
