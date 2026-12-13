#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element> class BasicDeviceDTypeConversionResult;

template <DeviceComputeElement Target = float, DeviceComputeElement Source>
[[nodiscard]] BasicDeviceDTypeConversionResult<Target>
device_dtype_conversion(const BasicDeviceTensorView<Source> &source);

/** Move-only ownership of fresh canonical device storage and its route proof.
 */
template <DeviceComputeElement Element>
class BasicDeviceDTypeConversionResult final {
public:
  BasicDeviceDTypeConversionResult(
      BasicDeviceDTypeConversionResult &&) noexcept = default;
  BasicDeviceDTypeConversionResult &
  operator=(BasicDeviceDTypeConversionResult &&) noexcept = default;
  BasicDeviceDTypeConversionResult(const BasicDeviceDTypeConversionResult &) =
      delete;
  BasicDeviceDTypeConversionResult &
  operator=(const BasicDeviceDTypeConversionResult &) = delete;
  ~BasicDeviceDTypeConversionResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &values() const noexcept {
    return values_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] contracts::TensorViewClass source_view_class() const noexcept {
    return source_view_class_;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  template <DeviceComputeElement Target, DeviceComputeElement Source>
  friend BasicDeviceDTypeConversionResult<Target>
  device_dtype_conversion(const BasicDeviceTensorView<Source> &source);

  BasicDeviceDTypeConversionResult(DeviceStorage<Element> values,
                                   ::kamerton::configuration::TensorShape shape,
                                   contracts::TensorViewClass source_view_class,
                                   DeviceRouteEvidence route);

  DeviceStorage<Element> values_;
  ::kamerton::configuration::TensorShape shape_;
  contracts::TensorViewClass source_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceDTypeConversionResult = BasicDeviceDTypeConversionResult<float>;
using DeviceBFloat16ConversionResult =
    BasicDeviceDTypeConversionResult<DeviceBFloat16>;

} // namespace kamerton::kokkos::backend
