#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

namespace detail {
class ActivationCacheAccess;
}

template <DeviceComputeElement Element> class BasicDeviceDenseForwardResult;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceDenseForwardResult<Element>
device_dense_forward(const BasicDeviceTensorView<Element> &input,
                     const BasicDeviceTensorView<Element> &weight,
                     const BasicDeviceTensorView<Element> &bias);

/** Move-only ownership of a fresh canonical ordinary dense-forward result. */
template <DeviceComputeElement Element>
class BasicDeviceDenseForwardResult final {
public:
  BasicDeviceDenseForwardResult(const BasicDeviceDenseForwardResult &) = delete;
  BasicDeviceDenseForwardResult &
  operator=(const BasicDeviceDenseForwardResult &) = delete;
  BasicDeviceDenseForwardResult(BasicDeviceDenseForwardResult &&) noexcept =
      default;
  BasicDeviceDenseForwardResult &
  operator=(BasicDeviceDenseForwardResult &&) noexcept = default;
  ~BasicDeviceDenseForwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &values() const noexcept {
    return values_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] contracts::TensorViewClass input_view_class() const noexcept {
    return input_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass weight_view_class() const noexcept {
    return weight_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass bias_view_class() const noexcept {
    return bias_view_class_;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  friend class detail::ActivationCacheAccess;
  template <DeviceComputeElement Source>
  friend BasicDeviceDenseForwardResult<Source>
  device_dense_forward(const BasicDeviceTensorView<Source> &input,
                       const BasicDeviceTensorView<Source> &weight,
                       const BasicDeviceTensorView<Source> &bias);

  struct SourceViewClasses final {
    contracts::TensorViewClass input;
    contracts::TensorViewClass weight;
    contracts::TensorViewClass bias;
  };

  BasicDeviceDenseForwardResult(DeviceStorage<Element> values,
                                ::kamerton::configuration::TensorShape shape,
                                SourceViewClasses source_view_classes,
                                DeviceRouteEvidence route);

  DeviceStorage<Element> values_;
  ::kamerton::configuration::TensorShape shape_;
  contracts::TensorViewClass input_view_class_;
  contracts::TensorViewClass weight_view_class_;
  contracts::TensorViewClass bias_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceDenseForwardResult = BasicDeviceDenseForwardResult<float>;

} // namespace kamerton::kokkos::backend
