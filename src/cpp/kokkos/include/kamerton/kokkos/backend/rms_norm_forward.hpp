#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

namespace detail {
class ActivationCacheAccess;
}

template <DeviceComputeElement Element> class BasicDeviceRmsNormForwardResult;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceRmsNormForwardResult<Element> device_rms_norm_forward(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    double rms_epsilon);

/** Move-only ownership of fresh normalized values and retained statistics. */
template <DeviceComputeElement Element>
class BasicDeviceRmsNormForwardResult final {
public:
  BasicDeviceRmsNormForwardResult(const BasicDeviceRmsNormForwardResult &) =
      delete;
  BasicDeviceRmsNormForwardResult &
  operator=(const BasicDeviceRmsNormForwardResult &) = delete;
  BasicDeviceRmsNormForwardResult(BasicDeviceRmsNormForwardResult &&) noexcept =
      default;
  BasicDeviceRmsNormForwardResult &
  operator=(BasicDeviceRmsNormForwardResult &&) noexcept = default;
  ~BasicDeviceRmsNormForwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &normalized() const noexcept {
    return outputs_.normalized;
  }
  [[nodiscard]] const DeviceFloatStorage &mean_square() const noexcept {
    return outputs_.mean_square;
  }
  [[nodiscard]] const DeviceFloatStorage &
  inverse_root_mean_square() const noexcept {
    return outputs_.inverse_root_mean_square;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  normalized_shape() const noexcept {
    return shapes_.normalized;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  mean_square_shape() const noexcept {
    return shapes_.mean_square;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  inverse_root_mean_square_shape() const noexcept {
    return shapes_.inverse_root_mean_square;
  }
  [[nodiscard]] contracts::TensorViewClass
  residual_stream_view_class() const noexcept {
    return source_view_classes_.residual_stream;
  }
  [[nodiscard]] contracts::TensorViewClass
  normalization_scale_view_class() const noexcept {
    return source_view_classes_.normalization_scale;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  friend class detail::ActivationCacheAccess;
  template <DeviceComputeElement Source>
  friend BasicDeviceRmsNormForwardResult<Source> device_rms_norm_forward(
      const BasicDeviceTensorView<Source> &residual_stream,
      const BasicDeviceTensorView<Source> &normalization_scale,
      double rms_epsilon);

  struct OutputStorage final {
    DeviceStorage<Element> normalized;
    DeviceFloatStorage mean_square;
    DeviceFloatStorage inverse_root_mean_square;
  };

  struct OutputShapes final {
    ::kamerton::configuration::TensorShape normalized;
    ::kamerton::configuration::TensorShape mean_square;
    ::kamerton::configuration::TensorShape inverse_root_mean_square;
  };

  struct SourceViewClasses final {
    contracts::TensorViewClass residual_stream;
    contracts::TensorViewClass normalization_scale;
  };

  BasicDeviceRmsNormForwardResult(OutputStorage outputs, OutputShapes shapes,
                                  SourceViewClasses source_view_classes,
                                  DeviceRouteEvidence route);

  OutputStorage outputs_;
  OutputShapes shapes_;
  SourceViewClasses source_view_classes_;
  DeviceRouteEvidence route_;
};

using DeviceRmsNormForwardResult = BasicDeviceRmsNormForwardResult<float>;

} // namespace kamerton::kokkos::backend
