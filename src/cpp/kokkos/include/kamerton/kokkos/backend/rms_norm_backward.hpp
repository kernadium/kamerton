#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element> class BasicDeviceRmsNormBackwardResult;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceRmsNormBackwardResult<Element>
device_rms_norm_backward(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    const BasicDeviceTensorView<Element> &result_gradient,
    const DeviceTensorView &inverse_root_mean_square);

/** Move-only ownership of two fresh canonical RMSNorm gradients. */
template <DeviceComputeElement Element>
class BasicDeviceRmsNormBackwardResult final {
public:
  BasicDeviceRmsNormBackwardResult(const BasicDeviceRmsNormBackwardResult &) =
      delete;
  BasicDeviceRmsNormBackwardResult &
  operator=(const BasicDeviceRmsNormBackwardResult &) = delete;
  BasicDeviceRmsNormBackwardResult(
      BasicDeviceRmsNormBackwardResult &&) noexcept = default;
  BasicDeviceRmsNormBackwardResult &
  operator=(BasicDeviceRmsNormBackwardResult &&) noexcept = default;
  ~BasicDeviceRmsNormBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &input_gradient() const noexcept {
    return gradients_.input;
  }
  [[nodiscard]] const DeviceFloatStorage &
  normalization_scale_gradient() const noexcept {
    return gradients_.normalization_scale;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  input_gradient_shape() const noexcept {
    return shapes_.input;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  normalization_scale_gradient_shape() const noexcept {
    return shapes_.normalization_scale;
  }
  [[nodiscard]] contracts::TensorViewClass
  residual_stream_view_class() const noexcept {
    return source_view_classes_.residual_stream;
  }
  [[nodiscard]] contracts::TensorViewClass
  normalization_scale_view_class() const noexcept {
    return source_view_classes_.normalization_scale;
  }
  [[nodiscard]] contracts::TensorViewClass
  result_gradient_view_class() const noexcept {
    return source_view_classes_.result_gradient;
  }
  [[nodiscard]] contracts::TensorViewClass
  inverse_root_mean_square_view_class() const noexcept {
    return source_view_classes_.inverse_root_mean_square;
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

private:
  template <DeviceComputeElement Source>
  friend BasicDeviceRmsNormBackwardResult<Source> device_rms_norm_backward(
      const BasicDeviceTensorView<Source> &residual_stream,
      const BasicDeviceTensorView<Source> &normalization_scale,
      const BasicDeviceTensorView<Source> &result_gradient,
      const DeviceTensorView &inverse_root_mean_square);

  struct GradientStorage final {
    DeviceStorage<Element> input;
    DeviceFloatStorage normalization_scale;
  };

  struct GradientShapes final {
    ::kamerton::configuration::TensorShape input;
    ::kamerton::configuration::TensorShape normalization_scale;
  };

  struct SourceViewClasses final {
    contracts::TensorViewClass residual_stream;
    contracts::TensorViewClass normalization_scale;
    contracts::TensorViewClass result_gradient;
    contracts::TensorViewClass inverse_root_mean_square;
  };

  BasicDeviceRmsNormBackwardResult(GradientStorage gradients,
                                   GradientShapes shapes,
                                   SourceViewClasses source_view_classes,
                                   DeviceRouteEvidence route);

  GradientStorage gradients_;
  GradientShapes shapes_;
  SourceViewClasses source_view_classes_;
  DeviceRouteEvidence route_;
};

using DeviceRmsNormBackwardResult = BasicDeviceRmsNormBackwardResult<float>;

} // namespace kamerton::kokkos::backend
