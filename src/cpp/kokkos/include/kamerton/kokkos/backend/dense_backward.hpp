#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element> class BasicDeviceDenseBackwardResult;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceDenseBackwardResult<Element>
device_dense_backward(const BasicDeviceTensorView<Element> &input,
                      const BasicDeviceTensorView<Element> &weight,
                      const BasicDeviceTensorView<Element> &result_gradient);

/** Move-only ownership of three fresh canonical dense gradients. */
template <DeviceComputeElement Element>
class BasicDeviceDenseBackwardResult final {
public:
  BasicDeviceDenseBackwardResult(const BasicDeviceDenseBackwardResult &) =
      delete;
  BasicDeviceDenseBackwardResult &
  operator=(const BasicDeviceDenseBackwardResult &) = delete;
  BasicDeviceDenseBackwardResult(BasicDeviceDenseBackwardResult &&) noexcept =
      default;
  BasicDeviceDenseBackwardResult &
  operator=(BasicDeviceDenseBackwardResult &&) noexcept = default;
  ~BasicDeviceDenseBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &input_gradient() const noexcept {
    return input_gradient_;
  }
  [[nodiscard]] const DeviceFloatStorage &weight_gradient() const noexcept {
    return weight_gradient_;
  }
  [[nodiscard]] const DeviceFloatStorage &bias_gradient() const noexcept {
    return bias_gradient_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  input_gradient_shape() const noexcept {
    return input_gradient_shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  weight_gradient_shape() const noexcept {
    return weight_gradient_shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  bias_gradient_shape() const noexcept {
    return bias_gradient_shape_;
  }
  [[nodiscard]] contracts::TensorViewClass input_view_class() const noexcept {
    return input_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass weight_view_class() const noexcept {
    return weight_view_class_;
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
  friend BasicDeviceDenseBackwardResult<Source>
  device_dense_backward(const BasicDeviceTensorView<Source> &input,
                        const BasicDeviceTensorView<Source> &weight,
                        const BasicDeviceTensorView<Source> &result_gradient);

  struct GradientStorage final {
    DeviceStorage<Element> input;
    DeviceFloatStorage weight;
    DeviceFloatStorage bias;
  };

  struct GradientShapes final {
    ::kamerton::configuration::TensorShape input;
    ::kamerton::configuration::TensorShape weight;
    ::kamerton::configuration::TensorShape bias;
  };

  struct SourceViewClasses final {
    contracts::TensorViewClass input;
    contracts::TensorViewClass weight;
    contracts::TensorViewClass result_gradient;
  };

  BasicDeviceDenseBackwardResult(GradientStorage gradients,
                                 GradientShapes shapes,
                                 SourceViewClasses source_view_classes,
                                 DeviceRouteEvidence route);

  DeviceStorage<Element> input_gradient_;
  DeviceFloatStorage weight_gradient_;
  DeviceFloatStorage bias_gradient_;
  ::kamerton::configuration::TensorShape input_gradient_shape_;
  ::kamerton::configuration::TensorShape weight_gradient_shape_;
  ::kamerton::configuration::TensorShape bias_gradient_shape_;
  contracts::TensorViewClass input_view_class_;
  contracts::TensorViewClass weight_view_class_;
  contracts::TensorViewClass result_gradient_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceDenseBackwardResult = BasicDeviceDenseBackwardResult<float>;

} // namespace kamerton::kokkos::backend
