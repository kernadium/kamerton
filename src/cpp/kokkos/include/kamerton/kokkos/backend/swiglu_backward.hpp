#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/backend/swiglu_forward.hpp"

namespace kamerton::kokkos::backend {

/** Move-only ownership of two fresh canonical SwiGLU gradients. */
template <DeviceComputeElement Element>
class BasicDeviceSwiGluBackwardResult final {
public:
  BasicDeviceSwiGluBackwardResult(const BasicDeviceSwiGluBackwardResult &) =
      delete;
  BasicDeviceSwiGluBackwardResult &
  operator=(const BasicDeviceSwiGluBackwardResult &) = delete;
  BasicDeviceSwiGluBackwardResult(BasicDeviceSwiGluBackwardResult &&) noexcept =
      default;
  BasicDeviceSwiGluBackwardResult &
  operator=(BasicDeviceSwiGluBackwardResult &&) noexcept = default;
  ~BasicDeviceSwiGluBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &
  up_projection_gradient() const noexcept {
    return up_projection_gradient_;
  }
  [[nodiscard]] const DeviceStorage<Element> &
  gate_projection_gradient() const noexcept {
    return gate_projection_gradient_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  up_projection_gradient_shape() const noexcept {
    return up_projection_gradient_shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  gate_projection_gradient_shape() const noexcept {
    return gate_projection_gradient_shape_;
  }
  [[nodiscard]] contracts::TensorViewClass
  up_projection_view_class() const noexcept {
    return up_projection_view_class_;
  }
  [[nodiscard]] contracts::TensorViewClass
  gate_projection_view_class() const noexcept {
    return gate_projection_view_class_;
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
  friend BasicDeviceSwiGluBackwardResult<Source>
  device_swiglu_backward(BasicDeviceSwiGluForwardResult<Source> &forward_result,
                         const BasicDeviceTensorView<Source> &result_gradient);

  struct GradientStorage final {
    DeviceStorage<Element> up_projection;
    DeviceStorage<Element> gate_projection;
  };

  struct GradientShapes final {
    ::kamerton::configuration::TensorShape up_projection;
    ::kamerton::configuration::TensorShape gate_projection;
  };

  struct SourceViewClasses final {
    contracts::TensorViewClass up_projection;
    contracts::TensorViewClass gate_projection;
    contracts::TensorViewClass result_gradient;
  };

  BasicDeviceSwiGluBackwardResult(GradientStorage gradients,
                                  GradientShapes shapes,
                                  SourceViewClasses source_view_classes,
                                  DeviceRouteEvidence route);

  DeviceStorage<Element> up_projection_gradient_;
  DeviceStorage<Element> gate_projection_gradient_;
  ::kamerton::configuration::TensorShape up_projection_gradient_shape_;
  ::kamerton::configuration::TensorShape gate_projection_gradient_shape_;
  contracts::TensorViewClass up_projection_view_class_;
  contracts::TensorViewClass gate_projection_view_class_;
  contracts::TensorViewClass result_gradient_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceSwiGluBackwardResult = BasicDeviceSwiGluBackwardResult<float>;
using DeviceBFloat16SwiGluBackwardResult =
    BasicDeviceSwiGluBackwardResult<DeviceBFloat16>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceSwiGluBackwardResult<Element>
device_swiglu_backward(BasicDeviceSwiGluForwardResult<Element> &forward_result,
                       const BasicDeviceTensorView<Element> &result_gradient);

} // namespace kamerton::kokkos::backend
