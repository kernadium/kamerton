#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/backend/silu_forward.hpp"

namespace kamerton::kokkos::backend {

/** Move-only ownership of one fresh canonical SiLU input gradient. */
template <DeviceComputeElement Element>
class BasicDeviceSiluBackwardResult final {
public:
  BasicDeviceSiluBackwardResult(const BasicDeviceSiluBackwardResult &) = delete;
  BasicDeviceSiluBackwardResult &
  operator=(const BasicDeviceSiluBackwardResult &) = delete;
  BasicDeviceSiluBackwardResult(BasicDeviceSiluBackwardResult &&) noexcept =
      default;
  BasicDeviceSiluBackwardResult &
  operator=(BasicDeviceSiluBackwardResult &&) noexcept = default;
  ~BasicDeviceSiluBackwardResult() = default;

  [[nodiscard]] const DeviceStorage<Element> &input_gradient() const noexcept {
    return input_gradient_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  input_gradient_shape() const noexcept {
    return input_gradient_shape_;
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
  friend BasicDeviceSiluBackwardResult<Source>
  device_silu_backward(BasicDeviceSiluForwardResult<Source> &forward_result,
                       const BasicDeviceTensorView<Source> &result_gradient);

  struct SourceViewClasses final {
    contracts::TensorViewClass gate_projection;
    contracts::TensorViewClass result_gradient;
  };

  BasicDeviceSiluBackwardResult(
      DeviceStorage<Element> input_gradient,
      ::kamerton::configuration::TensorShape input_gradient_shape,
      SourceViewClasses source_view_classes, DeviceRouteEvidence route);

  DeviceStorage<Element> input_gradient_;
  ::kamerton::configuration::TensorShape input_gradient_shape_;
  contracts::TensorViewClass gate_projection_view_class_;
  contracts::TensorViewClass result_gradient_view_class_;
  DeviceRouteEvidence route_;
};

using DeviceSiluBackwardResult = BasicDeviceSiluBackwardResult<float>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceSiluBackwardResult<Element>
device_silu_backward(BasicDeviceSiluForwardResult<Element> &forward_result,
                     const BasicDeviceTensorView<Element> &result_gradient);

} // namespace kamerton::kokkos::backend
