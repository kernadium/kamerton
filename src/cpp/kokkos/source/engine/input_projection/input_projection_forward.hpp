#pragma once

#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"

namespace kamerton::kokkos::engine::detail {

/** Move-only ownership of both private bias-free projection gradients. */
template <backend::DeviceComputeElement Element>
class BasicBiasFreeProjectionBackwardResult final
    : public ::kamerton::configuration::MoveOnlyOwnerBase {
public:
  [[nodiscard]] const backend::BasicDeviceMatrixMultiplicationResult<Element> &
  input_gradient_result() const noexcept {
    return input_gradient_result_;
  }
  [[nodiscard]] const backend::DeviceMatrixMultiplicationResult &
  weight_gradient_result() const noexcept {
    return weight_gradient_result_;
  }

private:
  template <backend::DeviceComputeElement Source>
  friend BasicBiasFreeProjectionBackwardResult<Source>
  bias_free_projection_backward(
      const backend::BasicDeviceTensorView<Source> &input,
      const backend::BasicDeviceTensorView<Source> &weight,
      const backend::BasicDeviceTensorView<Source> &result_gradient,
      backend::DeviceProductWorkspace &workspace);

  BasicBiasFreeProjectionBackwardResult(
      backend::BasicDeviceMatrixMultiplicationResult<Element>
          input_gradient_result,
      backend::DeviceMatrixMultiplicationResult weight_gradient_result);

  backend::BasicDeviceMatrixMultiplicationResult<Element>
      input_gradient_result_;
  backend::DeviceMatrixMultiplicationResult weight_gradient_result_;
};

using BiasFreeProjectionBackwardResult =
    BasicBiasFreeProjectionBackwardResult<float>;

/** Compose any private bias-free graph projection from its library matrix
 * kernel reusing the session's workspace. */
template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceMatrixMultiplicationResult<Element>
bias_free_projection_forward(
    const backend::BasicDeviceTensorView<Element> &input,
    const backend::BasicDeviceTensorView<Element> &weight,
    backend::DeviceProductWorkspace &workspace);

/** Compose both private bias-free projection gradients from library matrix
 * kernels reusing the session's workspace. */
template <backend::DeviceComputeElement Element>
[[nodiscard]] BasicBiasFreeProjectionBackwardResult<Element>
bias_free_projection_backward(
    const backend::BasicDeviceTensorView<Element> &input,
    const backend::BasicDeviceTensorView<Element> &weight,
    const backend::BasicDeviceTensorView<Element> &result_gradient,
    backend::DeviceProductWorkspace &workspace);

/** Compose the private bias-free graph input projection from its library
 * kernel reusing the session's workspace. */
template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceMatrixMultiplicationResult<Element>
input_projection_forward(const backend::BasicDeviceTensorView<Element> &input,
                         const backend::BasicDeviceTensorView<Element> &weight,
                         backend::DeviceProductWorkspace &workspace);

} // namespace kamerton::kokkos::engine::detail
