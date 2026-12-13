#pragma once

#include <memory>

#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kamerton/kokkos/backend/residual_forward.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "kamerton/kokkos/backend/swiglu_forward.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"

namespace kamerton::kokkos::engine::detail {

class ActivationCacheBuilder;

/** Move-only ownership of one private Pre-RMSNorm SwiGLU block state. */
template <backend::DeviceComputeElement Element>
class BasicResidualSwiGluBlockForwardResult final
    : public ::kamerton::configuration::MoveOnlyOwnerBase {
public:
  [[nodiscard]] const backend::BasicDeviceRmsNormForwardResult<Element> &
  normalization_result() const noexcept {
    return operation_results_->normalization;
  }
  [[nodiscard]] const backend::BasicDeviceMatrixMultiplicationResult<Element> &
  up_projection_result() const noexcept {
    return operation_results_->up_projection;
  }
  [[nodiscard]] const backend::BasicDeviceMatrixMultiplicationResult<Element> &
  gate_projection_result() const noexcept {
    return operation_results_->gate_projection;
  }
  [[nodiscard]] const backend::BasicDeviceSwiGluForwardResult<Element> &
  gated_activation_result() const noexcept {
    return operation_results_->gated_activation;
  }
  [[nodiscard]] backend::BasicDeviceSwiGluForwardResult<Element> &
  gated_activation_result_for_backward() noexcept {
    return operation_results_->gated_activation;
  }
  [[nodiscard]] const backend::BasicDeviceMatrixMultiplicationResult<Element> &
  down_projection_result() const noexcept {
    return operation_results_->down_projection;
  }
  [[nodiscard]] const backend::BasicDeviceResidualForwardResult<Element> &
  residual_result() const noexcept {
    return operation_results_->residual;
  }

private:
  friend class ActivationCacheBuilder;
  struct OperationResults final {
    OperationResults(
        backend::BasicDeviceRmsNormForwardResult<Element> normalization,
        backend::BasicDeviceMatrixMultiplicationResult<Element> up,
        backend::BasicDeviceMatrixMultiplicationResult<Element> gate,
        backend::DeviceStorage<Element> gated,
        backend::BasicDeviceMatrixMultiplicationResult<Element> down,
        backend::BasicDeviceResidualForwardResult<Element> residual,
        const backend::DeviceRouteEvidence &route);
    OperationResults(
        const backend::BasicDeviceTensorView<Element> &residual_stream,
        const backend::BasicDeviceTensorView<Element> &normalization_scale,
        const backend::BasicDeviceTensorView<Element> &up_projection_weight,
        const backend::BasicDeviceTensorView<Element> &gate_projection_weight,
        const backend::BasicDeviceTensorView<Element> &down_projection_weight,
        double rms_epsilon, backend::DeviceProductWorkspace &workspace);

    backend::BasicDeviceRmsNormForwardResult<Element> normalization;
    backend::BasicDeviceMatrixMultiplicationResult<Element> up_projection;
    backend::BasicDeviceMatrixMultiplicationResult<Element> gate_projection;
    backend::BasicDeviceSwiGluForwardResult<Element> gated_activation;
    backend::BasicDeviceMatrixMultiplicationResult<Element> down_projection;
    backend::BasicDeviceResidualForwardResult<Element> residual;
  };

  template <backend::DeviceComputeElement Source>
  friend BasicResidualSwiGluBlockForwardResult<Source>
  residual_swiglu_block_forward(
      const backend::BasicDeviceTensorView<Source> &residual_stream,
      const backend::BasicDeviceTensorView<Source> &normalization_scale,
      const backend::BasicDeviceTensorView<Source> &up_projection_weight,
      const backend::BasicDeviceTensorView<Source> &gate_projection_weight,
      const backend::BasicDeviceTensorView<Source> &down_projection_weight,
      double rms_epsilon, backend::DeviceProductWorkspace &workspace);

  explicit BasicResidualSwiGluBlockForwardResult(
      std::unique_ptr<OperationResults> operation_results);

  // A stable pointee address keeps cached descriptor owner identities valid
  // when the outer block result moves into a graph activation cache.
  std::unique_ptr<OperationResults> operation_results_;
};

using ResidualSwiGluBlockForwardResult =
    BasicResidualSwiGluBlockForwardResult<float>;

/** Execute one private bias-free Pre-RMSNorm residual SwiGLU block. */
template <backend::DeviceComputeElement Element>
[[nodiscard]] BasicResidualSwiGluBlockForwardResult<Element>
residual_swiglu_block_forward(
    const backend::BasicDeviceTensorView<Element> &residual_stream,
    const backend::BasicDeviceTensorView<Element> &normalization_scale,
    const backend::BasicDeviceTensorView<Element> &up_projection_weight,
    const backend::BasicDeviceTensorView<Element> &gate_projection_weight,
    const backend::BasicDeviceTensorView<Element> &down_projection_weight,
    double rms_epsilon, backend::DeviceProductWorkspace &workspace);

} // namespace kamerton::kokkos::engine::detail
