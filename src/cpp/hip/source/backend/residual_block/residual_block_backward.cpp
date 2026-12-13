#include "../hip_device/hip_device_executor.hpp"

#include <string>
#include <utility>

#include "../hip_device/hip_device_validation.hpp"
#include "../residual_graph/residual_graph_execution.hpp"

namespace kamerton::hip::backend {

DeviceResidualBlockBackwardResult HipDeviceExecutor::residual_block_backward(
    DeviceResidualBlockForwardResult &forward_result,
    const dtypes::TensorView<float> &result_gradient,
    const configuration::ExecutionConfiguration &execution_configuration) {
  admit_graph_execution(execution_configuration);
  auto execution = detail::execute_residual_graph_backward(
      forward_result.graph_.retained_state(), result_gradient, context());
  if (execution.blocks.size() != 1U) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "residual-block activation cache inventory changed");
  }
  DeviceResidualBlockGradients gradients = std::move(execution.blocks.front());
  DeviceRouteEvidence route = route_evidence(
      execution_configuration, "residual_block_backward",
      "fixed_binary_tree_256_rms_projection_and_fixed_split_256_rms_scale_"
      "gradient_no_floating_atomics",
      KAMERTON_FP_CONTRACT);
  return {
      .residual_stream_gradient = std::move(execution.residual_stream_gradient),
      .normalization_scale_gradient =
          std::move(gradients.normalization_scale_gradient),
      .up_projection_weight_gradient =
          std::move(gradients.up_projection_weight_gradient),
      .gate_projection_weight_gradient =
          std::move(gradients.gate_projection_weight_gradient),
      .down_projection_weight_gradient =
          std::move(gradients.down_projection_weight_gradient),
      .route = std::move(route),
  };
}

} // namespace kamerton::hip::backend
