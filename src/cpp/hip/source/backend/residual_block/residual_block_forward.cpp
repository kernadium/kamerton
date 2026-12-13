#include "../hip_device/hip_device_executor.hpp"

#include <array>
#include <span>
#include <string>
#include <utility>

#include "../hip_device/hip_device_validation.hpp"
#include "../residual_graph/residual_graph_execution.hpp"

namespace kamerton::hip::backend {

DeviceResidualBlockForwardResult HipDeviceExecutor::residual_block_forward(
    const DeviceResidualBlockForwardRequest &request,
    const configuration::ExecutionConfiguration &execution_configuration) {
  admit_graph_execution(execution_configuration);
  const std::array<DeviceResidualBlockParameters, 1U> blocks{
      DeviceResidualBlockParameters{
          .normalization_scale = request.normalization_scale,
          .up_projection_weight = request.up_projection_weight,
          .gate_projection_weight = request.gate_projection_weight,
          .down_projection_weight = request.down_projection_weight,
      },
  };
  const DeviceResidualGraphForwardRequest graph_request{
      .residual_stream = request.residual_stream,
      .blocks = std::span<const DeviceResidualBlockParameters>(blocks),
      .rms_epsilon = request.rms_epsilon,
  };
  auto execution =
      detail::execute_residual_graph_forward(graph_request, context());
  DeviceRouteEvidence route = route_evidence(
      execution_configuration, "residual_block_forward",
      "fixed_binary_tree_256_rms_norm_and_ascending_projection_no_floating_"
      "atomics",
      KAMERTON_FP_CONTRACT);
  return DeviceResidualBlockForwardResult(DeviceResidualGraphForwardResult(
      detail::ForwardResultKey{},
      {
          .next_residual_stream = std::move(execution.next_residual_stream),
          .route = std::move(route),
      },
      std::move(execution.state)));
}

} // namespace kamerton::hip::backend
