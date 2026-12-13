#include "residual_graph_execution.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../graph_loss/graph_loss_forward_state.hpp"
#include "../hip_device/hip_device_validation.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../optimizer_device/optimizer_device_port.hpp"
#include "residual_graph_output_backward_work.hpp"

namespace kamerton::hip::backend::detail {

DeviceResidualGraphBackwardResult execute_residual_graph_backward(
    std::unique_ptr<DeviceResidualGraphForwardState> &state,
    const dtypes::TensorView<float> &result_gradient, DeviceContext &context) {
  if (!state || !state->belongs_to(context)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "residual-graph activation cache is missing, consumed, or foreign");
  }
  require_gradient_shape(result_gradient, state->residual_shape());
  StagedResultGradient staged_gradient(result_gradient,
                                       context.compute_storage());
  ResidualGraphBackwardWork backward_work(*state);
  std::vector<float> residual_stream_gradient(element_count(
      backward_work.residual_shape(), "graph residual-stream gradient"));

  std::unique_ptr<DeviceResidualGraphForwardState> owner = std::move(state);
  staged_gradient.upload(context);
  backward_work.execute(*owner, staged_gradient.view(), context);
  backward_work.download_residual_stream_gradient(residual_stream_gradient,
                                                  context);
  backward_work.download_parameter_gradients(*owner, context);
  context.synchronize();
  backward_work.require_clean_status();
  require_finite(residual_stream_gradient);
  return {
      .residual_stream_gradient = dtypes::OwnedTensor<float>(
          std::move(residual_stream_gradient), backward_work.residual_shape()),
      .blocks = backward_work.publish_blocks(),
  };
}

namespace {

/** The reverse every projected stage shares once its cache and gradient shape
 * are admitted: stage the gradient, take the cache, run the device reverse,
 * download, synchronize, refuse a non-clean status and publish the host
 * gradients. */
template <typename Work, typename State>
[[nodiscard]] auto
reverse_staged_graph(std::unique_ptr<State> &state,
                     const dtypes::TensorView<float> &result_gradient,
                     DeviceContext &context) {
  StagedResultGradient staged_gradient(result_gradient,
                                       context.compute_storage());
  Work backward_work(*state);

  std::unique_ptr<State> owner = std::move(state);
  staged_gradient.upload(context);
  backward_work.execute(*owner, staged_gradient.view(), context);
  backward_work.download(*owner, context);
  context.synchronize();
  backward_work.require_clean_status();
  return backward_work.publish();
}

/** The complete graph gradients of one finished output-projected reverse; the
 * caller names the route. */
DeviceOutputProjectedResidualGraphBackwardResult complete_graph_gradients(
    OutputProjectedResidualGraphBackwardPublication publication) {
  return {
      .input_gradient = std::move(publication.graph.graph.input_gradient),
      .input_projection_weight_gradient =
          std::move(publication.graph.graph.input_projection_weight_gradient),
      .blocks = std::move(publication.graph.graph.blocks),
      .final_normalization_scale_gradient =
          std::move(publication.graph.final_normalization_scale_gradient),
      .output_projection_weight_gradient =
          std::move(publication.output_head.output_projection_weight_gradient),
      .output_projection_bias_gradient =
          std::move(publication.output_head.output_projection_bias_gradient),
  };
}

// The staged backward's four stages: each consumes its own forward state and
// returns its public gradients; the executor names the route.

/** The blocks-only stage shares its reverse with the residual-block
 * backward. */
DeviceResidualGraphBackwardResult execute_staged_graph_backward(
    std::unique_ptr<DeviceResidualGraphForwardState> &state,
    const dtypes::TensorView<float> &result_gradient, DeviceContext &context) {
  return execute_residual_graph_backward(state, result_gradient, context);
}

template <typename Work, typename State, typename ExpectedShape>
[[nodiscard]] auto
admit_and_reverse_staged_graph(std::unique_ptr<State> &state,
                               const dtypes::TensorView<float> &result_gradient,
                               DeviceContext &context,
                               std::string_view missing_cache_message,
                               const ExpectedShape &expected_shape) {
  if (!state || !state->belongs_to(context)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        missing_cache_message);
  }
  require_gradient_shape(result_gradient, expected_shape(*state));
  return reverse_staged_graph<Work>(state, result_gradient, context);
}

DeviceInputProjectedResidualGraphBackwardResult execute_staged_graph_backward(
    std::unique_ptr<DeviceInputProjectedResidualGraphForwardState> &state,
    const dtypes::TensorView<float> &result_gradient, DeviceContext &context) {
  auto publication =
      admit_and_reverse_staged_graph<InputProjectedResidualGraphBackwardWork>(
          state, result_gradient, context,
          "input-projected graph cache is missing, consumed, or foreign",
          [](const DeviceInputProjectedResidualGraphForwardState &retained) {
            return retained.graph().residual_shape();
          });
  return {
      .input_gradient = std::move(publication.input_gradient),
      .input_projection_weight_gradient =
          std::move(publication.input_projection_weight_gradient),
      .blocks = std::move(publication.blocks),
  };
}

DeviceFinalNormalizedResidualGraphBackwardResult execute_staged_graph_backward(
    std::unique_ptr<DeviceFinalNormalizedResidualGraphForwardState> &state,
    const dtypes::TensorView<float> &result_gradient, DeviceContext &context) {
  auto publication =
      admit_and_reverse_staged_graph<FinalNormalizedResidualGraphBackwardWork>(
          state, result_gradient, context,
          "final-normalized graph cache is missing, consumed, or foreign",
          [](const DeviceFinalNormalizedResidualGraphForwardState &retained) {
            return retained.graph().graph().residual_shape();
          });
  return {
      .input_gradient = std::move(publication.graph.input_gradient),
      .input_projection_weight_gradient =
          std::move(publication.graph.input_projection_weight_gradient),
      .blocks = std::move(publication.graph.blocks),
      .final_normalization_scale_gradient =
          std::move(publication.final_normalization_scale_gradient),
  };
}

DeviceOutputProjectedResidualGraphBackwardResult execute_staged_graph_backward(
    std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> &state,
    const dtypes::TensorView<float> &result_gradient, DeviceContext &context) {
  return complete_graph_gradients(
      admit_and_reverse_staged_graph<OutputProjectedResidualGraphBackwardWork>(
          state, result_gradient, context,
          "output-projected graph cache is missing, consumed, or foreign",
          [](const DeviceOutputProjectedResidualGraphForwardState &retained) {
            return ::kamerton::configuration::TensorShape(
                std::array<std::uint64_t, 2U>{
                    retained.rows(),
                    retained.output_width(),
                });
          }));
}

struct GraphLossBackwardExecution final {
  DeviceOutputProjectedResidualGraphBackwardResult gradients;
  configuration::LossIdentity loss_identity{};
};

GraphLossBackwardExecution
execute_graph_loss_backward(std::unique_ptr<DeviceGraphLossForwardState> &state,
                            DeviceContext &context) {
  if (!state || !state->belongs_to(context)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "graph loss cache is missing, consumed, or foreign");
  }
  const configuration::LossIdentity loss_identity = state->loss_identity();
  GraphLossOutputGradient output_gradient(*state);
  OutputProjectedResidualGraphBackwardWork backward_work(state->graph());
  std::array<std::uint32_t, 1U> loss_status{};

  std::unique_ptr<DeviceGraphLossForwardState> owner = std::move(state);
  output_gradient.reverse(*owner, backward_work, context);
  owner->download_backward_status(loss_status, context);
  backward_work.download(owner->graph(), context);
  context.synchronize();
  require_clean_nonfinite_device_status(loss_status.front());
  backward_work.require_clean_status();
  return {
      .gradients = complete_graph_gradients(backward_work.publish()),
      .loss_identity = loss_identity,
  };
}

} // namespace

} // namespace kamerton::hip::backend::detail

namespace kamerton::hip::backend {
namespace {

using configuration::ExecutionConfiguration;

} // namespace

/* The route each stage's backward reports. */
GraphRouteNames
StagedResidualGraph<DeviceResidualGraphForwardRequest>::backward_route() {
  return {
      .numeric_route = "residual_graph_backward",
      .reduction_route =
          "fixed_binary_tree_256_rms_projection_and_fixed_split_256_rms_scale_"
          "gradient_no_floating_atomics",
  };
}

GraphRouteNames StagedResidualGraph<
    DeviceInputProjectedResidualGraphForwardRequest>::backward_route() {
  return {
      .numeric_route = "input_projected_residual_graph_backward",
      .reduction_route =
          "ascending_block_then_input_projection_gradients_no_floating_atomics",
  };
}

GraphRouteNames StagedResidualGraph<
    DeviceFinalNormalizedResidualGraphForwardRequest>::backward_route() {
  return {
      .numeric_route = "final_normalized_residual_graph_backward",
      .reduction_route = "ascending_final_rms_block_and_input_projection_"
                         "gradients_no_floating_atomics",
  };
}

GraphRouteNames StagedResidualGraph<
    DeviceOutputProjectedResidualGraphForwardRequest>::backward_route() {
  return {
      .numeric_route = "output_projected_residual_graph_backward",
      .reduction_route = "ascending_output_head_final_rms_block_and_input_"
                         "projection_gradients_no_floating_atomics",
  };
}

template <StagedResidualGraphForwardResult StageForwardResult>
StagedResidualGraphOf<StageForwardResult>::BackwardResult
HipDeviceExecutor::staged_graph_backward(
    StageForwardResult &forward_result,
    const dtypes::TensorView<float> &result_gradient,
    const ExecutionConfiguration &execution_configuration) {
  using Stage = StagedResidualGraphOf<StageForwardResult>;
  admit_graph_execution(execution_configuration);
  typename Stage::BackwardResult result = detail::execute_staged_graph_backward(
      forward_result.retained_state(), result_gradient, context());
  result.route =
      route_evidence(execution_configuration,
                     std::string(Stage::backward_route().numeric_route),
                     std::string(Stage::backward_route().reduction_route),
                     KAMERTON_FP_CONTRACT);
  return result;
}

template DeviceResidualGraphBackwardResult
HipDeviceExecutor::staged_graph_backward(DeviceResidualGraphForwardResult &,
                                         const dtypes::TensorView<float> &,
                                         const ExecutionConfiguration &);
template DeviceInputProjectedResidualGraphBackwardResult
HipDeviceExecutor::staged_graph_backward(
    DeviceInputProjectedResidualGraphForwardResult &,
    const dtypes::TensorView<float> &, const ExecutionConfiguration &);
template DeviceFinalNormalizedResidualGraphBackwardResult
HipDeviceExecutor::staged_graph_backward(
    DeviceFinalNormalizedResidualGraphForwardResult &,
    const dtypes::TensorView<float> &, const ExecutionConfiguration &);
template DeviceOutputProjectedResidualGraphBackwardResult
HipDeviceExecutor::staged_graph_backward(
    DeviceOutputProjectedResidualGraphForwardResult &,
    const dtypes::TensorView<float> &, const ExecutionConfiguration &);

DeviceGraphLossBackwardResult HipDeviceExecutor::graph_loss_backward(
    DeviceGraphLossForwardResult &forward_result,
    const configuration::ExecutionConfiguration &execution_configuration) {
  admit_graph_execution(execution_configuration);
  auto &state = forward_result.retained_state();
  if (!state || !state->belongs_to(context())) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "graph loss cache is missing, consumed, or foreign");
  }
  const configuration::LossIdentity loss_identity = state->loss_identity();
  const bool is_mse =
      loss_identity == configuration::LossIdentity::mean_squared_error;
  DeviceRouteEvidence route = route_evidence(
      execution_configuration,
      is_mse ? "graph_mean_squared_error_backward"
             : "graph_softmax_cross_entropy_backward",
      is_mse ? "direct_full_element_mean_loss_then_ascending_output_head_final_"
               "rms_block_and_input_projection_gradients_no_floating_atomics"
             : "direct_probability_minus_one_hot_batch_mean_then_ascending_"
               "output_head_final_rms_block_and_input_projection_gradients_no_"
               "floating_atomics",
      KAMERTON_FP_CONTRACT);
  auto execution = detail::execute_graph_loss_backward(state, context());
  DeviceOutputProjectedResidualGraphBackwardResult &gradients =
      execution.gradients;
  return {
      .input_gradient = std::move(gradients.input_gradient),
      .input_projection_weight_gradient =
          std::move(gradients.input_projection_weight_gradient),
      .blocks = std::move(gradients.blocks),
      .final_normalization_scale_gradient =
          std::move(gradients.final_normalization_scale_gradient),
      .output_projection_weight_gradient =
          std::move(gradients.output_projection_weight_gradient),
      .output_projection_bias_gradient =
          std::move(gradients.output_projection_bias_gradient),
      .loss_identity = execution.loss_identity,
      .route = std::move(route),
  };
}

} // namespace kamerton::hip::backend
