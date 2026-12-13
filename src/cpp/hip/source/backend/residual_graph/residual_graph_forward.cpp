#include "residual_graph_execution.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../kernels/numeric_kernel_internal.hpp"
#include "../dense/dense_forward_kernel.hpp"
#include "../graph_loss/graph_loss_forward_state.hpp"
#include "../hip_device/hip_device_validation.hpp"
#include "../mean_squared_error/mean_squared_error_kernel.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../residual_block/residual_block_forward_kernel.hpp"
#include "../rms_norm/rms_norm_forward_kernel.hpp"
#include "../softmax_cross_entropy/softmax_cross_entropy_forward_kernel.hpp"
#include "final_normalized_residual_graph_state.hpp"
#include "input_projected_residual_graph_state.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"
#include "output_projected_residual_graph_state.hpp"
#include "residual_graph_forward_internal.hpp"

namespace kamerton::hip::backend::detail {
namespace {

struct InputProjectedResidualGraphForwardExecution final {
  dtypes::OwnedTensor<float> next_residual_stream;
  std::unique_ptr<DeviceInputProjectedResidualGraphForwardState> state;
};

struct FinalNormalizedResidualGraphForwardExecution final {
  dtypes::OwnedTensor<float> normalized;
  std::unique_ptr<DeviceFinalNormalizedResidualGraphForwardState> state;
};

struct OutputProjectedResidualGraphForwardExecution final {
  dtypes::OwnedTensor<float> output;
  std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> state;
};

} // namespace

ResidualGraphForwardExecution
execute_residual_graph_forward(const DeviceResidualGraphForwardRequest &request,
                               DeviceContext &context) {
  PreparedResidualGraph prepared = prepare_graph(request);
  const auto &residual_shape = prepared.dimensions.front().residual_shape;
  std::vector<float> next_residual_stream(native_extent(
      residual_shape.checked_element_count(), "graph residual result"));
  std::vector<std::uint32_t> nonfinite_status(prepared.dimensions.size());
  auto state = std::make_unique<DeviceResidualGraphForwardState>(
      prepared.inputs, prepared.dimensions, context);
  state->upload_inputs(prepared.inputs, context);
  state->execute(prepared.compute_epsilon, context);
  state->download_next_residual(next_residual_stream, nonfinite_status,
                                context);
  context.synchronize();
  require_clean_nonfinite_statuses(nonfinite_status);
  require_finite(next_residual_stream);
  return {
      .next_residual_stream = dtypes::OwnedTensor<float>(
          std::move(next_residual_stream), residual_shape),
      .state = std::move(state),
  };
}

namespace {

// The staged forward's four stages: each executes its own request and returns
// its host output with the retained device state.

/** The blocks-only stage shares its execution with the residual-block
 * forward. */
ResidualGraphForwardExecution
execute_staged_graph_forward(const DeviceResidualGraphForwardRequest &request,
                             DeviceContext &context) {
  return execute_residual_graph_forward(request, context);
}

InputProjectedResidualGraphForwardExecution execute_staged_graph_forward(
    const DeviceInputProjectedResidualGraphForwardRequest &request,
    DeviceContext &context) {
  PreparedInputProjectedResidualGraph prepared =
      prepare_input_projected_graph(request);
  std::vector<float> next_residual_stream(native_extent(
      prepared.projection.projected_residual_shape.checked_element_count(),
      "input-projected graph result"));
  std::array<std::uint32_t, 1U> projection_status{};
  std::vector<std::uint32_t> block_status(prepared.graph.dimensions.size());
  auto state = std::make_unique<DeviceInputProjectedResidualGraphForwardState>(
      prepared.projection, prepared.graph.parameters, prepared.graph.dimensions,
      context);
  state->upload_inputs(prepared.projection, prepared.graph.parameters, context);
  state->execute_forward(prepared.graph.compute_epsilon, context);
  state->download_next_residual(
      next_residual_stream,
      {.projection_status = projection_status, .block_status = block_status},
      context);
  context.synchronize();
  require_clean_nonfinite_device_status(projection_status.front());
  require_clean_nonfinite_statuses(block_status);
  require_finite(next_residual_stream);
  return {
      .next_residual_stream = dtypes::OwnedTensor<float>(
          std::move(next_residual_stream),
          prepared.projection.projected_residual_shape),
      .state = std::move(state),
  };
}

FinalNormalizedResidualGraphForwardExecution execute_staged_graph_forward(
    const DeviceFinalNormalizedResidualGraphForwardRequest &request,
    DeviceContext &context) {
  PreparedFinalNormalizedResidualGraph prepared =
      prepare_final_normalized_graph(request);
  const ::kamerton::configuration::TensorShape &normalized_shape =
      prepared.graph.projection.projected_residual_shape;
  std::vector<float> normalized(native_extent(
      normalized_shape.checked_element_count(), "final normalized result"));
  std::array<std::uint32_t, 1U> projection_status{};
  std::vector<std::uint32_t> block_status(
      prepared.graph.graph.dimensions.size());
  std::array<std::uint32_t, 1U> final_status{};
  auto graph_state =
      std::make_unique<DeviceInputProjectedResidualGraphForwardState>(
          prepared.graph.projection, prepared.graph.graph.parameters,
          prepared.graph.graph.dimensions, context);
  auto state = std::make_unique<DeviceFinalNormalizedResidualGraphForwardState>(
      std::move(graph_state), prepared.final_normalization);
  state->upload_inputs(prepared.graph.projection,
                       prepared.graph.graph.parameters,
                       prepared.final_normalization, context);
  state->execute_forward(prepared.graph.graph.compute_epsilon, context);
  state->download_forward(normalized,
                          {
                              .projection_status = projection_status,
                              .block_status = block_status,
                              .final_status = final_status,
                          },
                          context);
  context.synchronize();
  require_clean_nonfinite_device_status(projection_status.front());
  require_clean_nonfinite_statuses(block_status);
  require_clean_nonfinite_device_status(final_status.front());
  require_finite(normalized);
  return {
      .normalized =
          dtypes::OwnedTensor<float>(std::move(normalized), normalized_shape),
      .state = std::move(state),
  };
}

OutputProjectedResidualGraphForwardExecution execute_staged_graph_forward(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    DeviceContext &context) {
  PreparedOutputProjectedResidualGraph prepared =
      prepare_output_projected_graph(request);
  const ::kamerton::configuration::TensorShape output_shape =
      kernels::detail::matrix_shape(prepared.output_projection.rows,
                                    prepared.output_projection.output_width);
  std::vector<float> output(native_extent(output_shape.checked_element_count(),
                                          "output-projected graph result"));
  std::array<std::uint32_t, 1U> projection_status{};
  std::vector<std::uint32_t> block_status(
      prepared.graph.graph.graph.dimensions.size());
  std::array<std::uint32_t, 1U> final_status{};
  std::array<std::uint32_t, 1U> output_status{};
  auto input_graph_state =
      std::make_unique<DeviceInputProjectedResidualGraphForwardState>(
          prepared.graph.graph.projection,
          prepared.graph.graph.graph.parameters,
          prepared.graph.graph.graph.dimensions, context);
  auto final_graph_state =
      std::make_unique<DeviceFinalNormalizedResidualGraphForwardState>(
          std::move(input_graph_state), prepared.graph.final_normalization);
  auto state = std::make_unique<DeviceOutputProjectedResidualGraphForwardState>(
      std::move(final_graph_state), prepared.output_projection);
  state->upload_inputs(
      prepared.graph.graph.projection, prepared.graph.graph.graph.parameters,
      prepared.graph.final_normalization, prepared.output_projection, context);
  state->execute_forward(prepared.graph.graph.graph.compute_epsilon, context);
  state->download_forward(output,
                          {
                              .projection_status = projection_status,
                              .block_status = block_status,
                              .final_status = final_status,
                              .output_status = output_status,
                          },
                          context);
  context.synchronize();
  require_clean_nonfinite_device_status(projection_status.front());
  require_clean_nonfinite_statuses(block_status);
  require_clean_nonfinite_device_status(final_status.front());
  require_clean_nonfinite_device_status(output_status.front());
  require_finite(output);
  return {
      .output = dtypes::OwnedTensor<float>(std::move(output), output_shape),
      .state = std::move(state),
  };
}

} // namespace

} // namespace kamerton::hip::backend::detail

namespace kamerton::hip::backend {
namespace {

[[nodiscard]] detail::InputProjectedGraphViewClasses input_projected_views(
    const DeviceInputProjectedResidualGraphForwardRequest &request) noexcept {
  return {
      .input_view_class = request.input.descriptor().view_class(),
      .input_projection_weight_view_class =
          request.input_projection_weight.descriptor().view_class(),
  };
}

[[nodiscard]] detail::FinalNormalizedGraphViewClasses final_normalized_views(
    const DeviceFinalNormalizedResidualGraphForwardRequest &request) noexcept {
  const auto input = input_projected_views(request.graph);
  return {
      .input_view_class = input.input_view_class,
      .input_projection_weight_view_class =
          input.input_projection_weight_view_class,
      .final_normalization_scale_view_class =
          request.final_normalization_scale.descriptor().view_class(),
  };
}

} // namespace

template <typename StageRequest, typename Execution>
StagedResidualGraph<StageRequest>::ForwardResult
HipDeviceExecutor::publish_staged_forward(const StageRequest &request,
                                          Execution execution,
                                          const DeviceRouteEvidence &route) {
  using Result = StagedResidualGraph<StageRequest>::ForwardResult;
  const auto build = [&](auto values) {
    return Result(detail::ForwardResultKey{}, std::move(values),
                  std::move(execution.state));
  };
  if constexpr (std::is_same_v<StageRequest,
                               DeviceResidualGraphForwardRequest>) {
    return build(detail::DeviceResidualGraphForwardValues{
        .next_residual_stream = std::move(execution.next_residual_stream),
        .route = route,
    });
  } else if constexpr (std::is_same_v<
                           StageRequest,
                           DeviceInputProjectedResidualGraphForwardRequest>) {
    return build(detail::DeviceInputProjectedResidualGraphForwardValues{
        .next_residual_stream = std::move(execution.next_residual_stream),
        .views = input_projected_views(request),
        .route = route,
    });
  } else if constexpr (std::is_same_v<
                           StageRequest,
                           DeviceFinalNormalizedResidualGraphForwardRequest>) {
    return build(detail::DeviceFinalNormalizedResidualGraphForwardValues{
        .normalized = std::move(execution.normalized),
        .views = final_normalized_views(request),
        .route = route,
    });
  } else {
    const auto normalized = final_normalized_views(request.graph);
    std::optional<contracts::TensorViewClass> bias_view_class;
    if (request.output_projection_bias.has_value()) {
      bias_view_class.emplace(
          request.output_projection_bias->descriptor().view_class());
    }
    return build(detail::DeviceOutputProjectedResidualGraphForwardValues{
        .output = std::move(execution.output),
        .views =
            {
                .input_view_class = normalized.input_view_class,
                .input_projection_weight_view_class =
                    normalized.input_projection_weight_view_class,
                .final_normalization_scale_view_class =
                    normalized.final_normalization_scale_view_class,
                .output_projection_weight_view_class =
                    request.output_projection_weight.descriptor().view_class(),
                .output_projection_bias_view_class = bias_view_class,
            },
        .route = route,
    });
  }
}

/* The route each stage's forward reports. */
GraphRouteNames
StagedResidualGraph<DeviceResidualGraphForwardRequest>::forward_route() {
  return {
      .numeric_route = "residual_graph_forward",
      .reduction_route = "fixed_binary_tree_256_rms_norm_and_ascending_"
                         "projection_no_floating_atomics",
  };
}

GraphRouteNames StagedResidualGraph<
    DeviceInputProjectedResidualGraphForwardRequest>::forward_route() {
  return {
      .numeric_route = "input_projected_residual_graph_forward",
      .reduction_route =
          "ascending_input_projection_then_fixed_binary_tree_256_rms_norm_and_"
          "ascending_block_projection_no_floating_atomics",
  };
}

GraphRouteNames StagedResidualGraph<
    DeviceFinalNormalizedResidualGraphForwardRequest>::forward_route() {
  return {
      .numeric_route = "final_normalized_residual_graph_forward",
      .reduction_route = "ascending_input_and_block_projections_then_fixed_"
                         "binary_tree_256_final_rms_norm_no_floating_atomics",
  };
}

GraphRouteNames StagedResidualGraph<
    DeviceOutputProjectedResidualGraphForwardRequest>::forward_route() {
  return {
      .numeric_route = "output_projected_residual_graph_forward",
      .reduction_route = "ascending_input_and_block_projections_fixed_binary_"
                         "tree_256_final_rms_norm_then_ascending_output_"
                         "projection_and_optional_bias_no_floating_atomics",
  };
}

template <StagedResidualGraphRequest StageRequest>
StagedResidualGraph<StageRequest>::ForwardResult
HipDeviceExecutor::staged_graph_forward(
    const StageRequest &request,
    const configuration::ExecutionConfiguration &execution_configuration) {
  using Stage = StagedResidualGraph<StageRequest>;
  admit_graph_execution(execution_configuration);
  auto execution = detail::execute_staged_graph_forward(request, context());
  const DeviceRouteEvidence route =
      route_evidence(execution_configuration,
                     std::string(Stage::forward_route().numeric_route),
                     std::string(Stage::forward_route().reduction_route),
                     KAMERTON_FP_CONTRACT);
  return publish_staged_forward(request, std::move(execution), route);
}

template DeviceResidualGraphForwardResult
HipDeviceExecutor::staged_graph_forward(
    const DeviceResidualGraphForwardRequest &,
    const configuration::ExecutionConfiguration &);
template DeviceInputProjectedResidualGraphForwardResult
HipDeviceExecutor::staged_graph_forward(
    const DeviceInputProjectedResidualGraphForwardRequest &,
    const configuration::ExecutionConfiguration &);
template DeviceFinalNormalizedResidualGraphForwardResult
HipDeviceExecutor::staged_graph_forward(
    const DeviceFinalNormalizedResidualGraphForwardRequest &,
    const configuration::ExecutionConfiguration &);
template DeviceOutputProjectedResidualGraphForwardResult
HipDeviceExecutor::staged_graph_forward(
    const DeviceOutputProjectedResidualGraphForwardRequest &,
    const configuration::ExecutionConfiguration &);

} // namespace kamerton::hip::backend
