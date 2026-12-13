#include "../nonfinite_device_status/prediction_readback_completion.hpp"
#include "residual_graph_forward_internal.hpp"
#include "residual_graph_output_backward_work.hpp"

namespace kamerton::hip::backend::detail::inline graph_forward_internal {

std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState>
make_output_graph_state(const PreparedOutputProjectedResidualGraph &prepared,
                        DeviceContext &context) {
  auto input = std::make_unique<DeviceInputProjectedResidualGraphForwardState>(
      prepared.graph.graph.projection, prepared.graph.graph.graph.parameters,
      prepared.graph.graph.graph.dimensions, context);
  auto final = std::make_unique<DeviceFinalNormalizedResidualGraphForwardState>(
      std::move(input), prepared.graph.final_normalization);
  return std::make_unique<DeviceOutputProjectedResidualGraphForwardState>(
      std::move(final), prepared.output_projection);
}

DeviceResidentGraphViews
admit_graph_masters(const PreparedOutputProjectedResidualGraph &graph,
                    HipOptimizerDevicePort &port) {
  const auto upload = [&](const std::vector<float> &values) {
    return port.upload_authenticated_state_view(
        {
            .element = optimizer::device_port::StorageElement::binary32,
            .element_count = values.size(),
        },
        std::as_bytes(std::span<const float>(values)));
  };
  std::vector<DeviceResidentBlockViews> blocks;
  blocks.reserve(graph.graph.graph.graph.parameters.size());
  for (const auto &block : graph.graph.graph.graph.parameters) {
    blocks.push_back({
        .normalization_scale = upload(block.normalization_scale),
        .up_projection_weight = upload(block.up_projection_weight),
        .gate_projection_weight = upload(block.gate_projection_weight),
        .down_projection_weight = upload(block.down_projection_weight),
    });
  }
  return {
      .input_projection_weight = upload(graph.graph.graph.projection.weight),
      .blocks = std::move(blocks),
      .final_normalization_scale =
          upload(graph.graph.final_normalization.scale),
      .output_projection_weight = upload(graph.output_projection.weight),
      .output_projection_bias =
          graph.output_projection.bias.has_value()
              ? std::optional(upload(*graph.output_projection.bias))
              : std::nullopt,
  };
}

void require_resident_graph_geometry(
    const DeviceOutputProjectedResidualGraphForwardRequest &graph,
    const PreparedOutputProjectedResidualGraph &cached) {
  const auto require = [](const auto &view, const auto &descriptor) {
    require_contiguous_row_major_geometry(
        view.descriptor(), descriptor.shape(),
        "resident graph workspace geometry differs");
  };
  require(graph.graph.graph.input,
          cached.graph.graph.projection.input_descriptor);
  require(graph.graph.graph.input_projection_weight,
          cached.graph.graph.projection.weight_descriptor);
  require(graph.graph.final_normalization_scale,
          cached.graph.final_normalization.descriptor);
  require(graph.output_projection_weight,
          cached.output_projection.weight_descriptor);
  if (graph.output_projection_bias.has_value() !=
          cached.output_projection.bias_descriptor.has_value() ||
      graph.graph.graph.blocks.size() !=
          cached.graph.graph.graph.parameters.size() ||
      require_compute_epsilon(graph.graph.graph.rms_epsilon) !=
          cached.graph.graph.graph.compute_epsilon) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "resident graph binding differs");
  }
  if (graph.output_projection_bias.has_value()) {
    require(*graph.output_projection_bias,
            *cached.output_projection.bias_descriptor);
  }
  for (std::size_t index = 0U; index < graph.graph.graph.blocks.size();
       ++index) {
    const auto &block = graph.graph.graph.blocks[index];
    const auto &bound = cached.graph.graph.graph.parameters[index];
    require(block.normalization_scale, bound.normalization_scale_descriptor);
    require(block.up_projection_weight, bound.up_weight_descriptor);
    require(block.gate_projection_weight, bound.gate_weight_descriptor);
    require(block.down_projection_weight, bound.down_weight_descriptor);
  }
}

} // namespace kamerton::hip::backend::detail::inline graph_forward_internal

namespace kamerton::hip::backend {
namespace {

[[nodiscard]] bool same_parameters(const DeviceResidentGraphViews &left,
                                   const DeviceResidentGraphViews &right) {
  const auto same = [](const auto &first, const auto &second) {
    return first.shape() == second.shape() &&
           &first.storage() == &second.storage();
  };
  if (!same(left.input_projection_weight, right.input_projection_weight) ||
      !same(left.final_normalization_scale, right.final_normalization_scale) ||
      !same(left.output_projection_weight, right.output_projection_weight) ||
      left.output_projection_bias.has_value() !=
          right.output_projection_bias.has_value() ||
      left.blocks.size() != right.blocks.size()) {
    return false;
  }
  if (left.output_projection_bias.has_value() &&
      !same(*left.output_projection_bias, *right.output_projection_bias)) {
    return false;
  }
  for (std::size_t index = 0U; index < left.blocks.size(); ++index) {
    const auto &first = left.blocks[index];
    const auto &second = right.blocks[index];
    if (!same(first.normalization_scale, second.normalization_scale) ||
        !same(first.up_projection_weight, second.up_projection_weight) ||
        !same(first.gate_projection_weight, second.gate_projection_weight) ||
        !same(first.down_projection_weight, second.down_projection_weight)) {
      return false;
    }
  }
  return true;
}

struct HipPredictionReadbackPort final {
  const detail::DeviceOutputProjectedResidualGraphForwardState *graph;
  detail::DeviceContext *context;

  void
  enqueue_download(const detail::PredictionReadbackBuffers &buffers) const {
    graph->download_forward(buffers.output,
                            {
                                .projection_status = buffers.projection_status,
                                .block_status = buffers.block_status,
                                .final_status = buffers.final_status,
                                .output_status = buffers.output_status,
                            },
                            *context);
  }

  void synchronize() const {
    context->synchronize(detail::StreamWaitKind::prediction_readback);
  }
};

[[nodiscard]] DeviceGraphOutputResult complete_prediction(
    const detail::DeviceOutputProjectedResidualGraphForwardState &graph,
    std::size_t block_count, detail::DeviceContext &context) {
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 2U>{graph.rows(), graph.output_width()});
  static_cast<void>(detail::native_extent(shape.checked_element_count(),
                                          "resident prediction output"));
  return {
      .output = detail::complete_prediction_readback(
          shape, block_count,
          HipPredictionReadbackPort{.graph = &graph, .context = &context}),
      .loss = std::nullopt,
  };
}
} // namespace

DeviceGraphOutputResult HipDeviceExecutor::graph_output_resident(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    const configuration::ExecutionConfiguration &execution,
    std::optional<DeviceResidentGraphViews> &parameters,
    DeviceResidentTrainingWorkspace &workspace) {
  admit_graph_execution(execution);
  if (workspace.state_ &&
      (workspace.state_.use_count() != 1 || !workspace.state_->forward ||
       !workspace.state_->forward->belongs_to(context()))) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "prediction requires unborrowed current graph custody");
  }
  if (!workspace.prediction_) {
    auto prepared = detail::prepare_output_projected_graph(request);
    auto graph = workspace.state_
                     ? nullptr
                     : detail::make_output_graph_state(prepared, context());
    workspace.prediction_ =
        std::make_shared<detail::ResidentGraphPredictionOwner>(
            detail::ResidentGraphPredictionOwner{
                .prepared = std::move(prepared),
                .graph = std::move(graph),
                .bound_parameters = std::nullopt,
            });
  }
  auto &prediction = *workspace.prediction_;
  detail::require_resident_graph_geometry(request, prediction.prepared);
  prediction.prepared.graph.graph.projection.input =
      detail::stage_physical_storage(request.graph.graph.input);
  if (!parameters.has_value()) {
    parameters = detail::admit_graph_masters(prediction.prepared,
                                             optimizer_device_port());
  }
  auto &graph =
      workspace.state_ ? workspace.state_->forward->graph() : *prediction.graph;
  if (!graph.belongs_to(context())) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "prediction graph belongs to a foreign executor");
  }
  if (!prediction.bound_parameters.has_value() ||
      !same_parameters(*prediction.bound_parameters, *parameters)) {
    graph.upload_inputs(prediction.prepared.graph.graph.projection, *parameters,
                        optimizer_device_port(), context());
    optimizer_device_port().complete_parameter_copies();
    prediction.bound_parameters = *parameters;
  } else {
    graph.graph().graph().upload_input(
        prediction.prepared.graph.graph.projection.input, context());
  }
  graph.execute_forward(prediction.prepared.graph.graph.graph.compute_epsilon,
                        context());
  auto result = complete_prediction(
      graph, prediction.prepared.graph.graph.graph.dimensions.size(),
      context());
  detail::release_output_only_staging(prediction.prepared);
  return result;
}

} // namespace kamerton::hip::backend
