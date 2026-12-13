#include "../device_storage/device_graph_cache.hpp"
#include "../residual_graph/residual_graph_forward_internal.hpp"
#include "../residual_graph/residual_graph_output_backward_work.hpp"

namespace kamerton::hip::backend::detail {
namespace {

struct GraphLossForwardExecution final {
  dtypes::OwnedTensor<float> loss;
  std::unique_ptr<DeviceGraphLossForwardState> state;
};

void refresh_training_batch(const DeviceGraphLossForwardRequest &request,
                            PreparedGraphLoss &prepared) {
  const auto require = [](const auto &view, const auto &descriptor) {
    require_contiguous_row_major_geometry(
        view.descriptor(), descriptor.shape(),
        "resident training workspace geometry differs");
  };
  auto &cached = prepared.graph;
  require_resident_graph_geometry(request.graph, cached);
  if (request.loss_identity ==
      configuration::LossIdentity::mean_squared_error) {
    auto *target =
        std::get_if<StagedMeanSquaredErrorGraphTarget>(&prepared.target);
    if (target == nullptr) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "resident loss identity differs");
    }
    const auto &view = std::get<dtypes::TensorView<float>>(request.target);
    require(view, target->descriptor);
    target->values = stage_physical_storage(view);
  } else {
    auto *target =
        std::get_if<StagedSoftmaxCrossEntropyGraphTarget>(&prepared.target);
    if (target == nullptr) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "resident loss identity differs");
    }
    const auto &view =
        std::get<dtypes::TensorView<std::uint32_t>>(request.target);
    require(view, target->descriptor);
    auto values = stage_physical_storage(view);
    for (const auto value : values) {
      if (value >= cached.output_projection.output_width) {
        throw kernels::KernelError(
            kernels::KernelErrorCode::class_index_out_of_range,
            "graph class index must be less than output width");
      }
    }
    target->values = std::move(values);
  }
  cached.graph.graph.projection.input =
      stage_physical_storage(request.graph.graph.graph.input);
}

void require_resident_parameter_layout(
    const DeviceGraphLossForwardRequest &request) {
  const auto require = [](const dtypes::TensorView<float> &view) {
    require_contiguous_row_major_view(
        view.descriptor(),
        "resident parameters require logical row-major storage");
  };
  const auto &graph = request.graph;
  require(graph.graph.graph.input_projection_weight);
  require(graph.graph.final_normalization_scale);
  require(graph.output_projection_weight);
  if (graph.output_projection_bias.has_value()) {
    require(*graph.output_projection_bias);
  }
  for (const auto &block : graph.graph.graph.blocks) {
    require(block.normalization_scale);
    require(block.up_projection_weight);
    require(block.gate_projection_weight);
    require(block.down_projection_weight);
  }
}

[[nodiscard]] std::unique_ptr<DeviceGraphLossForwardState>
make_loss_state(const PreparedGraphLoss &prepared, DeviceContext &context,
                std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState>
                    output_graph_state) {
  if (!output_graph_state) {
    output_graph_state = make_output_graph_state(prepared.graph, context);
  }
  return std::visit(
      [&](const auto &target) {
        return std::make_unique<DeviceGraphLossForwardState>(
            std::move(output_graph_state), target, context);
      },
      prepared.target);
}

void upload_graph_parameters(
    DeviceGraphLossForwardState &state,
    const DeviceGraphLossForwardRequest &request,
    const PreparedGraphLoss &prepared, DeviceContext &context,
    const DeviceResidentGraphViews *resident_parameters,
    HipOptimizerDevicePort &port) {
  if (context.compute_storage() == ComputeStorage::bfloat16) {
    require_resident_parameter_layout(request);
    resident_parameters =
        &state.masters().emplace(resident_parameters == nullptr
                                     ? admit_graph_masters(prepared.graph, port)
                                     : *resident_parameters);
  }
  if (resident_parameters != nullptr) {
    state.graph().upload_inputs(prepared.graph.graph.graph.projection,
                                *resident_parameters, port, context);
  } else {
    state.graph().upload_inputs(prepared.graph.graph.graph.projection,
                                prepared.graph.graph.graph.graph.parameters,
                                prepared.graph.graph.final_normalization,
                                prepared.graph.output_projection, context);
  }
  port.complete_parameter_copies();
}

struct ForwardDownloadOptions final {
  std::size_t block_count;
  bool graph_status;
  bool loss;
};

void finish_graph_loss_forward(DeviceGraphLossForwardState &state,
                               DeviceContext &context, std::span<float> loss,
                               ForwardDownloadOptions options) {
  std::array<std::uint32_t, 1U> projection_status{};
  std::vector<std::uint32_t> block_status(options.block_count);
  std::array<std::uint32_t, 1U> final_status{};
  std::array<std::uint32_t, 1U> output_status{};
  std::array<std::uint32_t, 1U> loss_status{};
  if (options.graph_status) {
    state.graph().download_status_chain(
        {
            .projection_status = projection_status,
            .block_status = block_status,
            .final_status = final_status,
            .output_status = output_status,
        },
        context);
  }
  if (options.loss) {
    state.download_forward(loss, loss_status, context);
  } else {
    state.download_forward_status(loss_status, context);
  }
  context.synchronize();
  require_clean_nonfinite_device_status(projection_status.front());
  require_clean_nonfinite_statuses(block_status);
  require_clean_nonfinite_device_status(final_status.front());
  require_clean_nonfinite_device_status(output_status.front());
  require_clean_nonfinite_device_status(loss_status.front());
  if (options.loss) {
    require_finite(loss);
  }
}

GraphLossForwardExecution execute_graph_loss_forward(
    const DeviceGraphLossForwardRequest &request, DeviceContext &context,
    const DeviceResidentGraphViews *resident_parameters,
    HipOptimizerDevicePort &port, ResidentGraphLossOwner *workspace,
    const tensorpack::TensorPack *restored_cache,
    ResidentGraphPredictionOwner *prediction, GraphLossReadback loss_readback) {
  std::optional<PreparedGraphLoss> local;
  auto &prepared = [&] -> PreparedGraphLoss & {
    if (workspace == nullptr) {
      return local.emplace(prepare_graph_loss(request));
    }
    if (workspace->prepared.has_value()) {
      return *workspace->prepared;
    }
    return workspace->prepared.emplace(prepare_graph_loss(request));
  }();
  if (workspace != nullptr) {
    refresh_training_batch(request, prepared);
  }
  if (resident_parameters != nullptr) {
    require_resident_parameter_layout(request);
  }
  const ::kamerton::configuration::TensorShape scalar_shape(
      std::array<std::uint64_t, 0U>{});
  std::vector<float> loss(1U);
  auto state = workspace == nullptr ? nullptr : std::move(workspace->forward);
  if (prediction != nullptr) {
    require_resident_graph_geometry(request.graph, prediction->prepared);
    if (prediction->graph && !prediction->graph->belongs_to(context)) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::stale_or_missing_activation_cache,
          "training prediction graph belongs to a foreign executor");
    }
    // Training overwrites compute stores and must invalidate any cached
    // prediction generation before its first launch, including failure paths.
    prediction->bound_parameters.reset();
  }
  if (!state) {
    state = make_loss_state(
        prepared, context,
        prediction == nullptr ? nullptr : std::move(prediction->graph));
  }
  upload_graph_parameters(*state, request, prepared, context,
                          resident_parameters, port);
  state->upload_target(prepared.target, context);
  if (restored_cache != nullptr) {
    DeviceGraphCacheCodec::restore(state->graph(), *restored_cache, context);
  } else {
    state->graph().execute_forward(
        prepared.graph.graph.graph.graph.compute_epsilon, context);
  }
  state->execute_forward(context);
  finish_graph_loss_forward(
      *state, context, loss,
      {
          .block_count = prepared.graph.graph.graph.graph.dimensions.size(),
          .graph_status = restored_cache == nullptr,
          .loss = loss_readback == GraphLossReadback::download,
      });
  return {
      .loss = dtypes::OwnedTensor<float>(std::move(loss), scalar_shape),
      .state = std::move(state),
  };
}

} // namespace
} // namespace kamerton::hip::backend::detail

namespace kamerton::hip::backend {

// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One graph loss owner validates resident or restored custody before execution and exact route publication; owner=CPP HIP
DeviceGraphLossForwardResult HipDeviceExecutor::graph_loss_forward(
    const DeviceGraphLossForwardRequest &request,
    const configuration::ExecutionConfiguration &execution_configuration,
    const DeviceResidentGraphViews *resident_parameters,
    DeviceResidentTrainingWorkspace *workspace,
    const tensorpack::TensorPack *restored_cache,
    GraphLossReadback loss_readback) {
  detail::require_graph_loss_target_kind_and_rank(request);
  admit_graph_execution(execution_configuration);
  if (restored_cache != nullptr &&
      (workspace != nullptr || resident_parameters != nullptr)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "persisted cache restoration cannot replace resident training state");
  }
  if (workspace != nullptr) {
    if (workspace->state_ && workspace->state_->prepared.has_value() &&
        resident_parameters == nullptr) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::stale_or_missing_activation_cache,
          "prepared training workspace requires current resident parameters");
    }
    if (workspace->state_ &&
        (workspace->state_.use_count() != 1 || !workspace->state_->forward ||
         !workspace->state_->forward->belongs_to(context()))) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::stale_or_missing_activation_cache,
          "resident training workspace is borrowed, incomplete, or foreign");
    }
    if (!workspace->state_) {
      workspace->state_ = std::make_shared<detail::ResidentGraphLossOwner>();
    }
  }
  auto execution = detail::execute_graph_loss_forward(
      request, context(), resident_parameters, optimizer_device_port(),
      workspace == nullptr ? nullptr : workspace->state_.get(), restored_cache,
      workspace == nullptr ? nullptr : workspace->prediction_.get(),
      loss_readback);
  const bool is_mse =
      request.loss_identity == configuration::LossIdentity::mean_squared_error;
  DeviceRouteEvidence route = route_evidence(
      execution_configuration,
      is_mse ? "graph_mean_squared_error_forward"
             : "graph_softmax_cross_entropy_forward",
      is_mse ? "ascending_graph_projections_fixed_binary_tree_256_rms_norm_"
               "output_projection_then_full_element_mean_no_floating_atomics"
             : "ascending_graph_projections_fixed_binary_tree_256_rms_norm_"
               "output_projection_then_output_width_max_exp_probability_and_"
               "batch_mean_no_floating_atomics",
      KAMERTON_FP_CONTRACT);
  if (restored_cache != nullptr) {
    route = route_evidence(
        execution_configuration,
        is_mse ? "cached_graph_mean_squared_error_loss"
               : "cached_graph_softmax_cross_entropy_loss",
        "restored_native_graph_stores_then_loss_only_no_graph_forward_replay",
        KAMERTON_FP_CONTRACT);
  }
  std::optional<contracts::TensorViewClass> bias_view_class;
  if (request.graph.output_projection_bias.has_value()) {
    bias_view_class.emplace(
        request.graph.output_projection_bias->descriptor().view_class());
  }
  const contracts::TensorViewClass target_view_class = std::visit(
      [](const auto &target) { return target.descriptor().view_class(); },
      request.target);
  DeviceGraphLossForwardResult result(
      detail::ForwardResultKey{},
      {
          .loss = std::move(execution.loss),
          .loss_identity = request.loss_identity,
          .views =
              {
                  .input_view_class =
                      request.graph.graph.graph.input.descriptor().view_class(),
                  .input_projection_weight_view_class =
                      request.graph.graph.graph.input_projection_weight
                          .descriptor()
                          .view_class(),
                  .final_normalization_scale_view_class =
                      request.graph.graph.final_normalization_scale.descriptor()
                          .view_class(),
                  .output_projection_weight_view_class =
                      request.graph.output_projection_weight.descriptor()
                          .view_class(),
                  .output_projection_bias_view_class = bias_view_class,
              },
          .target_view_class = target_view_class,
          .route = std::move(route),
      },
      std::move(execution.state));
  if (workspace != nullptr) {
    result.training_owner_ = workspace->state_;
  }
  return result;
}

float HipDeviceExecutor::download_resident_loss(
    const DeviceResidentTrainingWorkspace &workspace) {
  if (!workspace.state_ || !workspace.state_->forward ||
      !workspace.state_->forward->belongs_to(context())) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "resident training workspace has no completed step loss");
  }
  std::array<float, 1U> loss{};
  workspace.state_->forward->download_loss(loss, context());
  context().synchronize();
  detail::require_finite(loss);
  return loss.front();
}

} // namespace kamerton::hip::backend
