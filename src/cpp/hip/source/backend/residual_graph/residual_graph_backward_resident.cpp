#include "residual_graph_output_backward_work.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hip::backend::detail {
namespace {

struct ResidentGraphLossExecution final {
  std::shared_ptr<const ResidentGraphLossOwner> owner;
  std::optional<dtypes::OwnedTensor<float>> prediction;
  std::optional<dtypes::OwnedTensor<float>> input_gradient;
  configuration::LossIdentity loss_identity;
};

ResidentGraphLossExecution execute_graph_loss_backward_resident(
    std::unique_ptr<DeviceGraphLossForwardState> &state, DeviceContext &context,
    bool publish_graph = true,
    std::shared_ptr<ResidentGraphLossOwner> owner = nullptr) {
  if (!state || !state->belongs_to(context)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "graph loss cache is missing, consumed, or foreign");
  }
  const configuration::LossIdentity loss_identity = state->loss_identity();
  GraphLossOutputGradient output_gradient(*state);
  const auto &output_shape = output_gradient.output_shape();
  std::vector<float> prediction(
      element_count(output_shape, "graph loss prediction"));
  if (!owner) {
    owner = std::make_shared<ResidentGraphLossOwner>();
  }
  if (!owner->backward) {
    owner->backward =
        std::make_unique<OutputProjectedResidualGraphBackwardWork>(
            state->graph());
  }
  owner->forward = std::move(state);
  std::array<std::uint32_t, 1U> loss_status{};
  // Publication: the retained forward's prediction, read before the reverse.
  if (publish_graph) {
    owner->forward->graph().download_output(prediction, context);
  }
  output_gradient.reverse(*owner->forward, *owner->backward, context);
  owner->forward->download_backward_status(loss_status, context);
  owner->backward->download_resident(owner->forward->graph(), context,
                                     publish_graph);
  context.synchronize();
  require_clean_nonfinite_device_status(loss_status.front());
  owner->backward->require_clean_status();
  std::optional<dtypes::OwnedTensor<float>> input_gradient;
  std::optional<dtypes::OwnedTensor<float>> published_prediction;
  if (publish_graph) {
    require_finite(prediction);
    input_gradient.emplace(
        owner->backward->graph_work().graph_work().publish_input_gradient());
    published_prediction.emplace(std::move(prediction), output_shape);
  }
  return {
      .owner = std::move(owner),
      .prediction = std::move(published_prediction),
      .input_gradient = std::move(input_gradient),
      .loss_identity = loss_identity,
  };
}

/** Borrows one retained row-major matrix, refusing any other layout. */
[[nodiscard]] optimizer::device_port::DeviceView
borrowed_matrix(HipOptimizerDevicePort &port, DeviceMatrixView view,
                std::uint64_t rows, std::uint64_t columns,
                const std::shared_ptr<const void> &owner) {
  if (view.offset != 0U || view.column_stride != 1U ||
      view.row_stride != columns ||
      view.values.storage() != ComputeStorage::binary32) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::invalid_extent,
        "a resident parameter is not stored in logical row-major order");
  }
  return port.borrow_binary32(static_cast<const float *>(view.values.raw()),
                              rows * columns, owner);
}

[[nodiscard]] optimizer::device_port::DeviceView
borrowed_vector(HipOptimizerDevicePort &port, DeviceVectorView view,
                std::uint64_t count, const std::shared_ptr<const void> &owner) {
  if (view.offset != 0U || view.stride != 1U ||
      view.values.storage() != ComputeStorage::binary32) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "a resident parameter is not stored contiguously");
  }
  return port.borrow_binary32(static_cast<const float *>(view.values.raw()),
                              count, owner);
}

/** The forward's parameter buffers, shared with the optimizer. */
[[nodiscard]] DeviceResidentGraphViews resident_parameters(
    HipOptimizerDevicePort &port,
    const std::shared_ptr<const ResidentGraphLossOwner> &owner) {
  const auto &masters = owner->forward->masters();
  if (masters.has_value()) {
    return *masters;
  }
  auto &output_head = owner->forward->graph();
  auto &final_normalized = output_head.graph();
  auto &input_projected = final_normalized.graph();
  auto &residual = input_projected.graph();
  const std::shared_ptr<const void> keep = owner;
  std::vector<DeviceResidentBlockViews> blocks;
  for (std::size_t block = 0U; block < residual.block_count(); ++block) {
    const auto &cache = residual.activation_cache(block);
    const auto &dimensions = cache.dimensions();
    const auto &parameters = cache.parameters();
    blocks.push_back({
        .normalization_scale = borrowed_vector(
            port, parameters.normalization_scale, dimensions.model_width, keep),
        .up_projection_weight = borrowed_matrix(
            port, parameters.up_projection_weight,
            dimensions.intermediate_width, dimensions.model_width, keep),
        .gate_projection_weight = borrowed_matrix(
            port, parameters.gate_projection_weight,
            dimensions.intermediate_width, dimensions.model_width, keep),
        .down_projection_weight = borrowed_matrix(
            port, parameters.down_projection_weight, dimensions.model_width,
            dimensions.intermediate_width, keep),
    });
  }
  const auto bias = output_head.bias();
  return {
      .input_projection_weight = borrowed_matrix(
          port, input_projected.weight(), input_projected.model_width(),
          input_projected.input_width(), keep),
      .blocks = std::move(blocks),
      .final_normalization_scale =
          borrowed_vector(port, final_normalized.normalization_scale(),
                          final_normalized.width(), keep),
      .output_projection_weight = borrowed_matrix(
          port, output_head.weight(), output_head.output_width(),
          output_head.model_width(), keep),
      .output_projection_bias =
          bias.has_value() ? std::optional(borrowed_vector(
                                 port, *bias, output_head.output_width(), keep))
                           : std::nullopt,
  };
}

/** The reverse's parameter gradients, never downloaded by this route. */
[[nodiscard]] DeviceResidentGraphViews
resident_gradients(HipOptimizerDevicePort &port,
                   const std::shared_ptr<const ResidentGraphLossOwner> &owner) {
  auto &output_head = owner->forward->graph();
  auto &final_normalized = output_head.graph();
  auto &input_projected = final_normalized.graph();
  auto &residual = input_projected.graph();
  auto &final_work = owner->backward->graph_work();
  const auto &input_work = final_work.graph_work();
  const std::shared_ptr<const void> keep = owner;
  std::vector<DeviceResidentBlockViews> blocks;
  for (std::size_t block = 0U; block < residual.block_count(); ++block) {
    const auto &dimensions = residual.activation_cache(block).dimensions();
    const auto gradients = input_work.graph_work().block_gradients(block);
    const auto matrix = static_cast<std::uint64_t>(dimensions.model_width) *
                        dimensions.intermediate_width;
    blocks.push_back({
        .normalization_scale = port.borrow_binary32(
            gradients.normalization_scale, dimensions.model_width, keep),
        .up_projection_weight =
            port.borrow_binary32(gradients.up_projection_weight, matrix, keep),
        .gate_projection_weight = port.borrow_binary32(
            gradients.gate_projection_weight, matrix, keep),
        .down_projection_weight = port.borrow_binary32(
            gradients.down_projection_weight, matrix, keep),
    });
  }
  const auto *bias = owner->backward->output_head().bias_gradient();
  return {
      .input_projection_weight = port.borrow_binary32(
          input_work.weight_gradient(),
          static_cast<std::uint64_t>(input_projected.model_width()) *
              input_projected.input_width(),
          keep),
      .blocks = std::move(blocks),
      .final_normalization_scale = port.borrow_binary32(
          final_work.final_scale_gradient(), final_normalized.width(), keep),
      .output_projection_weight = port.borrow_binary32(
          owner->backward->output_head().weight_gradient(),
          static_cast<std::uint64_t>(output_head.output_width()) *
              output_head.model_width(),
          keep),
      .output_projection_bias =
          bias == nullptr ? std::nullopt
                          : std::optional(port.borrow_binary32(
                                bias, output_head.output_width(), keep)),
  };
}

} // namespace

} // namespace kamerton::hip::backend::detail

namespace kamerton::hip::backend {

DeviceResidentGraphStep HipDeviceExecutor::graph_loss_backward_resident(
    DeviceGraphLossForwardResult &forward_result,
    const configuration::ExecutionConfiguration &execution_configuration) {
  admit_graph_execution(execution_configuration);
  auto &state = forward_result.retained_state();
  if (!state || !state->belongs_to(context())) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "graph loss cache is missing, consumed, or foreign");
  }
  const bool is_mse =
      state->loss_identity() == configuration::LossIdentity::mean_squared_error;
  DeviceRouteEvidence route = route_evidence(
      execution_configuration,
      is_mse ? "graph_mean_squared_error_backward_resident_gradients"
             : "graph_softmax_cross_entropy_backward_resident_gradients",
      is_mse ? "direct_full_element_mean_loss_then_ascending_output_head_final_"
               "rms_block_and_input_projection_gradients_no_floating_atomics"
             : "direct_probability_minus_one_hot_batch_mean_then_ascending_"
               "output_head_final_rms_block_and_input_projection_gradients_no_"
               "floating_atomics",
      KAMERTON_FP_CONTRACT);
  auto execution =
      detail::execute_graph_loss_backward_resident(state, context());
  if (!execution.prediction.has_value() ||
      !execution.input_gradient.has_value()) {
    throw std::logic_error(
        "published resident reverse omitted its graph outputs");
  }
  auto &port = optimizer_device_port();
  return {
      .prediction = std::move(execution.prediction).value(),
      .input_gradient = std::move(execution.input_gradient).value(),
      .parameters = detail::resident_parameters(port, execution.owner),
      .gradients = detail::resident_gradients(port, execution.owner),
      .loss_identity = execution.loss_identity,
      .route = std::move(route),
  };
}

DeviceResidentTrainingGradients HipDeviceExecutor::graph_loss_backward_training(
    DeviceGraphLossForwardResult &forward_result,
    const configuration::ExecutionConfiguration &execution_configuration,
    DeviceResidentTrainingWorkspace *workspace) {
  if (workspace != nullptr &&
      (!workspace->state_ ||
       forward_result.training_owner_.lock() != workspace->state_)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "resident reverse is foreign to its workspace");
  }
  admit_graph_execution(execution_configuration);
  const auto execution = detail::execute_graph_loss_backward_resident(
      forward_result.retained_state(), context(), false,
      workspace == nullptr ? nullptr : workspace->state_);
  auto &port = optimizer_device_port();
  return {
      .parameters = detail::resident_parameters(port, execution.owner),
      .gradients = detail::resident_gradients(port, execution.owner),
  };
}

} // namespace kamerton::hip::backend
