// One graph reverse keeps ordered cache consumption and gradient publication
// beside its native rule metadata; owner=CPP Kokkos
#include "kamerton/kokkos/engine/graph.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <map>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../backend/dense/dense_internal.hpp"
#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../compute/compute_tensor.hpp"
#include "../input_projection/input_projection_forward.hpp"
#include "graph_error_boundary.hpp"
#include "graph_internal.hpp"
#include "graph_output_projection.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/mean_squared_error_backward.hpp"
#include "kamerton/kokkos/backend/mean_squared_error_forward.hpp"
#include "kamerton/kokkos/backend/residual_backward.hpp"
#include "kamerton/kokkos/backend/residual_forward.hpp"
#include "kamerton/kokkos/backend/rms_norm_backward.hpp"
#include "kamerton/kokkos/backend/softmax_cross_entropy_backward.hpp"
#include "kamerton/kokkos/backend/swiglu_backward.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine {
namespace {

template <backend::DeviceComputeElement Element> struct DeviceGradient final {
  backend::DeviceStorage<Element> storage;
  ::kamerton::configuration::TensorShape shape;
};

template <backend::DeviceComputeElement Element> struct LossBackward final {
  backend::DeviceFloatStorage loss;
  DeviceGradient<Element> output_gradient;
};

template <backend::DeviceComputeElement Element>
struct GraphBackwardComponents final {
  backend::DeviceFloatStorage loss;
  backend::DeviceStorage<Element> input_gradient;
  ::kamerton::configuration::TensorShape input_gradient_shape;
  GradientRegistry gradient_registry;
};

using GradientMap = std::map<std::string, DeviceGradient<float>>;

[[nodiscard]] backend::DeviceTensorView
scalar_one(backend::DeviceFloatStorage &storage) {
  storage = backend::DeviceFloatStorage("kamerton_kokkos_loss_gradient", 1U);
  Kokkos::deep_copy(backend::DeviceExecutionSpace{}, storage, 1.0F);
  return detail::canonical_view(storage, ::kamerton::configuration::TensorShape(
                                             std::array<std::uint64_t, 0U>{}));
}

void validate_target(const configuration::ModelConfiguration &model,
                     const configuration::WorkloadConfiguration &workload,
                     const GraphTarget &target) {
  if (!workload.loss_identity().has_value()) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "backward requires workload loss_identity");
  }
  if (workload.loss_identity() ==
      configuration::LossIdentity::mean_squared_error) {
    const auto *regression = std::get_if<backend::DeviceTensorView>(&target);
    if (regression == nullptr ||
        regression->descriptor().shape().rank() != 2U ||
        regression->descriptor().shape().dimension(0U) !=
            static_cast<std::uint64_t>(workload.batch_size()) ||
        regression->descriptor().shape().dimension(1U) !=
            static_cast<std::uint64_t>(model.output_width())) {
      throw EngineError(EngineErrorCode::graph_operation_refused,
                        "mean-squared-error target differs from the model");
    }
    return;
  }
  const auto *class_index =
      std::get_if<backend::DeviceUInt32TensorView>(&target);
  if (class_index == nullptr ||
      class_index->descriptor().shape().rank() != 1U ||
      class_index->descriptor().shape().dimension(0U) !=
          static_cast<std::uint64_t>(workload.batch_size())) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "softmax-cross-entropy target differs from the model");
  }
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] LossBackward<Element>
execute_loss(const configuration::WorkloadConfiguration &workload,
             const detail::ForwardState<Element> &state,
             const GraphTarget &target) {
  backend::DeviceFloatStorage unit_gradient;
  const backend::DeviceTensorView loss_gradient = scalar_one(unit_gradient);
  if (workload.loss_identity() ==
      configuration::LossIdentity::mean_squared_error) {
    const auto &source_target = std::get<backend::DeviceTensorView>(target);
    const auto target_storage = detail::compute_storage<Element>(source_target);
    const auto target_view =
        detail::compute_view(source_target, target_storage);
    auto loss = backend::device_mean_squared_error_forward(
        detail::output_view(state.output_projection), target_view);
    const auto gradient =
        backend::device_mean_squared_error_backward(loss, loss_gradient);
    return LossBackward<Element>{
        .loss = loss.outputs().loss,
        .output_gradient =
            DeviceGradient<Element>{
                .storage = gradient.prediction_gradient(),
                .shape = gradient.prediction_gradient_shape(),
            },
    };
  }
  const auto &class_index = std::get<backend::DeviceUInt32TensorView>(target);
  auto loss = backend::device_softmax_cross_entropy_forward(
      detail::output_view(state.output_projection), class_index);
  const auto gradient = backend::device_softmax_cross_entropy_backward(
      loss, class_index, loss_gradient);
  return LossBackward<Element>{
      .loss = loss.outputs().loss,
      .output_gradient =
          DeviceGradient<Element>{
              .storage = gradient.logits_gradient(),
              .shape = gradient.logits_gradient_shape(),
          },
  };
}

void add_gradient(GradientMap &gradients, std::string canonical_name,
                  backend::DeviceFloatStorage storage,
                  ::kamerton::configuration::TensorShape shape) {
  if (!gradients
           .emplace(std::move(canonical_name),
                    DeviceGradient<float>{
                        .storage = std::move(storage),
                        .shape = shape,
                    })
           .second) {
    throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                      "graph produced a duplicate parameter gradient");
  }
}

[[nodiscard]] GradientRegistry
build_registry(const configuration::ModelConfiguration &model,
               const ParameterRegistry &parameters, GradientMap gradients,
               std::string_view batch_identity) {
  std::vector<GradientRegistryEntry> entries;
  entries.reserve(parameters.entries().size());
  for (const ParameterRegistryEntry &parameter : parameters.entries()) {
    const auto node = gradients.extract(parameter.canonical_name());
    if (node.empty() || node.mapped().shape != parameter.shape()) {
      throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                        "graph omitted or misshaped a parameter gradient");
    }
    entries.push_back(detail::GradientRegistryBuilder::entry(
        parameter.canonical_name(), std::move(node.mapped().storage),
        node.mapped().shape));
  }
  if (!gradients.empty()) {
    throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                      "graph produced an unknown parameter gradient");
  }
  return detail::GradientRegistryBuilder::registry(
      std::move(entries),
      ParameterGenerationIdentity(parameters.generation_identity().value()),
      std::string(batch_identity), model);
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] DeviceGradient<Element> reverse_output_projection(
    const configuration::ModelConfiguration &model,
    const detail::ComputeParameterRegistry<Element> &parameters,
    detail::ForwardState<Element> &state,
    const DeviceGradient<Element> &output_gradient, GradientMap &gradients,
    backend::DeviceProductWorkspace &workspace) {
  const backend::BasicDeviceTensorView<Element> normalized =
      detail::canonical_view(state.final_normalization.normalized(),
                             state.final_normalization.normalized_shape());
  const auto &weight = parameters.get("output_projection.weight");
  // GRAPH-001 backward_equations: d(normalized) = d(output) * weight;
  // d(weight) = d(output)^T * normalized. The bias branch also reduces
  // d(output).
  const backend::BasicDeviceTensorView<Element> gradient_view =
      detail::canonical_view(output_gradient.storage, output_gradient.shape);
  if (model.output_bias()) {
    auto result = backend::detail::dense_backward_with_workspace(
        normalized, weight.view(), gradient_view, workspace);
    add_gradient(gradients, "output_projection.weight",
                 std::move(result.weight_gradient),
                 result.weight_gradient_shape);
    add_gradient(gradients, "output_projection.bias",
                 std::move(result.bias_gradient), result.bias_gradient_shape);
    return DeviceGradient<Element>{
        .storage = std::move(result.input_gradient),
        .shape = result.input_gradient_shape,
    };
  }
  const auto result = detail::bias_free_projection_backward(
      normalized, weight.view(), gradient_view, workspace);
  add_gradient(gradients, "output_projection.weight",
               result.weight_gradient_result().result(),
               result.weight_gradient_result().shape());
  return DeviceGradient<Element>{
      .storage = result.input_gradient_result().result(),
      .shape = result.input_gradient_result().shape(),
  };
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] DeviceGradient<Element> reverse_final_normalization(
    const detail::ComputeParameterRegistry<Element> &parameters,
    detail::ForwardState<Element> &state,
    const DeviceGradient<Element> &normalized_gradient,
    GradientMap &gradients) {
  const auto &last_block =
      state.blocks.back().operation_results.residual_result();
  const backend::BasicDeviceTensorView<Element> residual_stream =
      detail::canonical_view(last_block.next_residual_stream(),
                             last_block.next_residual_stream_shape());
  const auto &scale = parameters.get("final_normalization.normalization_scale");
  const auto result = backend::device_rms_norm_backward(
      residual_stream, scale.view(),
      detail::canonical_view(normalized_gradient.storage,
                             normalized_gradient.shape),
      detail::canonical_view(
          state.final_normalization.inverse_root_mean_square(),
          state.final_normalization.inverse_root_mean_square_shape()));
  add_gradient(gradients, "final_normalization.normalization_scale",
               result.normalization_scale_gradient(),
               result.normalization_scale_gradient_shape());
  return DeviceGradient<Element>{
      .storage = result.input_gradient(),
      .shape = result.input_gradient_shape(),
  };
}

template <backend::DeviceComputeElement Element>
struct ProjectionGradients final {
  DeviceGradient<Element> normalized_gradient;
  DeviceGradient<float> up_projection_weight_gradient;
  DeviceGradient<float> gate_projection_weight_gradient;
};

template <backend::DeviceComputeElement Element>
[[nodiscard]] ProjectionGradients<Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: Up/gate roles have independent derivative KATs.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
reverse_up_and_gate(const detail::ComputeParameterRegistry<Element> &parameters,
                    detail::BlockForwardState<Element> &block,
                    const std::string &prefix,
                    const DeviceGradient<Element> &up_gradient,
                    const DeviceGradient<Element> &gate_gradient,
                    backend::DeviceProductWorkspace &workspace) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto &normalized = block.operation_results.normalization_result();
  const backend::BasicDeviceTensorView<Element> normalized_view =
      detail::canonical_view(normalized.normalized(),
                             normalized.normalized_shape());
  const auto up_projection_backward = detail::bias_free_projection_backward(
      normalized_view, parameters.get(prefix + "up_projection.weight").view(),
      detail::canonical_view(up_gradient.storage, up_gradient.shape),
      workspace);
  const auto gate_projection_backward = detail::bias_free_projection_backward(
      normalized_view, parameters.get(prefix + "gate_projection.weight").view(),
      detail::canonical_view(gate_gradient.storage, gate_gradient.shape),
      workspace);
  const auto combined = backend::device_residual_forward(
      detail::canonical_view(
          up_projection_backward.input_gradient_result().result(),
          up_projection_backward.input_gradient_result().shape()),
      detail::canonical_view(
          gate_projection_backward.input_gradient_result().result(),
          gate_projection_backward.input_gradient_result().shape()));
  return ProjectionGradients<Element>{
      .normalized_gradient =
          DeviceGradient<Element>{
              .storage = combined.next_residual_stream(),
              .shape = combined.next_residual_stream_shape(),
          },
      .up_projection_weight_gradient =
          DeviceGradient<float>{
              .storage =
                  up_projection_backward.weight_gradient_result().result(),
              .shape = up_projection_backward.weight_gradient_result().shape(),
          },
      .gate_projection_weight_gradient =
          DeviceGradient<float>{
              .storage =
                  gate_projection_backward.weight_gradient_result().result(),
              .shape =
                  gate_projection_backward.weight_gradient_result().shape(),
          },
  };
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] DeviceGradient<Element>
reverse_block(const detail::ComputeParameterRegistry<Element> &parameters,
              detail::BlockForwardState<Element> &block,
              const DeviceGradient<Element> &residual_gradient,
              GradientMap &gradients,
              backend::DeviceProductWorkspace &workspace) {
  const std::string prefix = detail::block_prefix(block.block_number);
  const auto residual =
      backend::device_residual_backward(detail::canonical_view(
          residual_gradient.storage, residual_gradient.shape));
  const auto &gated = block.operation_results.gated_activation_result();
  const auto down_projection_backward = detail::bias_free_projection_backward(
      detail::canonical_view(gated.outputs().gated_activation,
                             gated.outputs().gated_activation_shape),
      parameters.get(prefix + "down_projection.weight").view(),
      detail::canonical_view(residual.down_projection_gradient(),
                             residual.down_projection_gradient_shape()),
      workspace);
  const auto swiglu = backend::device_swiglu_backward(
      block.operation_results.gated_activation_result_for_backward(),
      detail::canonical_view(
          down_projection_backward.input_gradient_result().result(),
          down_projection_backward.input_gradient_result().shape()));
  ProjectionGradients<Element> projections =
      reverse_up_and_gate(parameters, block, prefix,
                          DeviceGradient<Element>{
                              .storage = swiglu.up_projection_gradient(),
                              .shape = swiglu.up_projection_gradient_shape(),
                          },
                          DeviceGradient<Element>{
                              .storage = swiglu.gate_projection_gradient(),
                              .shape = swiglu.gate_projection_gradient_shape(),
                          },
                          workspace);
  const auto &normalization = block.operation_results.normalization_result();
  const auto normalization_backward = backend::device_rms_norm_backward(
      block.residual_stream,
      parameters.get(prefix + "normalization_scale").view(),
      detail::canonical_view(projections.normalized_gradient.storage,
                             projections.normalized_gradient.shape),
      detail::canonical_view(normalization.inverse_root_mean_square(),
                             normalization.inverse_root_mean_square_shape()));
  const auto combined = backend::device_residual_forward(
      detail::canonical_view(residual.residual_stream_gradient(),
                             residual.residual_stream_gradient_shape()),
      detail::canonical_view(normalization_backward.input_gradient(),
                             normalization_backward.input_gradient_shape()));
  add_gradient(gradients, prefix + "normalization_scale",
               normalization_backward.normalization_scale_gradient(),
               normalization_backward.normalization_scale_gradient_shape());
  add_gradient(gradients, prefix + "up_projection.weight",
               std::move(projections.up_projection_weight_gradient.storage),
               projections.up_projection_weight_gradient.shape);
  add_gradient(gradients, prefix + "gate_projection.weight",
               std::move(projections.gate_projection_weight_gradient.storage),
               projections.gate_projection_weight_gradient.shape);
  add_gradient(gradients, prefix + "down_projection.weight",
               down_projection_backward.weight_gradient_result().result(),
               down_projection_backward.weight_gradient_result().shape());
  return DeviceGradient<Element>{
      .storage = combined.next_residual_stream(),
      .shape = combined.next_residual_stream_shape(),
  };
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] GraphBackwardComponents<Element>
execute_graph_backward(const configuration::ModelConfiguration &model,
                       const ParameterRegistry &master_parameters,
                       detail::ForwardState<Element> &state,
                       LossBackward<Element> loss,
                       std::string_view batch_identity,
                       backend::DeviceProductWorkspace &workspace) {
  const auto &parameters = state.parameters;
  backend::detail::ScopedDeferredStatusPhase deferred_phase(
      "kamerton_kokkos_graph_backward_status");
  GradientMap gradients;
  DeviceGradient<Element> const normalized_gradient = reverse_output_projection(
      model, parameters, state, loss.output_gradient, gradients, workspace);
  DeviceGradient<Element> residual_gradient = reverse_final_normalization(
      parameters, state, normalized_gradient, gradients);
  for (std::size_t remaining = state.blocks.size(); remaining > 0U;
       --remaining) {
    residual_gradient = reverse_block(parameters, state.blocks[remaining - 1U],
                                      residual_gradient, gradients, workspace);
  }
  const auto input_projection_backward = detail::bias_free_projection_backward(
      state.input, parameters.get("input_projection.weight").view(),
      detail::canonical_view(residual_gradient.storage,
                             residual_gradient.shape),
      workspace);
  deferred_phase.complete_and_validate(
      {
          .launch_error_context = "Kokkos graph backward completion",
          .completion_fence_label =
              "Kamerton ordinary graph-backward completion",
      },
      "execution Kokkos graph backward");
  add_gradient(gradients, "input_projection.weight",
               input_projection_backward.weight_gradient_result().result(),
               input_projection_backward.weight_gradient_result().shape());
  GradientRegistry registry = build_registry(
      model, master_parameters, std::move(gradients), batch_identity);
  return GraphBackwardComponents<Element>{
      std::move(loss.loss),
      input_projection_backward.input_gradient_result().result(),
      input_projection_backward.input_gradient_result().shape(),
      std::move(registry),
  };
}

} // namespace

GraphBackwardResult backward(InitializedEngine &engine,
                             const GraphForwardResult &forward_result,
                             const GraphTarget &target,
                             std::string_view batch_identity) {
  validate_target(engine.model_configuration(), engine.workload_configuration(),
                  target);
  if (!engine.forward_authority_ ||
      engine.forward_authority_.get() != forward_result.authority_.get() ||
      engine.forward_authority_->batch_identity() != batch_identity ||
      engine.forward_authority_->generation_identity() !=
          engine.parameter_generation_identity()) {
    throw EngineError(EngineErrorCode::stale_or_missing_activation_cache,
                      "backward authority does not match the engine state");
  }
  return detail::graph_error_boundary([&] {
    auto &workspace = engine.product_workspace();
    const backend::detail::ScopedSessionStoragePool storage_pool(workspace);
    const auto authority = engine.forward_authority_;
    return std::visit(
        [&](auto &state) -> GraphBackwardResult {
          auto loss =
              execute_loss(engine.workload_configuration(), state, target);
          // Retryable loss-input refusal leaves the engine's exact authority
          // live. Consumption commits before graph reverse arithmetic, as
          // before.
          engine.forward_authority_.reset();
          auto result = execute_graph_backward(
              engine.model_configuration(), engine.parameter_registry(), state,
              std::move(loss), batch_identity, workspace);
          return GraphBackwardResult(std::move(result.loss),
                                     std::move(result.input_gradient),
                                     std::move(result.input_gradient_shape),
                                     std::move(result.gradient_registry));
        },
        authority->state_for_backward());
  });
}

} // namespace kamerton::kokkos::engine
