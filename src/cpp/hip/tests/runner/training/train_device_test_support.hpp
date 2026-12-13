#pragma once

#include <filesystem>
#include <functional>
#include <span>
#include <variant>

#include "../../../source/optimizer/device/device_step.hpp"
#include "../../../source/runner/device/device_graph_views.hpp"
#include "../../backend/optimizer/device_step_test_support.hpp"
#include "kamerton/hip/engine/gradient_registry.hpp"
#include "train_step_test_support.hpp"

namespace kamerton::hip::runner::train_step_test_support {

using optimizer::device_step_test_support::apply_device_optimizer_step;

struct NativeDeviceStep final {
  float loss;
  optimizer::OptimizerStepCandidate candidate;
};

/** Decomposed native device graph and optimizer calls, not the train or
 * train-step orchestration under test. Each step publishes its state before
 * the next graph is admitted; the shipping train keeps intermediate state
 * resident. This is same-route composition parity, not a numerical oracle.
 * NUMERICS-001 permits route-local reductions; cross-route host scalar
 * comparison does not define required exact arithmetic. */
[[nodiscard]] inline NativeDeviceStep
native_device_step(const configuration::AdmittedConfiguration &configuration,
                   const engine::InitializedEngine &owner,
                   const dtypes::TensorView<float> &input,
                   const engine::GraphTarget &target,
                   const optimizer::OptimizerStepContentIdentities &content,
                   const optimizer::OptimizerState &state,
                   const optimizer::OptimizerFreezeSelection &selection) {
  const auto blocks = detail::device_blocks(owner);
  const backend::DeviceGraphLossForwardRequest request{
      .graph = detail::device_graph(owner, input, blocks),
      .loss_identity = owner.workload_configuration().loss_identity().value(),
      .target = std::visit(
          [](const auto &view) -> backend::DeviceGraphLossTarget {
            return view;
          },
          target)};
  backend::HipDeviceExecutor executor;
  auto forward =
      executor.graph_loss_forward(request, owner.execution_configuration());
  const float loss = forward.loss().values().front();
  auto graph = executor.graph_loss_backward_resident(
      forward, owner.execution_configuration());
  engine::test_support::expect(
      graph.route.runtime_architecture.starts_with("gfx1151") &&
          graph.route.layout_materialization_count == 0U &&
          graph.route.contraction_policy ==
              "provider_selected_matrix_contraction_project_"
              "elementwise_" KAMERTON_FP_CONTRACT,
      "native composition did not use the admitted gfx1151 ordinary route");
  optimizer::DeviceParameterGradientViews views;
  for (const auto &entry : owner.parameter_registry().entries()) {
    views.parameters.push_back(
        detail::resident_view(graph.parameters, entry.descriptor()));
    views.gradients.push_back(
        detail::resident_view(graph.gradients, entry.descriptor()));
  }
  auto &port = executor.optimizer_device_port();
  const auto resident = optimizer::admit_state_on_device(
      configuration, owner.parameter_registry(), state, port);
  const auto frozen = optimizer::admit_freeze_selection_on_device(
      configuration.model_configuration(), selection, port);
  const auto candidate = optimizer::apply_step_on_device(
      configuration, views, resident, frozen, port);
  return {loss, optimizer::publish_device_step(
                    configuration, content, owner.parameter_registry(), state,
                    selection, candidate, port)};
}

[[nodiscard]] inline std::function<std::filesystem::path()>
ordinary_train_step_producer(const TrainingCase &row) {
  return [row] {
    auto base = training_fixture(row);
    return process_test_support::run_process_case(
        "train-step", "train-step", train_step_request(base, row.bf16),
        base.inputs, 0, "train-step of the continuation fixture failed");
  };
}

} // namespace kamerton::hip::runner::train_step_test_support
