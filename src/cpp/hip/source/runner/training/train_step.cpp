#include "../capability/capability_route.hpp"
#include "../runner_internal.hpp"
#include "training_internal.hpp"

#include <atomic>
#include <cstdint>
#include <span>
#include <string_view>

#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/hip/runner/publication.hpp"
#ifdef KAMERTON_HAS_HIP_DEVICE
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../backend/hip_device/hip_device_executor.hpp"
#include "../../backend/optimizer_device/optimizer_device_port.hpp"
#include "../../optimizer/device/device_step.hpp"
#endif

namespace kamerton::hip::runner::detail {
namespace {

#ifdef KAMERTON_HAS_HIP_DEVICE
[[nodiscard]] ::kamerton::artifacts::ArtifactPayload take_graph_output(
    std::vector<::kamerton::artifacts::ArtifactPayload> &graph_outputs,
    std::string_view name) {
  const auto found = std::ranges::find_if(graph_outputs, [&](const auto &item) {
    return item.reference().name() == name;
  });
  if (found == graph_outputs.end()) {
    throw std::logic_error("train-step graph phase omitted a declared output");
  }
  return std::move(*found);
}

/** The authenticated original input, target and freeze artifact content that
 * binds one optimizer transaction. */
[[nodiscard]] optimizer::OptimizerStepContentIdentities
step_content(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return {
      .input_sha256 = training_input(inputs, "input").reference().sha256(),
      .target_sha256 = training_input(inputs, "target").reference().sha256(),
      .freeze_selection_sha256 =
          training_input(inputs, "freeze_selection").reference().sha256(),
  };
}
#endif

[[nodiscard]] std::atomic<std::uint64_t> &device_entry_count() noexcept {
  static std::atomic<std::uint64_t> entries{0U};
  return entries;
}

} // namespace

std::uint64_t device_train_step_entries() noexcept {
  return device_entry_count().load();
}

bool train_step_has_unimplemented_features(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return backward_has_unimplemented_features(request);
}

void validate_train_step_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  const auto optional = optional_authority_input_count(request);
  const bool has_producer = has_parameter_producer_input(request);
  if (!configuration.workload_configuration().has_value() ||
      !configuration.workload_configuration()->loss_identity().has_value() ||
      !configuration.optimizer_configuration().has_value() ||
      request.inputs().size() != 8U + optional ||
      request.expected_outputs().size() != 7U) {
    usage("train-step requires a loss, optimizer, eight mandatory inputs and "
          "seven outputs");
  }
  constexpr std::string_view role_error =
      "train-step artifact type differs from its configured role";
  validate_request_role_inventories(
      request,
      [](std::string_view name) {
        if (name == "input" || name == "target") {
          return std::optional{tensor_contract_id};
        }
        return shared_training_input_contract(name, "freeze_selection");
      },
      {
          .unexpected_role =
              "train-step input inventory contains an unexpected role",
          .role_error = role_error,
          .has_producer = has_producer,
          .reset_history_error =
              "train-step reset history requires its parameter producer report",
      },
      [](std::string_view name) {
        if (name == "output" || name == "backward_output" ||
            name == "gradient_snapshot") {
          return std::optional{tensor_contract_id};
        }
        return next_state_output_contract(name);
      },
      "train-step output inventory contains an unexpected role");
  require_hipblaslt_backward_widths(configuration.model_configuration());
}

TrainStepArtifacts execute_train_step_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  // PROTOCOL-001 precedence: the request-local selection grammar first, then
  // artifact containers and complete state/generation/lineage joins, and only
  // then numerical work.
  auto [freeze, owner] = admit_validated_freeze_and_parameters(
      request, configuration, inputs, validate_train_step_request);
  const auto source_state =
      admit_producer_training_state(configuration, owner, inputs);
  require_device_route_capabilities(owner.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
  // Retained device forward/reverse keep parameters and gradients resident;
  // optimizer state is admitted once, updated through the ARCH-001 device port
  // into fresh candidates, and serialized in declaration order without adopting
  // before publication.
  device_entry_count().fetch_add(1U);
  backend::HipDeviceExecutor executor;
  auto phase = execute_device_graph_phase(request, configuration, inputs, owner,
                                          executor);
  auto &port = executor.optimizer_device_port();
  const auto &before = source_state.optimizer_state();
  const auto resident = optimizer::admit_state_on_device(
      configuration, owner.parameter_registry(), before, port);
  const auto frozen = optimizer::admit_freeze_selection_on_device(
      configuration.model_configuration(), freeze, port);
  const auto device_candidate = optimizer::apply_step_on_device(
      configuration, phase.views, resident, frozen, port);
  const auto published = optimizer::publish_device_step(
      configuration, step_content(inputs), owner.parameter_registry(), before,
      freeze, device_candidate, port);
  const auto &after = published.optimizer_state();
  if (after.cohort_ages().update_count() !=
      before.cohort_ages().update_count() + 1U) {
    throw std::logic_error("train-step update count must advance exactly once");
  }
  auto next = serialize_next_state(
      configuration, published.parameter_registry(),
      optimizer::OptimizerStateAndLedger(
          after, source_state.neuron_reset_generation_ledger()));
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    const auto &name = declaration.name();
    if (next_state_output_contract(name).has_value()) {
      outputs.emplace_back(declaration, take_next_state_member(next, name));
    } else {
      outputs.push_back(take_graph_output(phase.artifacts.outputs, name));
    }
  }
  auto evidence = update_evidence(request, outputs, before, after);
  return {
      .graph =
          {
              .outputs = std::move(outputs),
              .snapshot = std::move(phase.artifacts.snapshot),
          },
      .update_evidence = std::move(evidence),
      .source_configuration_sha256 = before.configuration_sha256(),
  };
#else
  static_cast<void>(freeze);
  static_cast<void>(source_state);
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}
} // namespace kamerton::hip::runner::detail
