#include "training_request.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace {

constexpr std::array<std::string_view, 4U> state_roles{
    "parameters",
    "optimizer_state_tensorpack",
    "optimizer_state",
    "neuron_reset_ledger",
};

JsonValue state_side(std::span<const protocol::ArtifactReference> references,
                     std::string_view prefix,
                     const engine::ParameterGenerationIdentity &generation,
                     std::uint64_t count) {
  JsonObject object;
  for (const auto role : state_roles) {
    const auto name = std::string(prefix) + std::string(role);
    const auto found =
        std::ranges::find(references, name, &protocol::ArtifactReference::name);
    if (found == references.end()) {
      throw RunnerError(RunnerErrorCode::output_set_mismatch,
                        "update evidence needs every complete state member");
    }
    append(object, role,
           protocol::content_identity_json(protocol::content_identity(*found)));
  }
  append(object, "parameter_generation_id", {.storage = generation.value()});
  append(object, "update_count", {.storage = std::to_string(count)});
  return {.storage = std::move(object)};
}

} // namespace

std::vector<artifacts::ArtifactPayload>
next_state_payloads(const protocol::RunnerRequest &request,
                    const configuration::AdmittedConfiguration &configuration,
                    const engine::InitializedEngine &owner,
                    const optimizer::OptimizerState &state,
                    const optimizer::NeuronResetLedgerState &ledger) {
  const auto parameters = engine::dump_state(owner);
  auto checkpoint = optimizer::dump_checkpoint(
      configuration, owner.parameter_registry(), state, ledger);
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "next_parameters") {
      outputs.emplace_back(declaration,
                           std::vector<std::byte>{parameters.bytes().begin(),
                                                  parameters.bytes().end()});
    } else if (declaration.name() == "next_optimizer_state") {
      outputs.emplace_back(declaration, std::move(checkpoint.descriptor_bytes));
    } else if (declaration.name() == "next_optimizer_state_tensorpack") {
      outputs.emplace_back(declaration,
                           std::move(checkpoint.state_tensorpack_bytes));
    } else if (declaration.name() == "next_neuron_reset_ledger") {
      outputs.emplace_back(
          declaration,
          std::move(checkpoint.neuron_reset_generation_ledger_bytes));
    }
  }
  return outputs;
}

JsonValue state_update_evidence(
    const protocol::RunnerRequest &request,
    std::span<const artifacts::ArtifactPayload> outputs,
    const engine::ParameterGenerationIdentity &before_generation,
    std::uint64_t before_count, const optimizer::OptimizerState &after) {
  std::vector<protocol::ArtifactReference> references;
  for (const auto &payload : outputs) {
    references.push_back(payload.reference());
  }
  const auto freeze = std::ranges::find(request.inputs(), "freeze_selection",
                                        &protocol::ArtifactReference::name);
  if (freeze == request.inputs().end()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "optimizer evidence is missing its freeze selection");
  }
  JsonObject evidence;
  append(evidence, "before",
         state_side(request.inputs(), "", before_generation, before_count));
  append(evidence, "after",
         state_side(references, "next_", after.parameter_generation_identity(),
                    after.cohort_ages().update_count()));
  append(evidence, "freeze_selection_artifact_identity",
         protocol::content_identity_json(protocol::content_identity(*freeze)));
  return {.storage = std::move(evidence)};
}

AdmittedFreeze
admit_freeze_with_identity(std::span<const artifacts::ArtifactPayload> inputs,
                           const configuration::ModelConfiguration &model) {
  const auto &payload =
      input_payload(inputs, "freeze_selection",
                    protocol::engine_protocol_contract_id, "application/json");
  return {
      .selection = admit_freeze(payload, model),
      .identity = protocol::content_identity(payload.reference()),
  };
}

std::vector<artifacts::ArtifactPayload> apply_and_collect_state_payloads(
    const OptimizerStepApplyRequest &step_request) {
  const auto identity =
      transaction_identity(*step_request.configuration, step_request.input,
                           step_request.target, step_request.freeze_identity);
  auto candidate = optimizer::apply_step(
      step_request.configuration->model_configuration(),
      *step_request.optimizer, step_request.source->owner.parameter_registry(),
      *step_request.gradients, step_request.source->checkpoint.optimizer_state,
      *step_request.freeze, identity);
  static_cast<void>(adopt_optimizer_candidate(
      step_request.source->owner,
      step_request.source->checkpoint.optimizer_state, std::move(candidate)));
  return next_state_payloads(*step_request.request, *step_request.configuration,
                             step_request.source->owner,
                             step_request.source->checkpoint.optimizer_state,
                             step_request.source->checkpoint.ledger_state);
}

ExecutionResult
complete_optimizer_update_result(CompletedOptimizerUpdateRequest completed) {
  completed.provenance.update_evidence = state_update_evidence(
      *completed.request, completed.outputs, completed.before_generation,
      completed.before_count, completed.source->checkpoint.optimizer_state);
  completed.provenance.source_state_configuration_sha256.storage =
      completed.source->checkpoint.source_configuration_sha256;
  return completed_result(*completed.request, std::move(completed.outputs),
                          std::move(completed.provenance));
}

} // namespace kamerton::kokkos::runner::detail
