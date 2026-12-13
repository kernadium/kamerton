#include "training/training_internal.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/reset.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::hip::runner::detail {
namespace {

[[noreturn]] void refuse_identity(std::string_view message) {
  throw TrainingStateIdentityError(std::string(message));
}

void require_content(
    const ::kamerton::contracts::protocol::ArtifactReference &actual,
    const ::kamerton::contracts::protocol::ArtifactReference &expected) {
  // Callers select the explicit current/next role mapping; only the path and
  // that mapped role may differ. No filename supplies generation authority.
  if (actual.contract_id() != expected.contract_id() ||
      actual.media_type() != expected.media_type() ||
      actual.byte_count() != expected.byte_count() ||
      actual.sha256() != expected.sha256()) {
    throw TrainingStateIdentityError(
        "parameter producer content does not join its authenticated artifact");
  }
}

[[nodiscard]] engine::ParameterGenerationIdentity
updated_generation(const JsonObject &report) {
  try {
    return engine::ParameterGenerationIdentity(
        ::kamerton::runner::validate_update_evidence_generation(
            report, report_provenance(report)));
  } catch (const RunnerError &error) {
    if (error.code() == RunnerErrorCode::output_set_mismatch) {
      throw TrainingStateIdentityError(error.what());
    }
    throw;
  }
}

[[nodiscard]] engine::ParameterGenerationIdentity
reset_generation(const JsonObject &report,
                 const ::kamerton::artifacts::ArtifactPayload &payload) {
  const auto &outputs = required(report, "outputs", "report");
  const auto event = optimizer::load_reset_event(
      payload.bytes(),
      optimizer::PayloadIdentity(payload.bytes().size(),
                                 payload.reference().sha256()));
  const auto ledger = report_artifact(outputs, "next_neuron_reset_ledger");
  if (ledger.contract_id() != "kamerton:optimizer_state:1.0" ||
      ledger.media_type() != "application/json") {
    throw TrainingStateArtifactError("reset producer ledger format differs");
  }
  require_content(payload.reference(),
                  report_artifact(outputs, "neuron_reset_event"));
  if (event.post_generation_ledger_sha256() != ledger.sha256()) {
    throw TrainingStateIdentityError(
        "reset producer event does not join its next ledger");
  }
  return event.post_parameter_generation();
}

[[nodiscard]] JsonValue read_parameter_authority(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner, bool consumes_training_state) {
  auto admitted = ::kamerton::runner::admit_parameter_producer_inputs(
      inputs, consumes_training_state, read_successful_producer_report,
      refuse_identity);
  if (!admitted.has_value()) {
    return {.storage = nullptr};
  }
  const auto &report = ::kamerton::contracts::protocol::detail::require_object(
      admitted->document, "parameter producer");
  const auto &parameters = training_input(inputs, "parameters");
  const auto generation =
      admitted->reset_producer
          ? reset_generation(report, *admitted->reset_payload)
          : updated_generation(report);
  require_content(parameters.reference(),
                  report_artifact(required(report, "outputs", "report"),
                                  "next_parameters"));
  const engine::EngineStateArtifact authority(
      parameters.bytes().size(), parameters.reference().sha256(), generation,
      owner.parameter_registry().fingerprint_sha256());
  engine::load_state(owner, parameters.bytes(), authority);
  return std::move(admitted->document);
}

[[nodiscard]] JsonValue admit_parameter_authority(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner, bool consumes_training_state) {
  try {
    return with_training_artifact_errors<false>([&] {
      return read_parameter_authority(inputs, owner, consumes_training_state);
    });
  } catch (const optimizer::OptimizerError &error) {
    throw TrainingStateArtifactError(error.what());
  }
}

} // namespace

void admit_parameter_state_report(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner) {
  static_cast<void>(admit_parameter_authority(inputs, owner, false));
}

optimizer::OptimizerStateAndLedger admit_producer_training_state(
    const configuration::AdmittedConfiguration &configuration,
    engine::InitializedEngine &owner,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const bool has_producer = std::ranges::any_of(inputs, [](const auto &input) {
    return input.reference().name() == "parameter_state_report";
  });
  if (!has_producer) {
    return admit_initial_training_state(configuration,
                                        owner.parameter_registry(), inputs)
        .state;
  }
  const auto document = admit_parameter_authority(inputs, owner, true);
  // Decode current native state before content joins: malformed persisted
  // members remain format errors, not well-formed foreign identities.
  auto state = admit_snapshot_training_state(
      configuration, owner.parameter_registry(), inputs);
  const auto &report = require_object(document, "training producer");
  for (const std::string_view role : {
           "parameters",
           "optimizer_state",
           "optimizer_state_tensorpack",
           "neuron_reset_ledger",
       }) {
    require_content(training_input(inputs, role).reference(),
                    report_artifact(required(report, "outputs", "report"),
                                    "next_" + std::string(role)));
  }
  return state;
}

} // namespace kamerton::hip::runner::detail
