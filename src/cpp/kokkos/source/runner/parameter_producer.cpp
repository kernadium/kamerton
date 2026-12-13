#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "producer/producer_report.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner::detail {
using namespace contracts::protocol::detail;
using artifacts::ArtifactPayload;
using contracts::protocol::ArtifactReference;
namespace {

[[noreturn]] void refuse_identity(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_artifact, message);
}

void require_reference_content(const ArtifactReference &actual,
                               const ArtifactReference &expected) {
  require_content(contracts::protocol::content_identity(actual), expected);
}

[[nodiscard]] engine::ParameterGenerationIdentity
updated_generation(const JsonObject &report) {
  constexpr ::kamerton::runner::ReportCountMessages count_messages{
      .role = "report count",
      .invalid_count = "report count must be a canonical unsigned decimal",
  };
  try {
    return engine::ParameterGenerationIdentity(
        ::kamerton::runner::validate_update_evidence_generation(
            report, report_provenance(report),
            {
                .missing_artifact =
                    "producer report does not carry the required explicit role",
                .content_mismatch = "producer content does not join the exact "
                                    "authenticated artifact",
                .update_count = count_messages,
                .train_count = count_messages,
            }));
  } catch (const RunnerError &error) {
    throw RunnerError(RunnerErrorCode::invalid_artifact, error.what());
  }
}

[[nodiscard]] engine::ParameterGenerationIdentity
reset_generation(const JsonObject &report, const ArtifactPayload &payload) {
  const auto &outputs = required(report, "outputs", "report");
  const auto event = ::kamerton::optimizer::representation::decode_event(
      payload.bytes(), payload.bytes().size(), payload.reference().sha256());
  const auto ledger = report_artifact(outputs, "next_neuron_reset_ledger");
  if (ledger.contract_id() != "kamerton:optimizer_state:1.0" ||
      ledger.media_type() != "application/json") {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "reset producer ledger format differs");
  }
  require_reference_content(payload.reference(),
                            report_artifact(outputs, "neuron_reset_event"));
  if (event.post_generation_ledger_sha256 != ledger.sha256()) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "reset producer event does not join its next ledger");
  }
  return engine::ParameterGenerationIdentity(
      event.post_parameter_generation_id);
}

[[nodiscard]] JsonValue
read_parameter_authority(std::span<const ArtifactPayload> inputs,
                         engine::InitializedEngine &owner,
                         bool consumes_training_state) {
  auto admitted = ::kamerton::runner::admit_parameter_producer_inputs(
      inputs, consumes_training_state, read_successful_report, refuse_identity);
  if (!admitted.has_value()) {
    return {.storage = nullptr};
  }
  const auto &report = require_object(admitted->document, "parameter producer");
  const auto &parameters =
      input_payload(inputs, "parameters", tensor_contract, tensor_media);
  const auto generation =
      admitted->reset_producer
          ? reset_generation(report, *admitted->reset_payload)
          : updated_generation(report);
  require_reference_content(
      parameters.reference(),
      report_artifact(required(report, "outputs", "report"),
                      "next_parameters"));
  const auto current = engine::dump_state(owner);
  const engine::EngineStateArtifact authority(
      parameters.bytes().size(), parameters.reference().sha256(), generation,
      current.artifact().parameter_fingerprint(), owner.model_configuration());
  engine::load_state(owner, parameters.bytes(), authority);
  return std::move(admitted->document);
}

} // namespace

JsonValue
admit_parameter_producer(std::span<const artifacts::ArtifactPayload> inputs,
                         engine::InitializedEngine &owner,
                         bool consumes_training_state) {
  return read_parameter_authority(inputs, owner, consumes_training_state);
}

} // namespace kamerton::kokkos::runner::detail
