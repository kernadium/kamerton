#include "phase_snapshot.hpp"

#include <utility>

#include "../producer/producer_report.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "producer_build.hpp"

namespace kamerton::kokkos::runner::detail {
namespace wire = contracts::protocol::detail;
namespace protocol = contracts::protocol;

JsonValue phase_snapshot(const protocol::RunnerRequest &request,
                         const engine::InitializedEngine &owner,
                         const artifacts::ArtifactPayload &payload,
                         SnapshotOrigin origin, SnapshotPhase phase) {
  const bool cache = phase == SnapshotPhase::forward_cache;
  if (cache == origin.target.has_value() || !build::committed) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "snapshot requires committed inputs and phase-correct target");
  }
  const auto configuration = admit_configuration(request);
  const auto state = engine::dump_state(owner);
  return artifacts::phase_snapshot_json({
      .request = &request,
      .configuration = &configuration,
      .parameter_generation_id = origin.generation.value(),
      .parameter_fingerprint_sha256 = state.artifact().parameter_fingerprint(),
      .payload = &payload,
      .input = std::move(origin.input),
      .target = std::move(origin.target),
      .producer_verb = origin.producer_verb,
      .producer = std::move(origin.producer),
      .forward_cache = cache,
  });
}

engine::ParameterGenerationIdentity admit_phase_snapshot(
    const protocol::RunnerRequest &request,
    const engine::InitializedEngine &owner,
    const artifacts::ArtifactPayload &payload, const JsonValue &snapshot,
    const protocol::ContentIdentity &input,
    std::optional<protocol::ContentIdentity> target, SnapshotPhase phase) {
  const auto &object = wire::require_object(snapshot, "phase snapshot");
  const auto &generation_text = wire::require_string(
      wire::required(object, "parameter_generation_id", "phase snapshot"),
      "parameter generation");
  const auto &identity = wire::require_object(
      wire::required(object, "snapshot_identity", "phase snapshot"),
      "snapshot identity");
  const auto &verb = wire::require_string(
      wire::required(identity, "producer_verb", "snapshot identity"),
      "producer verb");
  const bool cache = phase == SnapshotPhase::forward_cache;
  const bool valid_verb =
      cache ? (verb == "forward" || verb == "dump-activations")
            : (verb == "backward" || verb == "backward-from-cache" ||
               verb == "train-step");
  if (!wire::is_lower_sha256(generation_text) || !valid_verb) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "snapshot generation or producer verb is invalid");
  }
  engine::ParameterGenerationIdentity generation(generation_text);
  const auto expected = phase_snapshot(request, owner, payload,
                                       {
                                           .input = input,
                                           .target = std::move(target),
                                           .generation = generation,
                                           .producer_verb = verb,
                                           .producer = producer_identity(),
                                       },
                                       phase);
  // Exact canonical comparison closes every field and all independent policy,
  // configuration, execution, producer, content and physical inventory joins.
  if (wire::canonicalize_protocol_json(expected) !=
      wire::canonicalize_protocol_json(snapshot)) {
    throw RunnerError(
        RunnerErrorCode::invalid_artifact,
        "snapshot does not match this current build and exact artifacts");
  }
  return generation;
}

engine::ParameterGenerationIdentity admit_phase_snapshot_and_reload_parameters(
    engine::InitializedEngine &owner,
    const AdmittedSnapshotParametersRequest &admit) {
  const auto &snapshot_object =
      wire::require_object(*admit.snapshot, "snapshot");
  const auto &identity = wire::require_object(
      wire::required(snapshot_object, "snapshot_identity", "snapshot"),
      "snapshot identity");
  if (wire::canonicalize_protocol_json(
          wire::required(identity, "producer_verb", "snapshot identity")) !=
      wire::canonicalize_protocol_json(
          wire::required(*admit.report, "verb", "report"))) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      admit.mismatch_message);
  }
  const auto generation = admit_phase_snapshot(
      *admit.request, owner, *admit.payload, *admit.snapshot, admit.input,
      admit.target, admit.phase);
  const auto current = engine::dump_state(owner);
  engine::load_state(owner, admit.parameters->bytes(),
                     engine::EngineStateArtifact(
                         admit.parameters->bytes().size(),
                         admit.parameters->reference().sha256(), generation,
                         current.artifact().parameter_fingerprint(),
                         owner.model_configuration()));
  return generation;
}

PhaseSnapshotPayloads require_phase_snapshot_inputs(
    std::span<const artifacts::ArtifactPayload> inputs,
    const JsonObject &report, std::string_view output_role) {
  const auto &payload =
      input_payload(inputs, output_role, tensor_contract, tensor_media);
  const auto &parameters =
      input_payload(inputs, "parameters", tensor_contract, tensor_media);
  require_content(protocol::content_identity(parameters.reference()),
                  report_artifact(wire::required(report, "inputs", "report"),
                                  "parameters"));
  require_content(protocol::content_identity(payload.reference()),
                  report_artifact(wire::required(report, "outputs", "report"),
                                  output_role));
  return {.parameters = &parameters, .payload = &payload};
}

void append_backward_gradient_snapshot(
    ReportProvenance &provenance,
    BackwardGradientSnapshotRequest snapshot_request) {
  provenance.snapshots.push_back(
      phase_snapshot(*snapshot_request.request, *snapshot_request.owner,
                     *snapshot_request.payload,
                     {
                         .input = std::move(snapshot_request.input),
                         .target = std::move(snapshot_request.target),
                         .generation = std::move(snapshot_request.generation),
                         .producer_verb = snapshot_request.request->verb(),
                         .producer = std::move(snapshot_request.producer),
                     },
                     SnapshotPhase::backward_gradients));
}

} // namespace kamerton::kokkos::runner::detail
