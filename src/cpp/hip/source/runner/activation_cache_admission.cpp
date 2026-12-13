#include "training/training_internal.hpp"

#include <array>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/hip/engine/state.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::runner::detail {
namespace {

const std::string &text(const JsonObject &object, std::string_view name) {
  return require_string(required(object, name, "cache authority"), name);
}

void same(const JsonValue &actual, const JsonValue &expected) {
  if (canonicalize_protocol_json(actual) !=
      canonicalize_protocol_json(expected)) {
    throw TrainingStateIdentityError("activation cache identity differs from "
                                     "its authenticated producer or consumer");
  }
}

const JsonValue &cache_snapshot(const JsonObject &report) {
  const auto &provenance = report_provenance(report);
  const auto &snapshots = require_array(
      required(provenance, "snapshots", "provenance"), "snapshots");
  for (const auto &snapshot : snapshots) {
    validate_phase_snapshot(snapshot, report);
  }
  if (snapshots.size() != 1U) {
    throw TrainingStateIdentityError(
        "forward must supply exactly one cache authority");
  }
  const auto &snapshot = require_object(snapshots.front(), "snapshot");
  const auto &phase = require_object(
      required(snapshot, "snapshot_identity", "snapshot"), "phase");
  if (text(phase, "type") != "activation_cache_v1") {
    throw TrainingStateIdentityError(
        "forward did not supply a native activation cache");
  }
  return snapshots.front();
}

AuthenticatedCacheArtifact
read_cache(const ::kamerton::contracts::protocol::RunnerRequest &request,
           std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  constexpr std::array verbs{std::string_view{"forward"}};
  const auto document = read_successful_producer_report(
      training_input(inputs, "activation_cache_report"), verbs);
  const auto &report = require_object(document, "forward producer report");
  const auto &snapshot_value = cache_snapshot(report);
  const auto &snapshot = require_object(snapshot_value, "cache snapshot");
  require_snapshot_execution_matches(
      report, request, snapshot,
      {
          .identity_mismatch = "activation cache identity differs from "
                               "its authenticated producer or consumer",
          .execution_mismatch = "cache producer and consumer execution differ",
      });
  // A cache is private to its implementation/build, unlike portable gradients.
  // Producer identity contains no request path/id or invocation spelling.
  same(required(snapshot, "producer_identity", "snapshot"),
       producer_identity());
  const auto &payload = training_input(inputs, "activation_cache");
  same(content_identity(payload.reference()),
       content_identity(report_artifact(required(report, "outputs", "report"),
                                        "activation_cache")));
  const auto &original_inputs = require_array(
      required(snapshot, "input_artifact_identities", "snapshot"), "inputs");
  if (original_inputs.size() != 1U) {
    throw TrainingStateArtifactError(
        "native forward cache requires exactly one source input");
  }
  auto input = report_artifact(required(report, "inputs", "report"), "input");
  same(original_inputs.front(), content_identity(input));
  const auto generation = engine::ParameterGenerationIdentity(
      text(snapshot, "parameter_generation_id"));
  const auto configuration = admit_configuration(request);
  const auto &workload = configuration.workload_configuration();
  if (!workload.has_value()) {
    throw TrainingStateIdentityError("cache requires an admitted workload");
  }
  auto pack = tensorpack::read_tensor_pack(
      payload.bytes(), payload.reference().sha256(),
      engine::activation_cache_resource_budget(
          configuration.model_configuration(), *workload));
  same(snapshot_value,
       republished_cache_snapshot_identity(
           request, text(snapshot, "parameter_fingerprint_sha256"), payload,
           {
               .input = input,
               .target = std::nullopt,
               .generation = generation,
               .producer_verb = "forward",
               .producer = producer_identity(),
           }));
  return {
      .snapshot =
          parse_protocol_json(canonicalize_protocol_json(snapshot_value)),
      .parameters =
          report_artifact(required(report, "inputs", "report"), "parameters"),
      .input = std::move(input),
      .tensors = std::move(pack),
  };
}

AdmittedActivationCache
restore(const ::kamerton::contracts::protocol::RunnerRequest &request,
        std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
        engine::InitializedEngine &owner) {
  auto admitted = read_cache(request, inputs);
  const auto &snapshot = require_object(admitted.snapshot, "cache snapshot");
  const auto &parameters = training_input(inputs, "parameters");
  same(content_identity(parameters.reference()),
       content_identity(admitted.parameters));
  if (text(snapshot, "parameter_fingerprint_sha256") !=
      owner.parameter_registry().fingerprint_sha256()) {
    throw TrainingStateIdentityError(
        "cache parameter fingerprint differs from explicit parameters");
  }
  const auto generation = engine::ParameterGenerationIdentity(
      text(snapshot, "parameter_generation_id"));
  const engine::EngineStateArtifact authority(
      parameters.bytes().size(), parameters.reference().sha256(), generation,
      text(snapshot, "parameter_fingerprint_sha256"));
  engine::load_state(owner, parameters.bytes(), authority);
  engine::validate_activation_cache(owner, admitted.tensors, generation,
                                    admitted.input.sha256());
  return {
      .input = std::move(admitted.input),
      .tensors = std::move(admitted.tensors),
  };
}

} // namespace

AuthenticatedCacheArtifact authenticate_cache_artifact(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return with_training_artifact_errors(
      [&] { return read_cache(request, inputs); });
}

AdmittedActivationCache admit_activation_cache(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner) {
  return with_training_artifact_errors(
      [&] { return restore(request, inputs, owner); });
}

} // namespace kamerton::hip::runner::detail
