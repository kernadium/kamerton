#include "../training/training_internal.hpp"

#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

#include "kamerton/hip/engine/state.hpp"
#include "kamerton/runner/train_provenance.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::runner::detail {
namespace {

[[nodiscard]] const std::string &text(const JsonObject &object,
                                      std::string_view field) {
  return require_string(required(object, field, "snapshot authority"), field);
}

void require_equal(const JsonValue &actual, const JsonValue &expected) {
  if (canonicalize_protocol_json(actual) !=
      canonicalize_protocol_json(expected)) {
    throw TrainingStateIdentityError(
        "gradient snapshot authority differs from authenticated inputs");
  }
}

[[nodiscard]] const JsonValue &gradient_record(const JsonObject &report) {
  const auto &provenance = report_provenance(report);
  const JsonValue *selected = nullptr;
  for (const auto &snapshot : require_array(
           required(provenance, "snapshots", "provenance"), "snapshots")) {
    validate_phase_snapshot(snapshot, report);
    const auto &object = require_object(snapshot, "snapshot");
    const auto &phase = require_object(
        required(object, "snapshot_identity", "snapshot"), "phase");
    if (text(phase, "type") == "activation_cache_v1") {
      throw TrainingStateIdentityError(
          "gradient producer contains a forward cache authority");
    }
    if (text(phase, "type") == "gradient_snapshot_v1") {
      if (selected != nullptr) {
        throw TrainingStateIdentityError(
            "producer repeats its gradient authority");
      }
      selected = &snapshot;
    }
  }
  if (selected == nullptr) {
    throw TrainingStateIdentityError("producer has no gradient authority");
  }
  return *selected;
}

void require_graph_tensor(
    const ::kamerton::contracts::protocol::ArtifactReference &reference,
    std::string_view role) {
  if (reference.name() != role) {
    throw TrainingStateIdentityError("snapshot source role differs");
  }
  require_role_contract(
      reference,
      {
          .message =
              "snapshot source identity has an invalid role or tensor format",
      });
}

[[nodiscard]] GradientSnapshotOrigin phase_origin(const JsonObject &report,
                                                  const JsonObject &snapshot) {
  const auto &first_input =
      ::kamerton::runner::require_single_gradient_phase_input(
          snapshot, "phase inputs", [] {
            return TrainingStateArtifactError(
                "gradient phase requires exactly one original input");
          });
  const auto &verb = text(report, "verb");
  auto input =
      verb == "backward-from-cache"
          ? parse_content_identity(first_input)
          : report_artifact(required(report, "inputs", "report"), "input");
  auto target = report_artifact(required(report, "inputs", "report"), "target");
  require_graph_tensor(input, "input");
  require_graph_tensor(target, "target");
  return {
      .input = std::move(input),
      .target = std::move(target),
      .generation = engine::ParameterGenerationIdentity(
          text(snapshot, "parameter_generation_id")),
      .producer_verb = verb,
      .producer = parse_protocol_json(canonicalize_protocol_json(
          required(snapshot, "producer_identity", "snapshot"))),
  };
}

} // namespace

AdmittedGradientSnapshot admit_gradient_snapshot(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner) {
  return with_training_artifact_errors([&] {
    const auto document = read_successful_producer_report(
        training_input(inputs, "gradient_snapshot_report"),
        ::kamerton::runner::gradient_snapshot_producer_verbs);
    const auto &report = require_object(document, "gradient producer report");
    const auto &snapshot_value = gradient_record(report);
    const auto &snapshot = require_object(snapshot_value, "gradient snapshot");
    require_snapshot_execution_matches(
        report, request, snapshot,
        {
            .identity_mismatch =
                "gradient snapshot authority differs from authenticated inputs",
            .execution_mismatch =
                "gradient producer execution differs from the consuming "
                "request",
        });
    const auto &parameters = training_input(inputs, "parameters");
    const auto &payload = training_input(inputs, "gradient_snapshot");
    require_equal(content_identity(parameters.reference()),
                  content_identity(report_artifact(
                      required(report, "inputs", "report"), "parameters")));
    require_equal(
        content_identity(payload.reference()),
        content_identity(report_artifact(required(report, "outputs", "report"),
                                         "gradient_snapshot")));
    auto origin = phase_origin(report, snapshot);
    if (!origin.target.has_value()) {
      throw TrainingStateArtifactError("gradient snapshot requires a target");
    }
    const optimizer::OptimizerStepContentIdentities content{
        .input_sha256 = origin.input.sha256(),
        .target_sha256 = origin.target.value().sha256(),
        .freeze_selection_sha256 =
            training_input(inputs, "freeze_selection").reference().sha256(),
    };
    const engine::EngineStateArtifact authority(
        parameters.bytes().size(), parameters.reference().sha256(),
        engine::ParameterGenerationIdentity(
            text(snapshot, "parameter_generation_id")),
        text(snapshot, "parameter_fingerprint_sha256"));
    const auto count = owner.parameter_registry().entries().size();
    if (count > std::numeric_limits<std::uint32_t>::max()) {
      throw TrainingStateArtifactError(
          "gradient inventory exceeds TensorPack count width");
    }
    const auto bound =
        engine::maximum_parameter_state_bytes(owner.model_configuration());
    const auto pack = tensorpack::read_tensor_pack(
        payload.bytes(), payload.reference().sha256(),
        {
            .maximum_file_bytes = bound,
            .maximum_tensor_count = static_cast<std::uint32_t>(count),
            .maximum_total_payload_bytes = bound,
        });
    require_equal(snapshot_value, gradient_snapshot_identity(
                                      request, owner.parameter_registry(),
                                      payload, std::move(origin)));
    engine::load_state(owner, parameters.bytes(), authority);
    return AdmittedGradientSnapshot{
        .gradients =
            engine::load_gradient_state(owner.parameter_registry(), pack),
        .content = content,
    };
  });
}

} // namespace kamerton::hip::runner::detail
