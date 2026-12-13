#include "training/training_request.hpp"

#include "kamerton/kokkos/engine/gradient_state.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/train_provenance.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;
namespace {

void require_source(const protocol::ContentIdentity &source,
                    std::string_view role) {
  if (source.name != role || source.contract_id != tensor_contract ||
      source.media_type != tensor_media) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "gradient snapshot source role differs");
  }
}

protocol::ContentIdentity original_input(const JsonObject &report,
                                         const JsonValue &snapshot) {
  const auto &object = wire::require_object(snapshot, "gradient snapshot");
  const auto &first_source =
      ::kamerton::runner::require_single_gradient_phase_input(
          object, "sources", [] {
            return RunnerError(
                RunnerErrorCode::invalid_artifact,
                "gradient snapshot requires exactly one original input");
          });
  const auto source = protocol::parse_content_identity(first_source);
  require_source(source, "input");
  const auto &verb =
      wire::require_string(wire::required(report, "verb", "report"), "verb");
  if (verb != "backward-from-cache") {
    require_content(
        source,
        report_artifact(wire::required(report, "inputs", "report"), "input"));
  }
  return source;
}

} // namespace

AdmittedGradientSnapshot
admit_gradient_snapshot(const protocol::RunnerRequest &request,
                        std::span<const artifacts::ArtifactPayload> inputs,
                        engine::InitializedEngine &owner) {
  const auto document = read_successful_report(
      input_payload(inputs, "gradient_snapshot_report",
                    protocol::engine_protocol_contract_id, "application/json"),
      ::kamerton::runner::gradient_snapshot_producer_verbs);
  const auto &report = wire::require_object(document, "gradient producer");
  const auto &snapshot = report_snapshot(report, "gradient_snapshot");
  const auto input = original_input(report, snapshot);
  const auto target = protocol::content_identity(
      report_artifact(wire::required(report, "inputs", "report"), "target"));
  require_source(target, "target");
  const auto [parameters, payload] =
      require_phase_snapshot_inputs(inputs, report, "gradient_snapshot");
  static_cast<void>(admit_phase_snapshot_and_reload_parameters(
      owner, {
                 .request = &request,
                 .payload = payload,
                 .parameters = parameters,
                 .snapshot = &snapshot,
                 .report = &report,
                 .input = input,
                 .target = target,
                 .phase = SnapshotPhase::backward_gradients,
                 .mismatch_message =
                     "gradient snapshot verb differs from its producer",
             }));
  return {
      .registry = engine::load_gradients(
          owner, payload->bytes(), payload->reference().sha256(), input.sha256),
      .input = input,
      .target = target,
  };
}

} // namespace kamerton::kokkos::runner::detail
