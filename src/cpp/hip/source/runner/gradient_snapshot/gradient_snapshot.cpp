#include "../runner_internal.hpp"

#include <algorithm>
#include <utility>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "producer_build.hpp"

namespace kamerton::hip::runner::detail {
namespace {

[[nodiscard]] const ::kamerton::contracts::protocol::ArtifactReference &
input_reference(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::string_view name) {
  const auto inputs = request.inputs();
  const auto found = std::ranges::find(
      inputs, name, &::kamerton::contracts::protocol::ArtifactReference::name);
  if (found == inputs.end()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "snapshot is missing its admitted input identity");
  }
  return *found;
}

JsonValue phase_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::string_view parameter_fingerprint,
    const ::kamerton::artifacts::ArtifactPayload &payload,
    GradientSnapshotOrigin origin, bool cache) {
  if (cache == origin.target.has_value()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "snapshot target presence disagrees with its phase");
  }
  const auto configuration = admit_configuration(request);
  std::optional<::kamerton::contracts::protocol::ContentIdentity> target;
  if (origin.target.has_value()) {
    target = ::kamerton::contracts::protocol::content_identity(*origin.target);
  }
  return ::kamerton::artifacts::phase_snapshot_json({
      .request = &request,
      .configuration = &configuration,
      .parameter_generation_id = origin.generation.value(),
      .parameter_fingerprint_sha256 = parameter_fingerprint,
      .payload = &payload,
      .input = ::kamerton::contracts::protocol::content_identity(origin.input),
      .target = std::move(target),
      .producer_verb = origin.producer_verb,
      .producer = std::move(origin.producer),
      .forward_cache = cache,
  });
}

} // namespace

JsonValue artifact_content_identity(
    const ::kamerton::contracts::protocol::ArtifactReference &reference) {
  return ::kamerton::contracts::protocol::content_identity_json(
      ::kamerton::contracts::protocol::content_identity(reference));
}

JsonValue gradient_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const engine::ParameterRegistry &parameters,
    const ::kamerton::artifacts::ArtifactPayload &payload, JsonValue producer) {
  return gradient_snapshot_identity(
      request, parameters, payload,
      GradientSnapshotOrigin{
          .input = input_reference(request, "input"),
          .target = input_reference(request, "target"),
          .generation = parameters.generation_identity(),
          .producer_verb = request.verb(),
          .producer = std::move(producer),
      });
}

JsonValue gradient_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const engine::ParameterRegistry &parameters,
    const ::kamerton::artifacts::ArtifactPayload &payload,
    GradientSnapshotOrigin origin) {
  return phase_snapshot_identity(request, parameters.fingerprint_sha256(),
                                 payload, std::move(origin), false);
}

JsonValue activation_cache_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const engine::ParameterRegistry &parameters,
    const ::kamerton::artifacts::ArtifactPayload &payload, JsonValue producer) {
  const auto &input = input_reference(request, "input");
  return phase_snapshot_identity(
      request, parameters.fingerprint_sha256(), payload,
      {
          .input = input,
          .target = std::nullopt,
          .generation = parameters.generation_identity(),
          .producer_verb = request.verb(),
          .producer = std::move(producer),
      },
      true);
}

JsonValue republished_cache_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::string_view parameter_fingerprint,
    const ::kamerton::artifacts::ArtifactPayload &payload,
    GradientSnapshotOrigin origin) {
  return phase_snapshot_identity(request, parameter_fingerprint, payload,
                                 std::move(origin), true);
}

} // namespace kamerton::hip::runner::detail
