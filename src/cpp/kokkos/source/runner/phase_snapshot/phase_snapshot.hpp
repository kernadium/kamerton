#pragma once

#include <optional>

#include "../artifact_io.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"

namespace kamerton::kokkos::runner::detail {

enum class SnapshotPhase : std::uint8_t { forward_cache, backward_gradients };

struct SnapshotOrigin final {
  contracts::protocol::ContentIdentity input;
  std::optional<contracts::protocol::ContentIdentity> target;
  engine::ParameterGenerationIdentity generation;
  std::string producer_verb;
  JsonValue producer;
};

[[nodiscard]] JsonValue
phase_snapshot(const contracts::protocol::RunnerRequest &request,
               const engine::InitializedEngine &owner,
               const artifacts::ArtifactPayload &payload, SnapshotOrigin origin,
               SnapshotPhase phase);

/** Checks the closed current snapshot, including its actual payload inventory.
 * The producer's generation is returned only after all independent joins.
 */
[[nodiscard]] engine::ParameterGenerationIdentity
admit_phase_snapshot(const contracts::protocol::RunnerRequest &request,
                     const engine::InitializedEngine &owner,
                     const artifacts::ArtifactPayload &payload,
                     const JsonValue &snapshot,
                     const contracts::protocol::ContentIdentity &input,
                     std::optional<contracts::protocol::ContentIdentity> target,
                     SnapshotPhase phase);

struct AdmittedSnapshotParametersRequest final {
  const contracts::protocol::RunnerRequest *request = nullptr;
  const artifacts::ArtifactPayload *payload = nullptr;
  const artifacts::ArtifactPayload *parameters = nullptr;
  const JsonValue *snapshot = nullptr;
  const JsonObject *report = nullptr;
  contracts::protocol::ContentIdentity input;
  std::optional<contracts::protocol::ContentIdentity> target;
  SnapshotPhase phase = SnapshotPhase::forward_cache;
  std::string_view mismatch_message;
};

[[nodiscard]] engine::ParameterGenerationIdentity
admit_phase_snapshot_and_reload_parameters(
    engine::InitializedEngine &owner,
    const AdmittedSnapshotParametersRequest &admit);

struct BackwardGradientSnapshotRequest final {
  const contracts::protocol::RunnerRequest *request = nullptr;
  const engine::InitializedEngine *owner = nullptr;
  const artifacts::ArtifactPayload *payload = nullptr;
  contracts::protocol::ContentIdentity input;
  contracts::protocol::ContentIdentity target;
  engine::ParameterGenerationIdentity generation;
  JsonValue producer;
};

struct PhaseSnapshotPayloads final {
  const artifacts::ArtifactPayload *parameters = nullptr;
  const artifacts::ArtifactPayload *payload = nullptr;
};

[[nodiscard]] PhaseSnapshotPayloads require_phase_snapshot_inputs(
    std::span<const artifacts::ArtifactPayload> inputs,
    const JsonObject &report, std::string_view output_role);

void append_backward_gradient_snapshot(
    ReportProvenance &provenance,
    BackwardGradientSnapshotRequest snapshot_request);

} // namespace kamerton::kokkos::runner::detail
