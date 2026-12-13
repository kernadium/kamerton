#pragma once

#include "../phase_snapshot/phase_snapshot.hpp"

namespace kamerton::kokkos::runner::detail {

[[nodiscard]] JsonValue
read_successful_report(const artifacts::ArtifactPayload &payload,
                       std::span<const std::string_view> allowed_verbs);
[[nodiscard]] contracts::protocol::ArtifactReference
report_artifact(const JsonValue &artifacts, std::string_view role);
[[nodiscard]] contracts::protocol::ContentIdentity
original_cache_input_identity(const JsonObject &report,
                              const JsonValue &snapshot);
void require_content(const contracts::protocol::ContentIdentity &actual,
                     const contracts::protocol::ArtifactReference &expected);
[[nodiscard]] std::uint64_t report_count(const JsonValue &value);
void validate_train_producer_steps(
    const JsonObject &provenance,
    std::span<const contracts::protocol::ArtifactReference> inputs);
[[nodiscard]] const JsonObject &report_provenance(const JsonObject &report);
[[nodiscard]] const JsonValue &report_snapshot(const JsonObject &report,
                                               std::string_view payload_role);

/** Independently authenticate a producing generation before resident adoption.
 * Returns null when no producer is supplied; a reset event alone is refused.
 */
[[nodiscard]] JsonValue
admit_parameter_producer(std::span<const artifacts::ArtifactPayload> inputs,
                         engine::InitializedEngine &owner,
                         bool consumes_training_state = false);

} // namespace kamerton::kokkos::runner::detail
