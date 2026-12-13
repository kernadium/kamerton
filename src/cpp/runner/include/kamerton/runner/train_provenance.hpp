#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"

namespace kamerton::runner {

/** Closed PROTOCOL-001 producer verbs permitted to publish gradient snapshots.
 */
inline constexpr std::array<std::string_view, 3U>
    gradient_snapshot_producer_verbs{
        "backward",
        "backward-from-cache",
        "train-step",
};

/** Extract the sole original input artifact identity from a gradient snapshot,
 * throwing `make_error()` when `input_artifact_identities` does not contain
 * exactly one entry. */
template <typename MakeWrongCountError>
[[nodiscard]] const contracts::protocol::detail::JsonValue &
require_single_gradient_phase_input(
    const contracts::protocol::detail::JsonObject &snapshot,
    std::string_view array_role, const MakeWrongCountError &make_error) {
  namespace wire = contracts::protocol::detail;
  const auto &inputs = wire::require_array(
      wire::required(snapshot, "input_artifact_identities", "snapshot"),
      array_role);
  if (inputs.size() != 1U) {
    throw make_error();
  }
  return inputs.front();
}

struct ReportCountMessages final {
  std::string_view role = "update count";
  std::string_view invalid_count =
      "update count must be a canonical unsigned decimal";
};

struct TrainStepRecordInputs final {
  std::string_view step_ordinal;
  std::reference_wrapper<const contracts::protocol::ArtifactReference> input;
  std::reference_wrapper<const contracts::protocol::ArtifactReference> target;
  float loss = 0.0F;
  std::string_view incoming_generation;
  std::string_view outgoing_generation;
};

/** Serialize one PROTOCOL-001 `train_steps` provenance record with exact
 * binary32-to-double widening and RFC 8785 canonical JSON number formatting. */
[[nodiscard]] contracts::protocol::detail::JsonValue
make_train_step_record(const TrainStepRecordInputs &inputs);

/** Parse a canonical decimal unsigned 64-bit count from a report JSON field. */
[[nodiscard]] std::uint64_t
canonical_report_count(const contracts::protocol::detail::JsonValue &value,
                       ReportCountMessages messages = {});

/** Validate `train_steps` provenance records and join their parameter
 * generation transition and update count delta to `update_evidence`. Supports
 * both contiguous fixed-horizon records (one record per executed step `0..N-1`)
 * and cyclic train session provenance (one final-step record at ordinal
 * `(completed - 1) mod K` when `train_sequence_control` is declared). */
void validate_train_step_records(
    const contracts::protocol::detail::JsonObject &provenance,
    std::span<const contracts::protocol::ArtifactReference> inputs,
    ReportCountMessages count_messages = {
        .role = "count",
    });

} // namespace kamerton::runner
