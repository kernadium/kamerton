#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol {

enum class TrainingStateResidencyStatus : std::uint8_t {
  implemented,
  not_started,
};

/** PROTOCOL-001 implementation property, not a hardware fact.
 * The engine owns the status; the shared representation owns exact shapes,
 * complete route equality, denominator completeness and digest ordering. */
struct TrainingStateResidencyRow final {
  detail::JsonValue resolved_execution;
  TrainingStateResidencyStatus status =
      TrainingStateResidencyStatus::not_started;
};

[[nodiscard]] detail::JsonValue training_state_residency_json(
    std::span<const TrainingStateResidencyRow> rows,
    std::span<const detail::JsonValue> admitted_routes);
[[nodiscard]] std::vector<TrainingStateResidencyRow>
parse_training_state_residency(
    const detail::JsonValue &value,
    std::span<const detail::JsonValue> admitted_routes);

/** Initial assessment, never a route-admission predicate. Uses the already
 * validated training-residency denominator and its complete-route digest order.
 */
[[nodiscard]] detail::JsonValue unassessed_repeatability_json(
    const detail::JsonValue &training_state_residency);

} // namespace kamerton::contracts::protocol
