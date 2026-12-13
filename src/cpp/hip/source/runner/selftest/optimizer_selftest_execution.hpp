#pragma once

#include "../training/training_internal.hpp"
#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"

namespace kamerton::hip::runner::detail {
struct OptimizerApplyObservation final {
  std::string optimizer_variant;
  std::uint64_t apply_index;
  std::uint64_t update_count;
  NextTrainingState next;
};

/** Actual ordinary apply observations from the two retained variants/four
 * ordered applies; no expected payload, tolerance or public result schema. */
[[nodiscard]] std::vector<OptimizerApplyObservation> execute_optimizer_selftest(
    std::span<const std::byte> fixture_bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &selected,
    std::span<const ::kamerton::artifacts::ArtifactPayload> dependencies,
    const JsonValue &execution);
} // namespace kamerton::hip::runner::detail
