#pragma once

#include "../training/training_request.hpp"
#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"

namespace kamerton::kokkos::runner::detail {

struct OptimizerApplyObservation final {
  std::string optimizer_variant;
  std::uint64_t apply_index;
  std::uint64_t update_count;
  std::vector<std::byte> parameters;
  optimizer::OptimizerCheckpointDump checkpoint;
};

/** Existing production graph/apply math; no expected answers or verdicts. */
[[nodiscard]] std::vector<OptimizerApplyObservation> execute_optimizer_selftest(
    std::span<const std::byte> fixture_bytes,
    const contracts::protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::detail::JsonValue &execution);

} // namespace kamerton::kokkos::runner::detail
