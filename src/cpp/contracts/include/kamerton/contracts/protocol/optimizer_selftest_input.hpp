#pragma once

#include <array>

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol {
struct OptimizerSelftestTemplate final {
  std::string numeric_mode;
  std::array<ArtifactReference, 2U> case_manifests;
};

/** Retained starting states, not expected next states or gradient answers. */
struct OptimizerApplyInputs final {
  ArtifactReference parameters;
  ArtifactReference descriptor;
  ArtifactReference state_tensorpack;
  ArtifactReference ledger;
  ArtifactReference freeze_selection;
};

struct OptimizerSelftestSources final {
  std::string optimizer_variant;
  ArtifactReference configuration;
  ArtifactReference input;
  ArtifactReference target;
  std::vector<OptimizerApplyInputs> applies;
};

[[nodiscard]] OptimizerSelftestTemplate
decode_optimizer_selftest_template(std::span<const std::byte> bytes,
                                   const ArtifactReference &selected);

[[nodiscard]] OptimizerSelftestSources
decode_optimizer_selftest_sources(std::span<const std::byte> bytes,
                                  const OptimizerSelftestTemplate &selected,
                                  std::size_t variant_index);
} // namespace kamerton::contracts::protocol
