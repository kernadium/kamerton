#pragma once

#include <span>
#include <string>

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol {

/** Inputs only from the retained Case1a template and selected case manifest.
 * Expected packs/tolerances never enter this representation. */
struct GraphSelftestTemplate final {
  std::string numeric_mode;
  ArtifactReference case_manifest;
};

struct GraphSelftestSources final {
  ArtifactReference configuration;
  ArtifactReference parameters;
  ArtifactReference input;
  ArtifactReference target;
};

[[nodiscard]] GraphSelftestTemplate
decode_graph_selftest_template(std::span<const std::byte> bytes,
                               const ArtifactReference &selected);

[[nodiscard]] GraphSelftestSources
decode_graph_selftest_sources(std::span<const std::byte> bytes,
                              const GraphSelftestTemplate &selected);

} // namespace kamerton::contracts::protocol
