#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace kamerton::configuration {

enum class SemanticRecord : std::uint8_t { initialization, neuron_reset_event };
enum class VersionCategory : std::uint8_t { file_format, protocol, spec };

/** ASCII semantic labels, never bare revisions or source/document digests. */
[[nodiscard]] bool is_semantic_version(std::string_view value);

/** Uniform persisted-record meanings, not a producer's actual input subset. */
[[nodiscard]] std::string record_version_map_json(SemanticRecord record,
                                                  VersionCategory category);
[[nodiscard]] std::string initialization_semantics_id();
[[nodiscard]] std::string optimizer_reset_prng_semantics_id();

} // namespace kamerton::configuration
