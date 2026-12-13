#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <variant>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol {

/** Retained inputs only: expected words never enter an execution DTO. */
struct ScalarConversionInputs final {
  std::vector<std::uint64_t> bf16_source_words;
  std::vector<std::uint64_t> fp32_source_words;
};
struct NormalConversionInputs final {
  std::vector<std::array<std::uint32_t, 2U>> word_pairs;
};
struct PermutationInputs final {
  std::vector<std::array<std::uint32_t, 6U>> counter_key_words;
};
struct InitializationInputs final {
  ArtifactReference configuration;
  ArtifactReference initialization_input;
};
using CommonSelftestInput =
    std::variant<ScalarConversionInputs, NormalConversionInputs,
                 PermutationInputs, InitializationInputs>;

/** Authenticates a selected retained object, then decodes value-only inputs.
 * No filesystem, mathematical execution, expected-answer regeneration or
 * public selftest result shape belongs to this representation owner. */
[[nodiscard]] CommonSelftestInput
decode_common_selftest_input(std::span<const std::byte> bytes,
                             const ArtifactReference &selected);

/** Selected common output triples derive from decoded operation kind, never
 * guessed fixture aliases. Hashes identify this exact supplied payload. */
[[nodiscard]] ContentIdentity
common_selftest_output_identity(const CommonSelftestInput &input,
                                std::span<const std::byte> payload);

/** Replace only the execution tuple before ordinary configuration validation.
 * Absence means only a missing execution_configuration member; parse/validation
 * failures propagate. Engine wrappers retain their own missing-member error. */
[[nodiscard]] std::optional<configuration::AdmittedConfiguration>
bind_selftest_configuration(std::span<const std::byte> source,
                            const detail::JsonValue &execution);

/** Existing retained raw-word encoding, not a public artifact declaration. */
[[nodiscard]] std::vector<std::byte>
little_endian_words(std::span<const std::uint32_t> words,
                    std::uint8_t word_bytes);

} // namespace kamerton::contracts::protocol
