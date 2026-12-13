#pragma once

#include <cstdint>
#include <optional>

namespace kamerton::determinism {

/**
 * Maps one explicit word pair to a strict polar-normal candidate.
 *
 * The caller owns stream, address, attempt, and lane selection. A rejected
 * polar point returns no value and consumes no hidden state.
 */
[[nodiscard]] std::optional<float>
polar_normal_candidate(std::uint32_t first_word, std::uint32_t second_word);

} // namespace kamerton::determinism
