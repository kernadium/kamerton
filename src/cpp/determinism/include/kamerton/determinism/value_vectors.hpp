#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace kamerton::determinism {

/** Explicit raw counter/key values; no stream or address scheduling. */
using PermutationWords = std::array<std::uint32_t, 6U>;
using NormalWords = std::array<std::uint32_t, 2U>;

/** Retained vector order, through the production Philox primitive. */
[[nodiscard]] std::vector<std::uint32_t>
evaluate_permutation_words(std::span<const PermutationWords> inputs);
/** Production polar-normal conversion, refusing rejected word pairs. */
[[nodiscard]] std::vector<std::uint32_t>
evaluate_normal_words(std::span<const NormalWords> inputs);

} // namespace kamerton::determinism
