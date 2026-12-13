#include "kamerton/determinism/value_vectors.hpp"

#include <bit>
#include <stdexcept>

#include "kamerton/determinism/normal_sampling.hpp"
#include "kamerton/determinism/philox4x32.hpp"

namespace kamerton::determinism {

std::vector<std::uint32_t>
evaluate_permutation_words(std::span<const PermutationWords> inputs) {
  std::vector<std::uint32_t> result;
  for (const auto &input : inputs) {
    const auto block = philox4x32_10(
        {
            .word_zero = input[0U],
            .word_one = input[1U],
            .word_two = input[2U],
            .word_three = input[3U],
        },
        input[4U], input[5U]);
    for (std::uint8_t lane = 0U; lane < 4U; ++lane) {
      result.push_back(block.word(lane));
    }
  }
  return result;
}

std::vector<std::uint32_t>
evaluate_normal_words(std::span<const NormalWords> inputs) {
  std::vector<std::uint32_t> result;
  for (const auto &input : inputs) {
    const auto value = polar_normal_candidate(input[0U], input[1U]);
    if (!value.has_value()) {
      throw std::invalid_argument("normal conversion word pair is rejected");
    }
    result.push_back(std::bit_cast<std::uint32_t>(*value));
  }
  return result;
}

} // namespace kamerton::determinism
