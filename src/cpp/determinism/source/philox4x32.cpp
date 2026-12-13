#include "kamerton/determinism/philox4x32.hpp"

#include <stdexcept>

namespace kamerton::determinism {
namespace {

constexpr std::uint32_t first_multiplier = 0xd2511f53U;
constexpr std::uint32_t second_multiplier = 0xcd9e8d57U;
constexpr std::uint32_t first_key_increment = 0x9e3779b9U;
constexpr std::uint32_t second_key_increment = 0xbb67ae85U;
constexpr std::uint32_t low_word_mask = 0xffff'ffffU;
constexpr int round_count = 10;

[[nodiscard]] constexpr std::uint64_t product(std::uint32_t left,
                                              std::uint32_t right) noexcept {
  return static_cast<std::uint64_t>(left) * static_cast<std::uint64_t>(right);
}

} // namespace

std::uint32_t PhiloxBlock::word(std::uint8_t lane) const {
  switch (lane) {
  case 0:
    return word_zero;
  case 1:
    return word_one;
  case 2:
    return word_two;
  case 3:
    return word_three;
  default:
    throw std::invalid_argument("lane must be in [0, 3]");
  }
}

PhiloxBlock philox4x32_10(PhiloxBlock counter, std::uint32_t key_low,
                          std::uint32_t key_high) noexcept {
  for (int round = 0; round < round_count; ++round) {
    const std::uint64_t first_product =
        product(first_multiplier, counter.word_zero);
    const std::uint64_t second_product =
        product(second_multiplier, counter.word_two);

    counter = PhiloxBlock{
        .word_zero = static_cast<std::uint32_t>(second_product >> 32U) ^
                     counter.word_one ^ key_low,
        .word_one = static_cast<std::uint32_t>(second_product & low_word_mask),
        .word_two = static_cast<std::uint32_t>(first_product >> 32U) ^
                    counter.word_three ^ key_high,
        .word_three = static_cast<std::uint32_t>(first_product & low_word_mask),
    };

    if (round + 1 < round_count) {
      key_low += first_key_increment;
      key_high += second_key_increment;
    }
  }
  return counter;
}

} // namespace kamerton::determinism
