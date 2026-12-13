#pragma once

#include <cstdint>

namespace kamerton::determinism {

/** Four raw unsigned-32 words produced by one Philox permutation. */
struct PhiloxBlock final {
  std::uint32_t word_zero;
  std::uint32_t word_one;
  std::uint32_t word_two;
  std::uint32_t word_three;

  [[nodiscard]] std::uint32_t word(std::uint8_t lane) const;

  friend bool operator==(const PhiloxBlock &, const PhiloxBlock &) = default;
};

/** Philox4x32-10 permutation over raw unsigned words. */
[[nodiscard]] PhiloxBlock philox4x32_10(PhiloxBlock counter,
                                        std::uint32_t key_low,
                                        std::uint32_t key_high) noexcept;

} // namespace kamerton::determinism
