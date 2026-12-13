#include "kamerton/determinism/uniform_conversion.hpp"

namespace kamerton::determinism {

float uniform_fraction(std::uint32_t word) noexcept {
  constexpr float two_to_negative_twenty_four = 0x1.0p-24F;
  const std::uint32_t high_twenty_four_bits = word >> 8U;
  return static_cast<float>(high_twenty_four_bits) *
         two_to_negative_twenty_four;
}

} // namespace kamerton::determinism
