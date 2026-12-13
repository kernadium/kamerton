#include "kamerton/determinism/strict_scalar_math.hpp"

#include <bit>
#include <cstdint>
#include <limits>

namespace kamerton::determinism {
namespace {

constexpr std::uint32_t minimum_result_bits = 0x3780'0000U;
constexpr std::uint32_t one_bits = 0x3f80'0000U;
constexpr std::uint32_t significand_mask = 0x007f'ffffU;
constexpr std::uint32_t implicit_significand_bit = 0x0080'0000U;
constexpr std::uint32_t binary32_significand_bits = 24U;
constexpr std::int32_t binary32_dyadic_bias = 150;

__extension__ using WideUnsigned = unsigned __int128;

[[nodiscard]] constexpr std::int32_t exponent(std::uint32_t bits) noexcept {
  return static_cast<std::int32_t>((bits >> 23U) & 0xffU);
}

[[nodiscard]] constexpr std::uint32_t significand(std::uint32_t bits) noexcept {
  return implicit_significand_bit | (bits & significand_mask);
}

[[nodiscard]] bool
// Integer radicand and binary32 bits retain the exact search API.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
at_or_below_inverse_square_root(std::uint32_t positive_integer,
                                std::uint32_t value_bits) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const WideUnsigned value_significand =
      static_cast<WideUnsigned>(significand(value_bits));
  const WideUnsigned scaled_square =
      static_cast<WideUnsigned>(positive_integer) * value_significand *
      value_significand;
  const std::int32_t dyadic_exponent =
      exponent(value_bits) - binary32_dyadic_bias;
  const auto magnitude = static_cast<unsigned int>(-dyadic_exponent);
  const WideUnsigned unit = static_cast<WideUnsigned>(1U) << (magnitude * 2U);
  return scaled_square <= unit;
}

[[nodiscard]] std::uint32_t
lower_neighbor(std::uint32_t positive_integer) noexcept {
  std::uint32_t lower = minimum_result_bits;
  std::uint32_t upper = one_bits;
  while (lower < upper) {
    const std::uint32_t midpoint = lower + ((upper - lower + 1U) >> 1U);
    if (at_or_below_inverse_square_root(positive_integer, midpoint)) {
      lower = midpoint;
    } else {
      upper = midpoint - 1U;
    }
  }
  return lower;
}

// Radicand and adjacent binary32 bounds retain their numerical roles.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] int compare_to_midpoint(std::uint32_t positive_integer,
                                      std::uint32_t lower_bits,
                                      std::uint32_t upper_bits) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::int32_t lower_exponent =
      exponent(lower_bits) - binary32_dyadic_bias;
  const std::int32_t upper_exponent =
      exponent(upper_bits) - binary32_dyadic_bias;
  const std::int32_t common_exponent =
      lower_exponent < upper_exponent ? lower_exponent : upper_exponent;
  const auto lower_shift =
      static_cast<unsigned int>(lower_exponent - common_exponent);
  const auto upper_shift =
      static_cast<unsigned int>(upper_exponent - common_exponent);
  const WideUnsigned lower_significand =
      static_cast<WideUnsigned>(significand(lower_bits)) << lower_shift;
  const WideUnsigned upper_significand =
      static_cast<WideUnsigned>(significand(upper_bits)) << upper_shift;
  const WideUnsigned midpoint_significand =
      lower_significand + upper_significand;
  const std::int32_t midpoint_exponent = common_exponent - 1;
  const WideUnsigned scaled_midpoint_square =
      static_cast<WideUnsigned>(positive_integer) * midpoint_significand *
      midpoint_significand;
  const auto unit_shift = static_cast<unsigned int>(-midpoint_exponent) * 2U;
  const WideUnsigned unit = static_cast<WideUnsigned>(1U) << unit_shift;
  if (unit < scaled_midpoint_square) {
    return -1;
  }
  if (unit > scaled_midpoint_square) {
    return 1;
  }
  return 0;
}

[[nodiscard]] std::uint32_t require_positive_normal(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::int32_t value_exponent = exponent(bits);
  if ((bits & 0x8000'0000U) != 0U || value_exponent < 1 ||
      value_exponent >= 255) {
    throw StrictScalarMathError(
        "parameter scale factor must be positive normal binary32");
  }
  return bits;
}

} // namespace

float inverse_square_root(std::int32_t positive_integer) {
  if (positive_integer <= 0) {
    throw StrictScalarMathError(
        "parameter scale input must be a positive integer");
  }
  const std::uint32_t integer = static_cast<std::uint32_t>(positive_integer);
  const std::uint32_t lower_bits = lower_neighbor(integer);
  if (lower_bits == one_bits) {
    return 1.0F;
  }
  const std::uint32_t upper_bits = lower_bits + 1U;
  const int comparison = compare_to_midpoint(integer, lower_bits, upper_bits);
  const bool choose_upper =
      comparison > 0 || (comparison == 0 && (lower_bits & 1U) != 0U);
  return std::bit_cast<float>(choose_upper ? upper_bits : lower_bits);
}

float multiply_positive_normal(float left, float right) {
  const std::uint32_t left_bits = require_positive_normal(left);
  const std::uint32_t right_bits = require_positive_normal(right);
  const std::uint64_t exact_product =
      static_cast<std::uint64_t>(significand(left_bits)) *
      static_cast<std::uint64_t>(significand(right_bits));
  const unsigned int highest_bit_index =
      63U - static_cast<unsigned int>(std::countl_zero(exact_product));
  const unsigned int rounding_shift =
      highest_bit_index - (binary32_significand_bits - 1U);
  std::uint64_t rounded_significand =
      detail::round_right_to_nearest_even(exact_product, rounding_shift);
  std::int32_t dyadic_exponent = exponent(left_bits) + exponent(right_bits) -
                                 (2 * binary32_dyadic_bias) +
                                 static_cast<std::int32_t>(rounding_shift);
  if (rounded_significand == (1ULL << binary32_significand_bits)) {
    rounded_significand >>= 1U;
    ++dyadic_exponent;
  }
  const std::int32_t result_exponent = dyadic_exponent + binary32_dyadic_bias;
  if (result_exponent < 1 || result_exponent >= 255 ||
      rounded_significand > std::numeric_limits<std::uint32_t>::max()) {
    throw StrictScalarMathError(
        "parameter scale product is outside positive normal binary32");
  }
  const std::uint32_t result_bits =
      (static_cast<std::uint32_t>(result_exponent) << 23U) |
      (static_cast<std::uint32_t>(rounded_significand) & significand_mask);
  return std::bit_cast<float>(result_bits);
}

} // namespace kamerton::determinism
