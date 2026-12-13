#include "kamerton/dtypes/scalar_conversion.hpp"

#include <cstdint>

#include "kamerton/determinism/strict_scalar_math.hpp"

namespace kamerton::dtypes {
namespace {

constexpr std::uint64_t binary64_fraction_mask = (std::uint64_t{1} << 52U) - 1U;
constexpr int binary64_exponent_mask = 0x7ff;
constexpr int binary64_exponent_bias = 1023;

struct TargetFormat final {
  int fraction_bit_count;
  int exponent_bias;
  int minimum_normal_exponent;
  int maximum_normal_exponent;
  std::uint64_t sign_mask;
  std::uint64_t infinity;
  std::uint64_t canonical_nan;
};

constexpr TargetFormat binary32{
    .fraction_bit_count = 23,
    .exponent_bias = 127,
    .minimum_normal_exponent = -126,
    .maximum_normal_exponent = 127,
    .sign_mask = 0x8000'0000U,
    .infinity = 0x7f80'0000U,
    .canonical_nan = 0x7fc0'0000U,
};

constexpr TargetFormat bfloat16{
    .fraction_bit_count = 7,
    .exponent_bias = 127,
    .minimum_normal_exponent = -126,
    .maximum_normal_exponent = 127,
    .sign_mask = 0x8000U,
    .infinity = 0x7f80U,
    .canonical_nan = 0x7fc0U,
};

[[nodiscard]] constexpr std::uint64_t
// IEEE conversion keeps sign, exponent and significand in the existing bit-KAT
// order. Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
convert_subnormal(std::uint64_t sign, int exponent, std::uint64_t significand,
                  TargetFormat target) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const int half_minimum_subnormal_exponent =
      target.minimum_normal_exponent - target.fraction_bit_count - 1;
  if (exponent < half_minimum_subnormal_exponent) {
    return sign;
  }
  const int shift = 52 + target.minimum_normal_exponent -
                    target.fraction_bit_count - exponent;
  return sign | determinism::detail::round_right_to_nearest_even(
                    significand, static_cast<unsigned int>(shift));
}

[[nodiscard]] constexpr std::uint64_t
// IEEE conversion keeps sign, exponent and significand in the existing bit-KAT
// order. Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
convert_normal(std::uint64_t sign, int exponent, std::uint64_t significand,
               TargetFormat target) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const int shift = 52 - target.fraction_bit_count;
  std::uint64_t rounded_significand =
      determinism::detail::round_right_to_nearest_even(
          significand, static_cast<unsigned int>(shift));
  const std::uint64_t hidden_bit =
      std::uint64_t{1} << static_cast<unsigned int>(target.fraction_bit_count);
  if (rounded_significand == (hidden_bit << 1U)) {
    ++exponent;
    rounded_significand = hidden_bit;
    if (exponent > target.maximum_normal_exponent) {
      return sign | target.infinity;
    }
  }
  const std::uint64_t target_exponent =
      static_cast<std::uint64_t>(exponent + target.exponent_bias)
      << static_cast<unsigned int>(target.fraction_bit_count);
  return sign | target_exponent | (rounded_significand & (hidden_bit - 1U));
}

[[nodiscard]] constexpr std::uint64_t convert(std::uint64_t source_bits,
                                              TargetFormat target) noexcept {
  const std::uint64_t sign = (source_bits >> 63U) != 0U ? target.sign_mask : 0U;
  const int stored_exponent =
      static_cast<int>((source_bits >> 52U) &
                       static_cast<std::uint64_t>(binary64_exponent_mask));
  const std::uint64_t fraction = source_bits & binary64_fraction_mask;

  if (stored_exponent == binary64_exponent_mask) {
    return sign | (fraction == 0U ? target.infinity : target.canonical_nan);
  }
  if (stored_exponent == 0) {
    return sign;
  }

  int const exponent = stored_exponent - binary64_exponent_bias;
  if (exponent > target.maximum_normal_exponent) {
    return sign | target.infinity;
  }

  const std::uint64_t significand = (std::uint64_t{1} << 52U) | fraction;
  if (exponent < target.minimum_normal_exponent) {
    return convert_subnormal(sign, exponent, significand, target);
  }
  return convert_normal(sign, exponent, significand, target);
}

} // namespace

std::uint32_t round_scalar_bits(std::uint64_t source_bits,
                                Binary32Bits /*unused*/) noexcept {
  return static_cast<std::uint32_t>(convert(source_bits, binary32));
}

std::uint16_t round_scalar_bits(std::uint64_t source_bits,
                                BFloat16Bits /*unused*/) noexcept {
  return static_cast<std::uint16_t>(convert(source_bits, bfloat16));
}

namespace {
template <typename Route>
std::vector<std::uint32_t> round_words(std::span<const std::uint64_t> source,
                                       Route route) {
  std::vector<std::uint32_t> result;
  result.reserve(source.size());
  for (const auto word : source) {
    result.push_back(round_scalar_bits(word, route));
  }
  return result;
}
} // namespace

std::vector<std::uint32_t>
round_scalar_words(std::span<const std::uint64_t> source, Binary32Bits route) {
  return round_words(source, route);
}

std::vector<std::uint32_t>
round_scalar_words(std::span<const std::uint64_t> source, BFloat16Bits route) {
  return round_words(source, route);
}

std::uint32_t convert_scalar(std::uint64_t source_bits, Binary32Bits route) {
  validate_finite(source_bits, Binary64Bits{});
  const auto result = round_scalar_bits(source_bits, route);
  validate_finite(result, route);
  return result;
}

std::uint16_t convert_scalar(std::uint64_t source_bits, BFloat16Bits route) {
  validate_finite(source_bits, Binary64Bits{});
  const auto result = round_scalar_bits(source_bits, route);
  validate_finite(result, route);
  return result;
}

} // namespace kamerton::dtypes
