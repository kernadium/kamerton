#include "kamerton/determinism/strict_scalar_math.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>

#include "core_math_logarithm.hpp"

#ifdef __clang__
// PRNG-001 strict initialization math and its witnesses stay exact: each
// operation below is one correctly rounded primitive, and the witnesses
// observe that nothing is contracted, whatever the build's mode.
#pragma clang fp contract(off)
#endif

namespace kamerton::determinism {
namespace {

constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 12U>
    logarithm_witnesses{
        {
            {0x0000'0001U, 0xc2ce'8ed0U},
            {0x007f'ffffU, 0xc2ae'ac50U},
            {0x0080'0000U, 0xc2ae'ac50U},
            {0x0080'0001U, 0xc2ae'ac50U},
            {0x3f00'0000U, 0xbf31'7218U},
            {0x3f35'04f3U, 0xbeb1'7219U},
            {0x3f7f'ffffU, 0xb380'0000U},
            {0x3f80'0000U, 0x0000'0000U},
            {0x3f80'0001U, 0x33ff'ffffU},
            {0x4000'0000U, 0x3f31'7218U},
            {0x4120'0001U, 0x4013'5d8eU},
            {0x7f7f'ffffU, 0x42b1'7218U},
        },
};

[[gnu::noinline]] float add_then_subtract_binary32(float large,
                                                   float increment) {
  const float rounded = large + increment;
  return rounded - large;
}

[[gnu::noinline]] double add_then_subtract_binary64(double large,
                                                    double increment) {
  const double rounded = large + increment;
  return rounded - large;
}

// Multiply operands precede the addend in the no-contraction witness.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[gnu::noinline]] double multiply_then_add_binary64(double left, double right,
                                                    double addend) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const double rounded = left * right;
  return rounded + addend;
}

[[gnu::noinline]] float square_then_add_binary32(float first, float second) {
  const float first_squared = first * first;
  const float second_squared = second * second;
  return first_squared + second_squared;
}

[[gnu::noinline]] float add_binary32(float left, float right) {
  return left + right;
}

[[gnu::noinline]] float divide_binary32(float numerator, float denominator) {
  return numerator / denominator;
}

[[gnu::noinline]] float square_root_binary32(float value) {
  return std::sqrt(value);
}

} // namespace

StrictScalarWitnessResults
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One strict-scalar witness table keeps all rounding contraction division square-root and logarithm witness records together; owner=CPP
observe_strict_scalar_semantics() noexcept {
  const double large_binary64 = std::bit_cast<double>(0x4340'0000'0000'0000ULL);
  const double multiply_left = std::bit_cast<double>(0x3ff0'0000'0200'0000ULL);
  const double multiply_right = std::bit_cast<double>(0x3fef'ffff'fc00'0000ULL);
  const float half_binary32_ulp = std::bit_cast<float>(0x3380'0000U);
  const float square_first = std::bit_cast<float>(0x3e72'7f24U);
  const float square_second = std::bit_cast<float>(0x3ccb'b16dU);
  using enum StrictScalarOperation;
  StrictScalarWitnessResults results{
      {
          {
              .operation = add_then_subtract,
              .binary_width = 64U,
              .operand_bits =
                  {
                      0x4340'0000'0000'0000ULL,
                      0x3ff0'0000'0000'0000ULL,
                      0U,
                  },
              .expected_bits = 0U,
              .observed_bits = std::bit_cast<std::uint64_t>(
                  add_then_subtract_binary64(large_binary64, 1.0)),
          },
          {
              .operation = add_then_subtract,
              .binary_width = 32U,
              .operand_bits = {0x3f80'0000U, 0x3380'0000U, 0U},
              .expected_bits = 0U,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  add_then_subtract_binary32(1.0F, half_binary32_ulp)),
          },
          {
              .operation = multiply_then_add,
              .binary_width = 64U,
              .operand_bits =
                  {
                      0x3ff0'0000'0200'0000ULL,
                      0x3fef'ffff'fc00'0000ULL,
                      0xbff0'0000'0000'0000ULL,
                  },
              .expected_bits = 0U,
              .observed_bits =
                  std::bit_cast<std::uint64_t>(multiply_then_add_binary64(
                      multiply_left, multiply_right, -1.0)),
          },
          {
              .operation = fused_multiply_add,
              .binary_width = 64U,
              .operand_bits =
                  {
                      0x3ff0'0000'0200'0000ULL,
                      0x3fef'ffff'fc00'0000ULL,
                      0xbff0'0000'0000'0000ULL,
                  },
              .expected_bits = 0xbc90'0000'0000'0000ULL,
              .observed_bits = std::bit_cast<std::uint64_t>(
                  std::fma(multiply_left, multiply_right, -1.0)),
          },
          {
              .operation = sum_of_squares,
              .binary_width = 32U,
              .operand_bits = {0x3e72'7f24U, 0x3ccb'b16dU, 0U},
              .expected_bits = 0x3d68'3ceaU,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  square_then_add_binary32(square_first, square_second)),
          },
          {
              .operation = fused_square_plus_square,
              .binary_width = 32U,
              .operand_bits = {0x3e72'7f24U, 0x3ccb'b16dU, 0U},
              .expected_bits = 0x3d68'3cebU,
              .observed_bits = std::bit_cast<std::uint32_t>(std::fma(
                  square_first, square_first, square_second * square_second)),
          },
          {
              .operation = add,
              .binary_width = 32U,
              .operand_bits = {0x3f80'0000U, 0x3380'0000U, 0U},
              .expected_bits = 0x3f80'0000U,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  add_binary32(1.0F, half_binary32_ulp)),
          },
          {
              .operation = add,
              .binary_width = 32U,
              .operand_bits = {0x3f80'0001U, 0x3380'0000U, 0U},
              .expected_bits = 0x3f80'0002U,
              .observed_bits = std::bit_cast<std::uint32_t>(add_binary32(
                  std::bit_cast<float>(0x3f80'0001U), half_binary32_ulp)),
          },
          {
              .operation = divide,
              .binary_width = 32U,
              .operand_bits = {0x3f80'0000U, 0x4040'0000U, 0U},
              .expected_bits = 0x3eaa'aaabU,
              .observed_bits =
                  std::bit_cast<std::uint32_t>(divide_binary32(1.0F, 3.0F)),
          },
          {
              .operation = divide,
              .binary_width = 32U,
              .operand_bits = {1U, 0x4000'0000U, 0U},
              .expected_bits = 0U,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  divide_binary32(std::bit_cast<float>(1U), 2.0F)),
          },
          {
              .operation = divide,
              .binary_width = 32U,
              .operand_bits = {3U, 0x4000'0000U, 0U},
              .expected_bits = 2U,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  divide_binary32(std::bit_cast<float>(3U), 2.0F)),
          },
          {
              .operation = square_root,
              .binary_width = 32U,
              .operand_bits = {1U, 0U, 0U},
              .expected_bits = 0x1a35'04f3U,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  square_root_binary32(std::bit_cast<float>(1U))),
          },
          {
              .operation = square_root,
              .binary_width = 32U,
              .operand_bits = {0x3f7f'ffffU, 0U, 0U},
              .expected_bits = 0x3f7f'ffffU,
              .observed_bits = std::bit_cast<std::uint32_t>(
                  square_root_binary32(std::bit_cast<float>(0x3f7f'ffffU))),
          },
      },
  };
  const auto logarithm_rows =
      std::span(results).last(logarithm_witnesses.size());
  for (std::size_t ordinal = 0U; ordinal < logarithm_witnesses.size();
       ++ordinal) {
    const auto &[input_bits, expected_bits] = logarithm_witnesses[ordinal];
    logarithm_rows[ordinal] = {
        .operation = StrictScalarOperation::logarithm,
        .binary_width = 32U,
        .operand_bits = {input_bits, 0U, 0U},
        .expected_bits = expected_bits,
        .observed_bits = std::bit_cast<std::uint32_t>(
            detail::core_math_logarithm(std::bit_cast<float>(input_bits))),
    };
  }
  return results;
}

bool strict_scalar_semantics_supported() noexcept {
  return std::ranges::all_of(observe_strict_scalar_semantics(),
                             &StrictScalarWitnessResult::passed);
}

float strict_logarithm(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if (bits == 0U || (bits & 0x8000'0000U) != 0U || bits >= 0x7f80'0000U) {
    throw StrictScalarMathError(
        "strict binary32 logarithm input must be positive and finite");
  }
  return detail::core_math_logarithm(value);
}

float strict_divide(float numerator, float denominator) {
  if (!std::isfinite(numerator) || !std::isfinite(denominator) ||
      (std::bit_cast<std::uint32_t>(denominator) & 0x7fff'ffffU) == 0U) {
    throw StrictScalarMathError(
        "strict binary32 division operands are outside the finite domain");
  }
  return divide_binary32(numerator, denominator);
}

float strict_square_root(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if (!std::isfinite(value) ||
      ((bits & 0x8000'0000U) != 0U && (bits & 0x7fff'ffffU) != 0U)) {
    throw StrictScalarMathError(
        "strict binary32 square-root input must be finite and nonnegative");
  }
  return square_root_binary32(value);
}

} // namespace kamerton::determinism
