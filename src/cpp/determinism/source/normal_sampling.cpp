#include "kamerton/determinism/normal_sampling.hpp"

#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/determinism/uniform_conversion.hpp"

#ifdef __clang__
// PRNG-001 normal_conversion words, which known-answer tests pin, stay
// exact: one binary32 primitive per operation, never contracted.
#pragma clang fp contract(off)
#endif

namespace kamerton::determinism {
namespace {

[[gnu::noinline]] float multiply_binary32(float left, float right) {
  return left * right;
}

[[gnu::noinline]] float subtract_binary32(float left, float right) {
  return left - right;
}

[[gnu::noinline]] float add_binary32(float left, float right) {
  return left + right;
}

} // namespace

std::optional<float> polar_normal_candidate(std::uint32_t first_word,
                                            std::uint32_t second_word) {
  const float first_uniform = uniform_fraction(first_word);
  const float second_uniform = uniform_fraction(second_word);
  const float first_coordinate =
      subtract_binary32(multiply_binary32(2.0F, first_uniform), 1.0F);
  const float second_coordinate =
      subtract_binary32(multiply_binary32(2.0F, second_uniform), 1.0F);
  const float radius_squared =
      add_binary32(multiply_binary32(first_coordinate, first_coordinate),
                   multiply_binary32(second_coordinate, second_coordinate));
  if (radius_squared <= 0.0F || radius_squared >= 1.0F) {
    return std::nullopt;
  }
  const float logarithm = strict_logarithm(radius_squared);
  const float numerator = multiply_binary32(-2.0F, logarithm);
  const float quotient = strict_divide(numerator, radius_squared);
  const float multiplier = strict_square_root(quotient);
  return multiply_binary32(first_coordinate, multiplier);
}

} // namespace kamerton::determinism
