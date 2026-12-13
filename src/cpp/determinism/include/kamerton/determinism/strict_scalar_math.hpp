#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace kamerton::determinism {

class StrictScalarMathError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

inline constexpr std::string_view strict_scalar_provider_identity =
    "core_math_logf_269440ffe229e3f825cb029f1ba89c8cdd7244da_"
    "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067_"
    "cpp_core_math_logf_port_v1_strict_scalar_semantics_battery_v1";
inline constexpr std::string_view strict_scalar_battery_revision =
    "strict_scalar_semantics_battery_v1";

enum class StrictScalarOperation : std::uint8_t {
  add_then_subtract,
  multiply_then_add,
  fused_multiply_add,
  sum_of_squares,
  fused_square_plus_square,
  add,
  divide,
  square_root,
  logarithm,
};

/** Exact value observations of the existing frozen scalar battery. Bit words
 * are zero-extended when the operation has binary32 operands/results. These
 * records own no engine identity, capability registration or evidence schema.
 */
struct StrictScalarWitnessResult final {
  StrictScalarOperation operation;
  std::uint32_t binary_width;
  std::array<std::uint64_t, 3U> operand_bits;
  std::uint64_t expected_bits;
  std::uint64_t observed_bits;

  [[nodiscard]] bool passed() const noexcept {
    return expected_bits == observed_bits;
  }
};

using StrictScalarWitnessResults = std::array<StrictScalarWitnessResult, 25U>;

/** Executes every witness and retains the actual result, including failures. */
[[nodiscard]] StrictScalarWitnessResults
observe_strict_scalar_semantics() noexcept;

/** Reports whether the current runtime passes the frozen scalar witness set. */
[[nodiscard]] bool strict_scalar_semantics_supported() noexcept;

/** Correctly rounded binary32 logarithm over positive finite values. */
[[nodiscard]] float strict_logarithm(float value);

/** One binary32 division with round-to-nearest-even runtime semantics. */
[[nodiscard]] float strict_divide(float numerator, float denominator);

/** Correctly rounded binary32 square root over finite nonnegative values. */
[[nodiscard]] float strict_square_root(float value);

namespace detail {

/** Exact IEEE round-to-nearest-even right shift of an unsigned 64-bit integer
 * by any shift width. */
[[nodiscard]] constexpr std::uint64_t
round_right_to_nearest_even(std::uint64_t value, unsigned int shift) noexcept {
  if (shift == 0U) {
    return value;
  }
  if (shift >= 64U) {
    return shift == 64U && value > (std::uint64_t{1} << 63U) ? 1U : 0U;
  }
  const std::uint64_t retained = value >> shift;
  const std::uint64_t remainder_mask = (std::uint64_t{1} << shift) - 1U;
  const std::uint64_t remainder = value & remainder_mask;
  const std::uint64_t halfway = std::uint64_t{1} << (shift - 1U);
  if (remainder > halfway ||
      (remainder == halfway && (retained & std::uint64_t{1}) != 0U)) {
    return retained + 1U;
  }
  return retained;
}

} // namespace detail

/** Correctly rounded binary32 reciprocal square root of a positive integer. */
[[nodiscard]] float inverse_square_root(std::int32_t positive_integer);

/** Exact-RNE product of two positive normal binary32 scale values. */
[[nodiscard]] float multiply_positive_normal(float left, float right);

} // namespace kamerton::determinism
