#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace kamerton::hip::backend::detail {

// contract: IEEE 754 binary32 layout. A bf16 code is the high half of the
// binary32 code with the same sign, exponent, and leading fraction bits.
inline constexpr std::uint32_t binary32_exponent_mask = 0x7F80'0000U;
inline constexpr std::uint32_t binary32_fraction_mask = 0x007F'FFFFU;
inline constexpr std::uint32_t bf16_code_shift = 16U;
// contract: rounding the low 16 bits of a binary32 code to nearest with ties
// to even adds one less than half of the dropped range plus the kept least
// significant bit, so an exact midpoint carries only when the kept code is odd.
inline constexpr std::uint32_t bf16_round_half_minus_one = 0x7FFFU;
// contract: the canonical positive quiet NaN code; execution routes never
// publish it because the persistent status rejects every nonfinite store.
inline constexpr std::uint16_t bf16_canonical_quiet_nan = 0x7FC0U;

/** Exact widening: every bf16 value is a binary32 value (NUMERICS-001
 * mode_table.bf16: bf16 compute storage, fp32 accumulation floor). */
[[nodiscard]] __device__ inline float load_bf16(std::uint16_t code) {
  return __uint_as_float(static_cast<std::uint32_t>(code) << bf16_code_shift);
}

/** One binary32 to bf16 store, round to nearest with ties to even
 * (NUMERICS-001 mode_table.bf16.round_out; TOL-001 bf16_discrete_gate
 * rne_semantics). Finite values that round past the largest finite bf16
 * become infinity, which the caller's ordinary status reports. */
[[nodiscard]] __device__ inline std::uint16_t
store_bf16_round_to_nearest_even(float value) {
  const std::uint32_t bits = __float_as_uint(value);
  if ((bits & binary32_exponent_mask) == binary32_exponent_mask) {
    return (bits & binary32_fraction_mask) != 0U
               ? bf16_canonical_quiet_nan
               : static_cast<std::uint16_t>(bits >> bf16_code_shift);
  }
  const std::uint32_t kept_least_significant_bit =
      (bits >> bf16_code_shift) & 1U;
  const std::uint32_t rounded =
      bits + bf16_round_half_minus_one + kept_least_significant_bit;
  return static_cast<std::uint16_t>(rounded >> bf16_code_shift);
}

} // namespace kamerton::hip::backend::detail
