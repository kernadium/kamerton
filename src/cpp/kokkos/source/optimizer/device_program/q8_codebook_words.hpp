#pragma once

#include <Kokkos_Core.hpp>
#include <cstdint>

#include "kamerton/contracts/q8_codebook_words.hpp"

namespace kamerton::kokkos::optimizer::device_program {

/** Retained signed words and positive unsigned words, not
 * reconstructed rational values. Device-local constant arrays keep the program
 * independent of native engine storage; both execution targets use this one
 * value accessor. Full payload identities are checked by existing KATs. */
KOKKOS_INLINE_FUNCTION
std::uint32_t q8_codebook_word(std::uint8_t kind, std::uint8_t code) noexcept {
  constexpr auto signed_words =
      contracts::signed_q8_codebook_words<Kokkos::Array<std::uint32_t, 256U>>();
  constexpr auto unsigned_words = contracts::unsigned_q8_codebook_words<
      Kokkos::Array<std::uint32_t, 256U>>();
  return kind == 0U ? signed_words[code] : unsigned_words[code];
}

/** The adapter's existing statically selected codebook materialization entry.
 */
template <typename Output> struct MaterializeQ8Codebook final {
  Output output;
  std::uint8_t kind;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t code) const {
    output(code) = __builtin_bit_cast(
        float, q8_codebook_word(kind, static_cast<std::uint8_t>(code)));
  }
};

} // namespace kamerton::kokkos::optimizer::device_program
