#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <Kokkos_Half.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <type_traits>

#include "../../source/backend/compute_element.hpp"

namespace backend = kamerton::kokkos::backend;

namespace {

static_assert(
    std::is_same_v<backend::DeviceBFloat16, Kokkos::Experimental::bhalf_t>);
static_assert(!KOKKOS_BHALF_T_IS_FLOAT);
static_assert(sizeof(backend::DeviceBFloat16) == 2U);
static_assert(alignof(backend::DeviceBFloat16) == 2U);
static_assert(std::is_trivially_copyable_v<backend::DeviceBFloat16>);

TEST_CASE("Should preserve float identity and BF16 RNE bits when host helpers "
          "execute") {
  // Given: independent tie, signed-zero and subnormal expectations, with
  // separately stated BF16 store bits and decoded binary32 bits.
  struct ConversionCase final {
    std::uint32_t input_bits;
    std::uint16_t stored_bits;
    std::uint32_t decoded_bits;
  };
  const std::array<ConversionCase, 8U> cases{{
      {0x3f80'8000U, 0x3f80U, 0x3f80'0000U},
      {0x3f81'8000U, 0x3f82U, 0x3f82'0000U},
      {0xbf80'8000U, 0xbf80U, 0xbf80'0000U},
      {0xbf81'8000U, 0xbf82U, 0xbf82'0000U},
      {0x0000'0000U, 0x0000U, 0x0000'0000U},
      {0x8000'0000U, 0x8000U, 0x8000'0000U},
      {0x0000'8000U, 0x0000U, 0x0000'0000U},
      {0x0001'8000U, 0x0002U, 0x0002'0000U},
  }};

  for (const auto &test_case : cases) {
    CAPTURE(test_case.input_bits);
    const float input = std::bit_cast<float>(test_case.input_bits);

    // When: the actual compute/load and store helpers execute on the host.
    const float float_value = backend::detail::compute_value(input);
    const float float_storage = backend::detail::stored_value<float>(input);
    const auto bf16_storage =
        backend::detail::stored_value<backend::DeviceBFloat16>(input);
    const float bf16_value = backend::detail::compute_value(
        std::bit_cast<backend::DeviceBFloat16>(test_case.stored_bits));

    // Then: float identity is bit exact, BF16 stores round ties to even, and
    // BF16 loads decode exact expected values including negative zero.
    CHECK(std::bit_cast<std::uint32_t>(float_value) == test_case.input_bits);
    CHECK(std::bit_cast<std::uint32_t>(float_storage) == test_case.input_bits);
    CHECK(std::bit_cast<std::uint16_t>(bf16_storage) == test_case.stored_bits);
    CHECK(std::bit_cast<std::uint32_t>(bf16_value) == test_case.decoded_bits);
  }
}

TEST_CASE("Should round-trip every finite BF16 encoding without subnormal "
          "flushing when Kokkos bhalf_t helpers execute") {
  // Given: every finite 16-bit BF16 pattern (all 65,280 normals, subnormals,
  // and signed zeros: 65,536 total minus 256 infinity/NaN encodings) plus
  // overflow boundaries.
  std::uint32_t finite_count = 0U;
  std::uint32_t mismatch_count = 0U;

  // When: each finite pattern widens to binary32 and narrows back through
  // Kokkos::Experimental::bhalf_t.
  for (std::uint32_t raw = 0U; raw < 0x1'0000U; ++raw) {
    const auto bits = static_cast<std::uint16_t>(raw);
    if ((bits & 0x7f80U) == 0x7f80U) {
      continue;
    }
    ++finite_count;
    // Prevent optimizing compilers from eliding the widen -> narrow round-trip
    // so host hardware subnormal-flushing regressions are always caught.
    const volatile float widened_barrier = backend::detail::compute_value(
        std::bit_cast<backend::DeviceBFloat16>(bits));
    const float widened = widened_barrier;
    const auto round_tripped = std::bit_cast<std::uint16_t>(
        backend::detail::stored_value<backend::DeviceBFloat16>(widened));
    if (std::bit_cast<std::uint32_t>(widened) !=
            (static_cast<std::uint32_t>(bits) << 16U) ||
        round_tripped != bits) {
      ++mismatch_count;
    }
  }

  // Then: zero finite encodings are flushed or altered, and overflow rounds to
  // signed infinity.
  CHECK(finite_count == 65'280U);
  CHECK(mismatch_count == 0U);
  CHECK(std::bit_cast<std::uint16_t>(
            backend::detail::stored_value<backend::DeviceBFloat16>(
                std::bit_cast<float>(0x7f7f'8000U))) == 0x7f80U);
  CHECK(std::bit_cast<std::uint16_t>(
            backend::detail::stored_value<backend::DeviceBFloat16>(
                std::bit_cast<float>(0xff7f'8000U))) == 0xff80U);
}

} // namespace
