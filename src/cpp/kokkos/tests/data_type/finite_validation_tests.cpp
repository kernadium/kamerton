#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <type_traits>

#include "kamerton/kokkos/data_type/finite_validation.hpp"

namespace data_type = kamerton::kokkos::data_type;

static_assert(
    !std::is_same_v<data_type::Binary64Bits, data_type::Binary32Bits>);
static_assert(
    !std::is_same_v<data_type::Binary32Bits, data_type::BFloat16Bits>);

TEST_CASE(
    "Should preserve exact storage bits when each finite family is admitted") {
  // Given: signed zeros, subnormals, normals, and maximum finite encodings.
  constexpr std::array<std::uint64_t, 6U> binary64{0U,
                                                   0x8000'0000'0000'0000U,
                                                   1U,
                                                   0x3ff0'0000'0000'0000U,
                                                   0x7fef'ffff'ffff'ffffU,
                                                   0xffef'ffff'ffff'ffffU};
  constexpr std::array<std::uint32_t, 6U> binary32{
      0U, 0x8000'0000U, 1U, 0x3f80'0000U, 0x7f7f'ffffU, 0xff7f'ffffU};
  constexpr std::array<std::uint16_t, 6U> bfloat16{0U,      0x8000U, 1U,
                                                   0x3f80U, 0x7f7fU, 0xff7fU};

  // When: data_type::validate_finite exercises the stated case inputs.
  for (const std::uint64_t bits : binary64) {
    // Then: every exact finite representation crosses its strong route.
    CHECK_NOTHROW(data_type::validate_finite(bits, data_type::Binary64Bits{}));
  }
  for (const std::uint32_t bits : binary32) {
    CHECK_NOTHROW(data_type::validate_finite(bits, data_type::Binary32Bits{}));
  }
  for (const std::uint16_t bits : bfloat16) {
    CHECK_NOTHROW(data_type::validate_finite(bits, data_type::BFloat16Bits{}));
  }
}

TEST_CASE("Should return typed refusal when any storage family is nonfinite") {
  // Given: quiet/signaling NaNs and both infinities in every supported width.
  constexpr std::array<std::uint64_t, 4U> binary64{
      0x7ff8'0000'0000'0001U, 0x7ff0'0000'0000'0001U, 0x7ff0'0000'0000'0000U,
      0xfff0'0000'0000'0000U};
  constexpr std::array<std::uint32_t, 4U> binary32{0x7fc0'0001U, 0x7f80'0001U,
                                                   0x7f80'0000U, 0xff80'0000U};
  constexpr std::array<std::uint16_t, 4U> bfloat16{0x7fc1U, 0x7f81U, 0x7f80U,
                                                   0xff80U};

  // When: data_type::validate_finite exercises the stated case inputs.
  for (const std::uint64_t bits : binary64) {
    // Then: no non-finite encoding crosses the public dtypes boundary.
    CHECK_THROWS_AS(data_type::validate_finite(bits, data_type::Binary64Bits{}),
                    data_type::NonFiniteError);
  }
  for (const std::uint32_t bits : binary32) {
    CHECK_THROWS_AS(data_type::validate_finite(bits, data_type::Binary32Bits{}),
                    data_type::NonFiniteError);
  }
  for (const std::uint16_t bits : bfloat16) {
    CHECK_THROWS_AS(data_type::validate_finite(bits, data_type::BFloat16Bits{}),
                    data_type::NonFiniteError);
  }
}
