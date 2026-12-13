#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <bit>
#include <cstdint>
#include <vector>

#include "../../../test/tensor_value_test_support.hpp"
#include "kamerton/determinism/philox4x32.hpp"
#include "kamerton/kokkos/random_number_generation/random_number_generation.hpp"

namespace determinism = kamerton::determinism;
namespace rng = kamerton::kokkos::random_number_generation;
namespace test_support = kamerton::test;

TEST_CASE(
    "Should match frozen Philox KATs when the shared implementation executes") {
  // Given: every official Random123 Philox4x32-10 known-answer vector.
  constexpr auto vectors =
      test_support::official_philox_kat_vectors<determinism::PhiloxBlock>();

  // When: determinism::philox4x32_10 exercises the stated case inputs.
  for (const auto &vector : vectors) {
    CAPTURE(vector.case_id);
    // Then: the exact implementation linked into cpp_kokkos matches every word.
    CHECK(determinism::philox4x32_10(vector.counter, vector.key_low,
                                     vector.key_high) == vector.expected);
  }
}

TEST_CASE("Should preserve shared random access when Kokkos consumers query a "
          "stream") {
  // Given: a registered stream and an address at the last lane of a block.
  const rng::RandomStream stream =
      rng::construct_stream(0x1000'0000'0000'0001ULL, 0xa409'3822'299f'31d0ULL);

  // When: three words cross the counter-block boundary.
  const std::vector<std::uint32_t> words =
      rng::generate_words(stream, rng::WordOffset("3"), 3U);

  // Then: cpp_kokkos observes the frozen words from the single shared C++ leaf.
  CHECK(words ==
        std::vector<std::uint32_t>{0xf374'0983U, 0x87e0'5ecbU, 0x523f'ad64U});
}

TEST_CASE("Should retain shared admission when random conversion boundaries "
          "are exercised") {
  // Given: the largest raw word and invalid stream/address identities.
  // When: rng::uniform_fraction exercises the stated case inputs.
  // Then: the exact full24 conversion is exposed without weakening typed
  // admission.
  CHECK(std::bit_cast<std::uint32_t>(rng::uniform_fraction(0xffff'ffffU)) ==
        0x3f7f'ffffU);
  CHECK_THROWS_AS(static_cast<void>(rng::construct_stream(0U, 0U)),
                  rng::RandomInputError);
  CHECK_THROWS_AS(static_cast<void>(rng::WordOffset(0U, 4U)),
                  rng::RandomInputError);
}
