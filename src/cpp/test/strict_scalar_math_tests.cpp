#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cstdint>

#include "kamerton/determinism/strict_scalar_math.hpp"

namespace determinism = kamerton::determinism;

TEST_CASE("Should retain every exact scalar observation when the frozen "
          "battery executes") {
  // Given: the existing shared scalar provider and its fixed witness inventory.
  using Operation = determinism::StrictScalarOperation;

  // When: the complete battery is observed rather than short-circuiting.
  const auto results = determinism::observe_strict_scalar_semantics();

  // Then: every operation retains its actual words and the same predicate vote.
  REQUIRE(results.size() == 25U);
  CHECK(std::ranges::all_of(results,
                            &determinism::StrictScalarWitnessResult::passed));
  CHECK(determinism::strict_scalar_semantics_supported() ==
        std::ranges::all_of(results,
                            &determinism::StrictScalarWitnessResult::passed));
  CHECK(results[0U].operation == Operation::add_then_subtract);
  CHECK(results[0U].binary_width == 64U);
  CHECK(results[0U].operand_bits[0U] == 0x4340'0000'0000'0000ULL);
  CHECK(results[0U].observed_bits == 0U);
  CHECK(results[3U].operation == Operation::fused_multiply_add);
  CHECK(results[3U].observed_bits == 0xbc90'0000'0000'0000ULL);
  CHECK(results[9U].operation == Operation::divide);
  CHECK(results[9U].operand_bits[0U] == 1U);
  CHECK(results[9U].observed_bits == 0U);
  CHECK(results[10U].observed_bits == 2U);
  CHECK(results[11U].operation == Operation::square_root);
  CHECK(results[11U].observed_bits == 0x1a35'04f3U);
  CHECK(std::ranges::count(
            results, Operation::logarithm,
            &determinism::StrictScalarWitnessResult::operation) == 12);
  CHECK(results.back().operand_bits[0U] == 0x7f7f'ffffU);
  CHECK(results.back().observed_bits == 0x42b1'7218U);
}

TEST_CASE(
    "Should preserve a failed scalar observation when its result differs") {
  // Given: an owned observation copied from the fixed battery.
  auto observation = determinism::observe_strict_scalar_semantics().front();

  // When: its observed word differs from its expected word.
  observation.observed_bits ^= std::uint64_t{1U};

  // Then: the predicate is false without replacing the evidence word.
  CHECK_FALSE(observation.passed());
  CHECK(observation.observed_bits == 1U);
  CHECK(observation.expected_bits == 0U);
}
