#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/q8_hard_case_test_support.hpp"
#include "../../../test/tensor_value_test_support.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace {

namespace optimizer = kamerton::hip::optimizer;
using Kind = optimizer::OptimizerMomentKind;
using Shape = kamerton::configuration::TensorShape;
using Extents = std::array<std::uint64_t, 1U>;

using kamerton::test::q8_hard_cases::load_hard_cases;

TEST_CASE("Should encode every stored hard-case block when q8 hard cases are "
          "encoded") {
  // Given: the canonical q8 hard cases fixture with 18 encode blocks.
  const auto cases = load_hard_cases();
  std::size_t encode_count = 0U;

  // When: the q8 block encoder encodes each stored block.
  for (const auto &hard_case : cases) {
    if (!hard_case.is_encode) {
      continue;
    }
    ++encode_count;
    CAPTURE(hard_case.id);
    std::vector<float> values(hard_case.input_words.size());
    for (std::size_t index = 0U; index < values.size(); ++index) {
      values[index] = std::bit_cast<float>(hard_case.input_words[index]);
    }
    const auto state =
        optimizer::detail::encode_q8(static_cast<Kind>(hard_case.kind), values,
                                     Shape(Extents{values.size()}));

    // Then: the encoded scale and codes match the stored canonical values.
    CHECK(state.moment_scale().size() == 1U);
    CHECK(std::bit_cast<std::uint32_t>(state.moment_scale().front()) ==
          hard_case.expected_scale_word);
    CHECK(state.moment_code().size() == hard_case.expected_codes.size());
    for (std::size_t index = 0U; index < hard_case.expected_codes.size();
         ++index) {
      CAPTURE(index);
      CHECK(state.moment_code()[index] == hard_case.expected_codes[index]);
    }

    // Then: the decoded values match the stored canonical decoded words.
    kamerton::test::require_exact_binary32_words(
        optimizer::detail::decode_q8(static_cast<Kind>(hard_case.kind), state),
        hard_case.expected_decoded_words);
  }
  CHECK(encode_count == 18U);
}

TEST_CASE("Should decode every stored hard-case block when q8 hard cases are "
          "decoded") {
  // Given: the canonical q8 hard cases fixture with all 24 blocks.
  const auto cases = load_hard_cases();
  CHECK(cases.size() == 24U);

  // When: the q8 block decoder decodes each block from its codes and scale.
  for (const auto &hard_case : cases) {
    CAPTURE(hard_case.id);
    const float scale = std::bit_cast<float>(hard_case.expected_scale_word);
    const auto state = optimizer::detail::OptimizerStateAccess::q8(
        hard_case.expected_codes, {scale},
        Shape(Extents{hard_case.expected_codes.size()}));
    const auto decoded =
        optimizer::detail::decode_q8(static_cast<Kind>(hard_case.kind), state);

    // Then: every decoded word matches the stored canonical decoded words.
    kamerton::test::require_exact_binary32_words(
        decoded, hard_case.expected_decoded_words);
  }
}

} // namespace
