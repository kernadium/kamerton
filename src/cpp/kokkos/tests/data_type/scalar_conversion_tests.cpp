#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/tensor_value_test_support.hpp"
#include "kamerton/kokkos/data_type/scalar_conversion.hpp"

namespace data_type = kamerton::kokkos::data_type;
namespace test_support = kamerton::test;

TEST_CASE("Should match direct-RNE outputs when every frozen scalar vector "
          "executes") {
  // Given: the current shared KAT; its contract and every numerical row,
  // rather than the repository copy's byte extent, define this battery.
  const test_support::ScalarConversionAsset asset =
      test_support::read_scalar_conversion_asset();
  const auto check_case = [](std::string_view case_id, bool expect_overflow,
                             auto expected, auto invoke) {
    CAPTURE(case_id);
    if (expect_overflow) {
      // Then: every finite result is exact and every overflow is refused.
      CHECK_THROWS_AS(static_cast<void>(invoke()), data_type::NonFiniteError);
    } else {
      CHECK(invoke() == expected);
    }
  };

  // When: visit_conversion_vectors exercises the stated case inputs.
  test_support::visit_conversion_vectors(
      asset.binary32_vectors, std::uint32_t{0x7f80'0000U},
      [](std::uint64_t source) {
        return data_type::convert_scalar(source, data_type::Binary32Bits{});
      },
      check_case);
  test_support::visit_conversion_vectors(
      asset.bfloat16_vectors, std::uint16_t{0x7f80U},
      [](std::uint64_t source) {
        return data_type::convert_scalar(source, data_type::BFloat16Bits{});
      },
      check_case);
}

TEST_CASE("Should retain direct bfloat16 results when binary32 double rounding "
          "differs") {
  // Given: every shared witness whose direct and intermediate routes differ.
  const test_support::ScalarConversionAsset asset =
      test_support::read_scalar_conversion_asset();

  // When: double_rounding_witnesses exercises the stated case inputs.
  for (const test_support::DoubleRoundingWitness &witness :
       test_support::double_rounding_witnesses(asset.raw_json)) {
    // Then: both routes match their frozen bits and remain distinct.
    CAPTURE(witness.case_id);
    const std::uint16_t direct = data_type::convert_scalar(
        witness.source_bits, data_type::BFloat16Bits{});
    const std::uint16_t via_binary32 =
        test_support::binary32_to_bfloat16_bits(data_type::convert_scalar(
            witness.source_bits, data_type::Binary32Bits{}));
    CHECK(direct == witness.expected_direct_bits);
    CHECK(via_binary32 == witness.expected_via_binary32_bits);
    CHECK(direct != via_binary32);
  }
}

TEST_CASE(
    "Should refuse before conversion when a binary64 source is nonfinite") {
  // Given: quiet/signaling NaNs and both infinities.
  constexpr std::uint64_t sources[]{
      0x7ff8'0000'0000'0001U,
      0x7ff0'0000'0000'0001U,
      0x7ff0'0000'0000'0000U,
      0xfff0'0000'0000'0000U,
  };

  // When: data_type::convert_scalar exercises the stated case inputs.
  for (const std::uint64_t source : sources) {
    // Then: neither route exposes a destination for any nonfinite source.
    CHECK_THROWS_AS(static_cast<void>(data_type::convert_scalar(
                        source, data_type::Binary32Bits{})),
                    data_type::NonFiniteError);
    CHECK_THROWS_AS(static_cast<void>(data_type::convert_scalar(
                        source, data_type::BFloat16Bits{})),
                    data_type::NonFiniteError);
  }
}
