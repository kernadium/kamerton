#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/tensor_value_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"
#include "kamerton/dtypes/element_data_type.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"

namespace dtypes = kamerton::dtypes;
namespace test_support = kamerton::test;

namespace {

using test_support::execute_data_driven_case;
using test_support::expect;

TEST_CASE("Should round trip identity when data type is admitted") {
  // Given: every admitted numerical element-data-type identity
  struct IdentityCase final {
    std::string_view case_id;
    dtypes::ElementDataType data_type;
  };
  const std::vector<IdentityCase> cases{
      {"binary32", dtypes::ElementDataType::binary32},
      {"binary64", dtypes::ElementDataType::binary64},
      {"binary16", dtypes::ElementDataType::binary16},
      {"bfloat16", dtypes::ElementDataType::bfloat16},
      {"unsigned8", dtypes::ElementDataType::unsigned8},
      {"signed8", dtypes::ElementDataType::signed8},
      {"unsigned32", dtypes::ElementDataType::unsigned32},
      {"unsigned64", dtypes::ElementDataType::unsigned64},
  };
  // When: each identity is formatted, parsed, and measured
  // Then: its identity round-trips and its numerical width remains nonzero
  for (const IdentityCase &test_case : cases) {
    execute_data_driven_case(test_case.case_id, [&test_case] {
      expect(dtypes::element_data_type_from_identifier(dtypes::identifier(
                 test_case.data_type)) == test_case.data_type,
             "data-type identifier round-trip mismatch");
      expect(dtypes::byte_count(test_case.data_type) > 0U,
             "data-type byte count is zero");
    });
  }
}

TEST_CASE("Should refuse identity operations when enum value is not admitted") {
  // Given: an enum representation outside the closed element-data-type roster
  constexpr auto unknown = static_cast<dtypes::ElementDataType>(0xffU);

  // When: each public numerical-type operation receives the unknown value
  // Then: every numerical-type operation rejects it instead of returning a
  // sentinel
  test_support::expect_throws<std::invalid_argument>(
      [] { static_cast<void>(dtypes::identifier(unknown)); },
      "unknown data-type identifier operation was admitted");
  test_support::expect_throws<std::invalid_argument>(
      [] { static_cast<void>(dtypes::byte_count(unknown)); },
      "unknown data-type byte-count operation was admitted");
}

TEST_CASE("Should match shared bits when binary64 is converted directly") {
  // Given: authenticated shared binary64 conversion known-answer vectors
  const test_support::ScalarConversionAsset asset =
      test_support::read_scalar_conversion_asset();
  const auto check_case = [](std::string_view case_id, bool expect_overflow,
                             auto expected, auto invoke,
                             std::string_view overflow_message,
                             std::string_view mismatch_message) {
    execute_data_driven_case(case_id, [&] {
      if (expect_overflow) {
        test_support::expect_throws<dtypes::NonFiniteError>(
            [&] { static_cast<void>(invoke()); }, overflow_message);
      } else {
        expect(invoke() == expected, mismatch_message);
      }
    });
  };

  // When: each source is converted directly to its destination format
  // Then: every result matches the frozen destination bit pattern
  test_support::visit_conversion_vectors(
      asset.binary32_vectors, std::uint32_t{0x7f80'0000U},
      [](std::uint64_t source) {
        return dtypes::convert_scalar(source, dtypes::Binary32Bits{});
      },
      [&](std::string_view case_id, bool expect_overflow,
          std::uint32_t expected, auto invoke) {
        check_case(case_id, expect_overflow, expected, invoke,
                   "binary32 execution overflow was admitted",
                   "binary32 direct-RNE mismatch");
      });
  test_support::visit_conversion_vectors(
      asset.bfloat16_vectors, std::uint16_t{0x7f80U},
      [](std::uint64_t source) {
        return dtypes::convert_scalar(source, dtypes::BFloat16Bits{});
      },
      [&](std::string_view case_id, bool expect_overflow,
          std::uint16_t expected, auto invoke) {
        check_case(case_id, expect_overflow, expected, invoke,
                   "bfloat16 execution overflow was admitted",
                   "bfloat16 direct-RNE mismatch");
      });
}

TEST_CASE("Should accept exact bits when ordinary finite validation receives "
          "finite values") {
  // Given: representative normal, subnormal, zero, and maximum finite values
  const std::array<std::uint64_t, 4U> binary64{0U, 1U, 0x3ff0'0000'0000'0000U,
                                               0x7fef'ffff'ffff'ffffU};
  const std::array<std::uint32_t, 4U> binary32{0U, 1U, 0x3f80'0000U,
                                               0x7f7f'ffffU};
  const std::array<std::uint16_t, 4U> bfloat16{0U, 1U, 0x3f80U, 0x7f7fU};
  // When: ordinary finite validation examines every admitted representation
  // Then: every finite encoding is accepted without rewriting its bits
  for (const std::uint64_t bits : binary64) {
    dtypes::validate_finite(bits, dtypes::Binary64Bits{});
  }
  for (const std::uint32_t bits : binary32) {
    dtypes::validate_finite(bits, dtypes::Binary32Bits{});
  }
  for (const std::uint16_t bits : bfloat16) {
    dtypes::validate_finite(bits, dtypes::BFloat16Bits{});
  }
}

TEST_CASE("Should refuse exact bits when ordinary finite validation receives "
          "nonfinite values") {
  // Given: NaN and both infinities in every supported floating representation
  const std::array<std::uint64_t, 3U> binary64{
      0x7ff8'0000'0000'0001U, 0x7ff0'0000'0000'0000U, 0xfff0'0000'0000'0000U};
  const std::array<std::uint32_t, 3U> binary32{0x7fc0'0001U, 0x7f80'0000U,
                                               0xff80'0000U};
  const std::array<std::uint16_t, 3U> bfloat16{0x7fc1U, 0x7f80U, 0xff80U};
  // When: ordinary finite validation examines every non-finite encoding
  // Then: each representation receives the typed non-finite refusal
  for (const std::uint64_t bits : binary64) {
    test_support::expect_throws<dtypes::NonFiniteError>(
        [bits] { dtypes::validate_finite(bits, dtypes::Binary64Bits{}); },
        "binary64 non-finite value was admitted");
  }
  for (const std::uint32_t bits : binary32) {
    test_support::expect_throws<dtypes::NonFiniteError>(
        [bits] { dtypes::validate_finite(bits, dtypes::Binary32Bits{}); },
        "binary32 non-finite value was admitted");
  }
  for (const std::uint16_t bits : bfloat16) {
    test_support::expect_throws<dtypes::NonFiniteError>(
        [bits] { dtypes::validate_finite(bits, dtypes::BFloat16Bits{}); },
        "bfloat16 non-finite value was admitted");
  }
}

TEST_CASE("Should refuse before result when scalar conversion receives "
          "nonfinite source") {
  // Given: a binary64 NaN source for each authenticated direct conversion route
  constexpr std::uint64_t source_bits = 0x7ff8'0000'0000'0001U;
  // When: scalar conversion is attempted through both destination routes
  // Then: ordinary source validation refuses before either result can be
  // returned
  test_support::expect_throws<dtypes::NonFiniteError>(
      [] {
        static_cast<void>(
            dtypes::convert_scalar(source_bits, dtypes::Binary32Bits{}));
      },
      "binary32 scalar route admitted a non-finite source");
  test_support::expect_throws<dtypes::NonFiniteError>(
      [] {
        static_cast<void>(
            dtypes::convert_scalar(source_bits, dtypes::BFloat16Bits{}));
      },
      "bfloat16 scalar route admitted a non-finite source");
}

TEST_CASE("Should discriminate direct route when binary32 would double round") {
  // Given: shared witnesses that separate direct and double-rounded routes
  const test_support::ScalarConversionAsset asset =
      test_support::read_scalar_conversion_asset();
  // When: direct and binary32-intermediate routes convert every witness
  // Then: both match their frozen bits and remain observably distinct
  for (const test_support::DoubleRoundingWitness &witness :
       test_support::double_rounding_witnesses(asset.raw_json)) {
    execute_data_driven_case(witness.case_id, [&witness] {
      const std::uint16_t direct =
          dtypes::convert_scalar(witness.source_bits, dtypes::BFloat16Bits{});
      const std::uint16_t via_binary32 =
          test_support::binary32_to_bfloat16_bits(dtypes::convert_scalar(
              witness.source_bits, dtypes::Binary32Bits{}));
      expect(direct == witness.expected_direct_bits, "direct witness mismatch");
      expect(via_binary32 == witness.expected_via_binary32_bits,
             "via-binary32 witness mismatch");
      expect(direct != via_binary32,
             "double-rounding witness did not discriminate");
    });
  }
}

} // namespace
