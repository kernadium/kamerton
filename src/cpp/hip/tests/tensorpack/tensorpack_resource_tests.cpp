#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/dtypes/element_data_type.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "tensorpack_test_fixture.hpp"

namespace {

using namespace kamerton::tensorpack::test_aliases;

TEST_CASE("Should refuse structure when authenticated fields are mutated") {
  // Given: independently authenticated mutations spanning each fixed header,
  // record-shape, extent, and name admission boundary
  struct MutationCase final {
    std::string_view case_id;
    std::size_t offset;
    std::byte value;
  };
  constexpr std::array cases{
      MutationCase{"magic", 0U, std::byte{'x'}},
      MutationCase{"major-version", 16U, std::byte{2U}},
      MutationCase{"alignment", 24U, std::byte{32U}},
      MutationCase{"file-flags", 28U, std::byte{1U}},
      MutationCase{"rank", 35U, std::byte{9U}},
      MutationCase{"record-flags", 36U, std::byte{1U}},
      MutationCase{"element-count", 40U, std::byte{5U}},
      MutationCase{"payload-byte-count", 48U, std::byte{15U}},
      MutationCase{"reserved", 60U, std::byte{1U}},
      MutationCase{"zero-dimension", 64U, std::byte{0U}},
      MutationCase{"name-grammar", 72U, std::byte{'T'}},
  };
  const std::vector<std::byte> retained = read_retained_bytes();

  // When: every mutation is read under its newly computed outer identity
  for (const MutationCase &test_case : cases) {
    execute_data_driven_case(test_case.case_id, [&retained, &test_case] {
      std::vector<std::byte> mutation = retained;
      mutation[test_case.offset] = test_case.value;

      // Then: inner canonical validation independently refuses the mutation
      expect_format_error(
          [&mutation] {
            static_cast<void>(tensorpack::read_tensor_pack(
                mutation, tensorpack::hash_tensor_pack(mutation), test_budget));
          },
          "authenticated TensorPack structural mutation was admitted");
    });
  }

  std::vector<std::byte> truncated = retained;
  truncated.pop_back();
  expect_format_error(
      [&truncated] {
        static_cast<void>(tensorpack::read_tensor_pack(
            truncated, tensorpack::hash_tensor_pack(truncated), test_budget));
      },
      "authenticated truncated TensorPack payload was admitted");
}

TEST_CASE("Should round trip scalar when rank is zero") {
  // Given: the canonical rank-zero representation with one fp32 element
  const tensorpack::TensorRecord scalar(
      "scalar", dtypes::ElementDataType::binary32, {},
      {std::byte{0U}, std::byte{0U}, std::byte{0x80U}, std::byte{0x3fU}});
  const std::array records{scalar};

  // When: the scalar is encoded and decoded through cpp_hip traversal
  const std::vector<std::byte> encoded =
      tensorpack::write_tensor_pack(records, test_budget);
  const tensorpack::TensorPack decoded = tensorpack::read_tensor_pack(
      encoded, tensorpack::hash_tensor_pack(encoded), test_budget);

  // Then: rank, element count, dtype, and exact payload bits are retained
  expect(decoded.records().size() == 1U &&
             decoded.records()[0].shape().empty() &&
             decoded.records()[0].element_count() == 1U &&
             decoded.records()[0] == scalar,
         "rank-zero TensorPack scalar did not round-trip exactly");
}

TEST_CASE("Should refuse duplicate names when authenticated bytes are read") {
  // Given: a two-record canonical pack mutated so its second five-byte name
  // duplicates its first under a recomputed outer identity
  std::vector<std::byte> encoded = tensorpack::write_tensor_pack(
      two_uint8_records("alpha", std::byte{1U}, "bravo", std::byte{2U}),
      test_budget);
  constexpr std::size_t second_name_offset = 169U;
  constexpr std::array<std::byte, 5U> duplicate_name{
      std::byte{'a'}, std::byte{'l'}, std::byte{'p'},
      std::byte{'h'}, std::byte{'a'},
  };
  std::copy(duplicate_name.begin(), duplicate_name.end(),
            std::span{encoded}.subspan(second_name_offset).begin());

  // When: complete engine-owned traversal reaches the duplicate
  // Then: strict unsigned-byte ordering refuses it before exposing output
  expect_rehashed_read_failure(
      encoded, "authenticated duplicate TensorPack names were admitted");
}

TEST_CASE("Should refuse noncanonical structure when records are constructed") {
  // Given: noncanonical names and record ordering
  // When: public TensorPack value constructors receive those structures
  // Then: neither invalid structure is materialized
  expect_format_error(
      [] {
        static_cast<void>(tensorpack::TensorRecord(
            "tensor.1x", dtypes::ElementDataType::unsigned8, {1U},
            {std::byte{0}}));
      },
      "mixed numeric name segment was admitted");

  const tensorpack::TensorRecord later("z", dtypes::ElementDataType::unsigned8,
                                       {1U}, {std::byte{0}});
  const tensorpack::TensorRecord earlier(
      "a", dtypes::ElementDataType::unsigned8, {1U}, {std::byte{0}});
  expect_format_error(
      [&later, &earlier] {
        static_cast<void>(tensorpack::TensorPack({later, earlier}));
      },
      "noncanonical record order was admitted");
}

TEST_CASE(
    "Should refuse unknown dtype code when authenticated tensorpack is read") {
  // Given: retained bytes whose authenticated TensorPack dtype byte is the
  // first unassigned wire code
  std::vector<std::byte> unknown_dtype = read_retained_bytes();
  unknown_dtype[34U] = std::byte{9U};
  const std::string authenticated_sha256 =
      tensorpack::hash_tensor_pack(unknown_dtype);

  // When: the complete file passes outer authentication and reaches the
  // TensorPack-owned dtype decoder
  try {
    static_cast<void>(tensorpack::read_tensor_pack(
        unknown_dtype, authenticated_sha256, test_budget));
  } catch (const tensorpack::TensorPackFormatError &error) {
    // Then: code 9 is refused by the TensorPack wire registry
    expect(std::string_view(error.what()) ==
               "unknown TensorPack data type code",
           "unknown TensorPack dtype code reported the wrong refusal");
    return;
  }
  throw std::runtime_error(
      "authenticated TensorPack dtype code 9 was admitted");
}

TEST_CASE("Should refuse unknown data type when tensor record is constructed") {
  // Given: an enum representation outside the closed element-data-type roster
  constexpr auto unknown = static_cast<dtypes::ElementDataType>(0xffU);

  // When: a TensorPack record is constructed with that unknown representation
  // Then: construction reports a format error before doing width arithmetic
  expect_format_error(
      [] {
        static_cast<void>(tensorpack::TensorRecord("unknown_dtype", unknown,
                                                   {1U}, {std::byte{0}}));
      },
      "unknown TensorPack element data type was admitted");
}

TEST_CASE(
    "Should refuse before materialization when resource budget is exceeded") {
  // Given: authenticated retained bytes and a smaller caller resource budget
  const std::vector<std::byte> retained = read_retained_bytes();
  const tensorpack::ResourceBudget too_small{
      .maximum_file_bytes = retained.size() - 1U,
      .maximum_tensor_count = 32U,
      .maximum_total_payload_bytes = 1U << 18U,
  };
  // When: the complete TensorPack is read under that budget
  // Then: the file is refused before tensor payload materialization
  expect_format_error(
      [&retained, too_small] {
        static_cast<void>(tensorpack::read_tensor_pack(
            retained, retained_sha256(), too_small));
      },
      "over-budget TensorPack was admitted");
}

TEST_CASE("Should apply exact size boundary when write budget is tight") {
  // Given: reverse-ordered records whose unequal payloads cross different
  // alignment boundaries by order. Canonical a(1) then z(24) is 216 bytes;
  // the supplied z(24) then a(1) traversal would be 257 bytes.
  const tensorpack::TensorRecord later(
      "z", dtypes::ElementDataType::unsigned8, {24U},
      std::vector<std::byte>(24U, std::byte{2}));
  const tensorpack::TensorRecord earlier(
      "a", dtypes::ElementDataType::unsigned8, {1U}, {std::byte{1}});
  const std::array records{later, earlier};
  const std::vector<std::byte> expected =
      tensorpack::write_tensor_pack(records, test_budget);
  expect(expected.size() == 216U,
         "canonical-order TensorPack fixture size changed");
  const tensorpack::ResourceBudget exact_budget{
      .maximum_file_bytes = expected.size(),
      .maximum_tensor_count = 2U,
      .maximum_total_payload_bytes = 25U,
  };

  // When: canonical ordering is preflighted at the exact file-size boundary
  const std::vector<std::byte> observed =
      tensorpack::write_tensor_pack(records, exact_budget);

  // Then: the exact admissible representation is accepted, while one byte
  // less is refused
  expect(observed == expected,
         "exact canonical TensorPack write budget changed output bytes");
  const tensorpack::ResourceBudget short_budget{
      .maximum_file_bytes = expected.size() - 1U,
      .maximum_tensor_count = 2U,
      .maximum_total_payload_bytes = 25U,
  };
  expect_format_error(
      [&records, short_budget] {
        static_cast<void>(tensorpack::write_tensor_pack(records, short_budget));
      },
      "below-boundary TensorPack write budget was admitted");
}

TEST_CASE(
    "Should preserve duplicate diagnostic when write budget is too small") {
  // Given: duplicate record names and a budget that would also refuse them
  const auto records =
      two_uint8_records("duplicate", std::byte{1}, "duplicate", std::byte{2});
  constexpr tensorpack::ResourceBudget zero_budget{
      .maximum_file_bytes = 0U,
      .maximum_tensor_count = 0U,
      .maximum_total_payload_bytes = 0U,
  };

  // When: allocation-free write preflight evaluates the invalid request
  try {
    static_cast<void>(tensorpack::write_tensor_pack(records, zero_budget));
  } catch (const tensorpack::TensorPackFormatError &error) {
    // Then: the pre-existing duplicate-name diagnostic retains precedence
    expect(std::string_view(error.what()) == "duplicate TensorPack tensor name",
           "write preflight changed duplicate-name error precedence");
    return;
  }
  throw std::runtime_error("duplicate TensorPack records were admitted");
}

} // namespace
