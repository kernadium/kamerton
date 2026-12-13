#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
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
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "tensorpack_test_fixture.hpp"

namespace tensorpack_serialization = kamerton::tensorpack::serialization;

namespace {

using namespace kamerton::tensorpack::test_aliases;

TEST_CASE("Should match standard checksums when known messages are supplied") {
  // Given: standard CRC-32 and SHA-256 known-answer messages
  const std::string ascii = "123456789";
  const auto bytes = std::as_bytes(std::span{ascii});
  // When: TensorPack checksum primitives hash the exact bytes
  // Then: their results match the published standard answers
  expect(tensorpack_serialization::crc32_iso_hdlc(bytes) == 0xcbf43926U,
         "CRC-32 check mismatch");
  const std::span<const std::byte> empty;
  expect(tensorpack::hash_tensor_pack(empty) ==
             "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
         "empty SHA-256 check mismatch");
}

TEST_CASE("Should refuse oversized integer when family serialization width is "
          "invalid") {
  // Given: a family serialization buffer and a width above unsigned-64
  std::array<std::byte, 16U> storage{};
  std::size_t offset = 0U;

  // When: either little-endian primitive is asked to traverse nine bytes
  // Then: the bounded family leaf refuses before shifting or changing offset
  expect_format_error(
      [&storage, &offset] {
        tensorpack_serialization::write_unsigned(storage, offset, 0U, 9U);
      },
      "oversized TensorPack integer write was admitted");
  expect(offset == 0U, "refused TensorPack integer write changed its offset");
  expect_format_error(
      [&storage, &offset] {
        static_cast<void>(
            tensorpack_serialization::read_unsigned(storage, offset, 9U));
      },
      "oversized TensorPack integer read was admitted");
  expect(offset == 0U, "refused TensorPack integer read changed its offset");
}

TEST_CASE(
    "Should round trip exact bytes when retained tensorpack is admitted") {
  // Given: an authenticated retained TensorPack known-answer object
  const std::vector<std::byte> bytes = read_retained_bytes();
  // When: the object is read into records and written again
  // Then: its digest, typed contents, and complete bytes remain exact
  expect(tensorpack::hash_tensor_pack(bytes) == retained_sha256(),
         "retained SHA-256 mismatch");
  const tensorpack::TensorPack pack =
      tensorpack::read_tensor_pack(bytes, retained_sha256(), test_budget);
  expect(pack.records().size() == 1U, "retained tensor count mismatch");
  const tensorpack::TensorRecord *target = pack.find("target");
  expect(target != nullptr, "retained target tensor is missing");
  expect(target->element_data_type() == dtypes::ElementDataType::unsigned32,
         "retained target dtype mismatch");
  expect(target->shape().size() == 1U && target->shape()[0] == 4U,
         "retained target shape mismatch");
  expect(target->payload().size() == 16U, "retained target payload mismatch");

  const std::vector<std::byte> encoded =
      tensorpack::write_tensor_pack(pack.records(), test_budget);
  expect(encoded == bytes,
         "retained TensorPack did not re-encode byte-identically");
}

TEST_CASE(
    "Should preserve dtype wire codes when tensorpack records round trip") {
  // Given: every frozen TensorPack dtype code and its numerical element type
  struct WireCodeCase final {
    std::string_view case_id;
    dtypes::ElementDataType data_type;
    std::uint8_t expected_code;
  };
  constexpr std::array cases{
      WireCodeCase{"binary32-code-1", dtypes::ElementDataType::binary32, 1U},
      WireCodeCase{"binary64-code-2", dtypes::ElementDataType::binary64, 2U},
      WireCodeCase{"binary16-code-3", dtypes::ElementDataType::binary16, 3U},
      WireCodeCase{"bfloat16-code-4", dtypes::ElementDataType::bfloat16, 4U},
      WireCodeCase{"unsigned8-code-5", dtypes::ElementDataType::unsigned8, 5U},
      WireCodeCase{"signed8-code-6", dtypes::ElementDataType::signed8, 6U},
      WireCodeCase{"unsigned32-code-7", dtypes::ElementDataType::unsigned32,
                   7U},
      WireCodeCase{"unsigned64-code-8", dtypes::ElementDataType::unsigned64,
                   8U},
  };

  // When: TensorPack owns encoding and decoding of each dtype wire code
  for (const WireCodeCase &test_case : cases) {
    execute_data_driven_case(test_case.case_id, [&test_case] {
      const tensorpack::TensorRecord record(
          "dtype", test_case.data_type, {1U},
          std::vector<std::byte>(dtypes::byte_count(test_case.data_type)));
      const std::array records{record};
      const std::vector<std::byte> encoded =
          tensorpack::write_tensor_pack(records, test_budget);
      const tensorpack::TensorPack decoded = tensorpack::read_tensor_pack(
          encoded, tensorpack::hash_tensor_pack(encoded), test_budget);

      // Then: exact frozen code bytes and numerical dtype semantics round-trip
      expect(std::to_integer<std::uint8_t>(encoded[34U]) ==
                 test_case.expected_code,
             "TensorPack dtype wire code mismatch");
      expect(decoded.records().size() == 1U &&
                 decoded.records()[0].element_data_type() ==
                     test_case.data_type,
             "TensorPack dtype did not round-trip");
    });
  }
}

TEST_CASE("Should return named record when authenticated tensorpack is read by "
          "name") {
  // Given: an authenticated retained TensorPack containing the target record
  const std::vector<std::byte> bytes = read_retained_bytes();

  // When: the named-record overload reads the complete authenticated file
  const tensorpack::TensorRecord target = tensorpack::read_tensor_pack(
      bytes, retained_sha256(), "target", test_budget);

  // Then: it returns the exact typed record selected by canonical name
  expect(target.name() == "target", "named TensorPack record name mismatch");
  expect(target.element_data_type() == dtypes::ElementDataType::unsigned32,
         "named TensorPack record dtype mismatch");
  expect(target.shape().size() == 1U && target.shape()[0] == 4U,
         "named TensorPack record shape mismatch");
  expect(target.payload().size() == 16U,
         "named TensorPack record payload mismatch");
}

TEST_CASE("Should validate unselected payload when named tensor is read") {
  // Given: a canonical two-record pack whose unselected first payload is
  // mutated under a recomputed outer identity
  std::vector<std::byte> encoded = tensorpack::write_tensor_pack(
      two_uint8_records("other", std::byte{0xa5}, "target", std::byte{0x5a}),
      test_budget);
  constexpr std::size_t first_payload_offset = 128U;
  encoded[first_payload_offset] ^= std::byte{1U};

  // When: the later target is selected after complete-file authentication
  // Then: the unselected payload is still CRC-validated and the read refuses
  expect_rehashed_read_failure(
      encoded, "named read ignored an unselected payload CRC mutation",
      "target");
}

TEST_CASE("Should validate unselected name when named tensor is read") {
  // Given: a two-record pack whose unselected first name violates the frozen
  // ASCII grammar under a recomputed outer identity
  std::vector<std::byte> encoded = tensorpack::write_tensor_pack(
      two_uint8_records("other", std::byte{0xa5}, "target", std::byte{0x5a}),
      test_budget);
  constexpr std::size_t first_name_offset = 72U;
  encoded[first_name_offset] = std::byte{'O'};

  // When: the later target is selected
  // Then: engine-owned traversal validates the unselected name before output
  expect_rehashed_read_failure(
      encoded, "named read ignored an unselected noncanonical name", "target");
}

TEST_CASE(
    "Should refuse before file work when requested name is not canonical") {
  // Given: malformed requested-name input and an otherwise valid pack
  const std::vector<std::byte> bytes = read_retained_bytes();

  // When: named selection crosses the public engine-owned boundary
  try {
    static_cast<void>(tensorpack::read_tensor_pack(bytes, retained_sha256(),
                                                   "Target", test_budget));
  } catch (const tensorpack::TensorPackFormatError &error) {
    // Then: request admission owns the first refusal, before file traversal
    expect(std::string_view(error.what()) ==
               "requested tensor name is not canonical",
           "invalid requested name reported the wrong refusal");
    return;
  }
  throw std::runtime_error("noncanonical requested tensor name was admitted");
}

TEST_CASE("Should classify segments when tensor record name is validated") {
  // Given: canonical identifier and numeric segments plus empty and mixed
  // numeric-segment mutations
  const std::array<std::byte, 1U> payload{std::byte{0}};
  // When: records are constructed through the public typed boundary
  const tensorpack::TensorRecord canonical(
      "tensor.0001.weight_2", dtypes::ElementDataType::unsigned8, {1U},
      std::vector<std::byte>(payload.begin(), payload.end()));
  // Then: canonical segments are admitted and malformed segments are refused
  expect(canonical.name() == "tensor.0001.weight_2",
         "canonical segmented tensor name was not retained");
  expect_format_error(
      [&payload] {
        static_cast<void>(tensorpack::TensorRecord(
            "tensor..weight", dtypes::ElementDataType::unsigned8, {1U},
            std::vector<std::byte>(payload.begin(), payload.end())));
      },
      "empty tensor name segment was admitted");
  expect_format_error(
      [&payload] {
        static_cast<void>(tensorpack::TensorRecord(
            "tensor.1x", dtypes::ElementDataType::unsigned8, {1U},
            std::vector<std::byte>(payload.begin(), payload.end())));
      },
      "mixed numeric tensor name segment was admitted");
}

TEST_CASE(
    "Should refuse nonzero magic padding when the header is authenticated") {
  // Given: an independent empty header with the exact tag and four zero bytes
  std::array<std::byte, 32U> canonical{};
  constexpr std::string_view magic("kamerton_tpk\0\0\0\0", 16U);
  for (std::size_t index = 0U; index < magic.size(); ++index) {
    canonical[index] = static_cast<std::byte>(magic[index]);
  }
  canonical[16U] = std::byte{1};
  canonical[24U] = std::byte{64};
  expect(tensorpack::read_tensor_pack(
             canonical, tensorpack::hash_tensor_pack(canonical), test_budget)
             .records()
             .empty(),
         "canonical empty header was refused");

  // When: each magic-padding byte alone becomes nonzero under its own digest
  for (std::size_t offset = 12U; offset < 16U; ++offset) {
    auto mutated = canonical;
    mutated[offset] = std::byte{1};
    // Then: correct tag text cannot bypass comparison of any padding byte
    expect_rehashed_read_failure(mutated, "nonzero magic padding was admitted");
  }
}

TEST_CASE("Should fail closed when authenticated bytes are mutated") {
  // Given: retained TensorPack bytes with independently authenticated
  // identity, payload, padding, trailing-data, and count mutations
  const std::vector<std::byte> retained = read_retained_bytes();
  // When: each mutation is read through the complete-file facade
  // Then: authentication and canonical structural checks fail closed
  expect_format_error(
      [&retained] {
        static_cast<void>(tensorpack::read_tensor_pack(
            retained,
            "108d5f30efe52ffe0b3c492a3155ab25d04b9e3fdefae80ec062f8c032cb6ec6",
            test_budget));
      },
      "wrong external digest was admitted");

  std::vector<std::byte> crc_mutation = retained;
  crc_mutation[128] ^= std::byte{1};
  expect_rehashed_read_failure(crc_mutation,
                               "payload CRC mutation was admitted");

  std::vector<std::byte> padding_mutation = retained;
  padding_mutation[80] = std::byte{1};
  expect_rehashed_read_failure(padding_mutation,
                               "nonzero alignment padding was admitted");

  std::vector<std::byte> trailing_mutation = retained;
  trailing_mutation.push_back(std::byte{0});
  expect_rehashed_read_failure(trailing_mutation,
                               "trailing bytes were admitted");

  std::vector<std::byte> count_mutation = retained;
  count_mutation[20] = std::byte{0xff};
  count_mutation[21] = std::byte{0xff};
  count_mutation[22] = std::byte{0xff};
  count_mutation[23] = std::byte{0xff};
  const tensorpack::ResourceBudget large_count_budget{
      .maximum_file_bytes = 1U << 20U,
      .maximum_tensor_count = 0xffff'ffffU,
      .maximum_total_payload_bytes = 1U << 18U,
  };
  expect_rehashed_read_failure(count_mutation,
                               "impossible declared tensor count was admitted",
                               {}, large_count_budget);
}

} // namespace
