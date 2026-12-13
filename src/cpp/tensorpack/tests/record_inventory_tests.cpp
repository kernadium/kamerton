#include "doctest/doctest.h"

#include <array>

#include "kamerton/tensorpack/record_inventory.hpp"

namespace tensorpack = kamerton::tensorpack;

TEST_CASE(
    "Should derive physical inventory when TensorPack bytes authenticate") {
  // Given: two differently ranked records in the single shared wire format.
  const std::array records{
      tensorpack::TensorRecord(
          "a", kamerton::dtypes::ElementDataType::unsigned8, {3U},
          {std::byte{1U}, std::byte{2U}, std::byte{3U}}),
      tensorpack::TensorRecord("z",
                               kamerton::dtypes::ElementDataType::unsigned64,
                               {}, std::vector<std::byte>(8U, std::byte{0U}))};
  const auto budget = tensorpack::record_resource_budget(records);
  const auto bytes = tensorpack::write_tensor_pack(records, budget);
  // When: the complete authenticated file supplies its own physical extents.
  const auto inventory = tensorpack::authenticated_record_inventory(
      bytes, tensorpack::hash_tensor_pack(bytes), budget);
  // Then: dtype, dimensions and aligned offsets describe the retained bytes.
  REQUIRE(inventory.size() == 2U);
  CHECK(inventory[0U].name == "a");
  CHECK(inventory[0U].dtype_code == 5U);
  CHECK(inventory[0U].shape_dimensions == std::vector<std::uint64_t>{3U});
  CHECK(inventory[0U].payload_offset_bytes == 128U);
  CHECK(inventory[0U].payload_byte_count == 3U);
  CHECK(inventory[1U].dtype_code == 8U);
  CHECK(inventory[1U].shape_dimensions.empty());
  CHECK(inventory[1U].payload_offset_bytes == 192U);
  CHECK_THROWS_AS(static_cast<void>(tensorpack::authenticated_record_inventory(
                      bytes, std::string(64U, '0'), budget)),
                  tensorpack::TensorPackFormatError);
}

TEST_CASE("Should refuse every nonzero magic padding byte when the shared "
          "reader authenticates it") {
  // Given: the ordinary writer's authenticated one-record file, shared by
  // Kokkos host tests.
  const std::array records{tensorpack::TensorRecord(
      "a", kamerton::dtypes::ElementDataType::unsigned8, {1U},
      {std::byte{7U}})};
  const auto budget = tensorpack::record_resource_budget(records);
  const auto bytes = tensorpack::write_tensor_pack(records, budget);
  for (std::size_t offset = 12U; offset < 16U; ++offset) {
    REQUIRE(bytes[offset] == std::byte{0U});
    auto changed = bytes;
    changed[offset] = std::byte{1U};
    // When: the corrupted containing file is honestly rehashed, not rejected by
    // stale SHA.

    // Then: each reserved magic byte is still a mandatory structural check.
    CHECK_THROWS_AS(
        static_cast<void>(tensorpack::read_tensor_pack(
            changed, tensorpack::hash_tensor_pack(changed), budget)),
        tensorpack::TensorPackFormatError);
  }
}
