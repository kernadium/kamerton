#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../../../test/tensor_layout_test_support.hpp"
#include "../../../test/tensor_value_test_support.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/data_type/tensor_conversion.hpp"

namespace contracts = kamerton::contracts;
namespace data_type = kamerton::kokkos::data_type;
namespace test_support = kamerton::test;

namespace {

static_assert(!test_support::AdmitsTemporaryTensorView<
              data_type::TensorView<double>, std::array<double, 1U>,
              contracts::TensorViewDescriptor>);
static_assert(!test_support::AdmitsTemporaryTensorView<
              data_type::TensorView<double>, std::vector<double>,
              contracts::TensorViewDescriptor>);
static_assert(!test_support::MakesTemporaryContiguousTensorView<
              data_type::TensorView<double>, std::array<double, 1U>,
              ::kamerton::configuration::TensorShape>);
static_assert(!test_support::MakesTemporaryContiguousTensorView<
              data_type::TensorView<double>, std::vector<double>,
              ::kamerton::configuration::TensorShape>);

TEST_CASE("Should convert strided tensors when both authenticated direct "
          "routes execute") {
  // Given: four logical values separated by finite filler storage.
  const std::array<double, 7U> storage{1.0, -91.0, 2.0, -92.0, 3.0, -93.0, 4.0};
  const auto storage_snapshot = storage;
  const auto source = data_type::TensorView<double>::admit(
      storage, test_support::strided_matrix_descriptor(
                   2U, 2U, storage.size(),
                   contracts::StorageIdentity::for_owner(storage),
                   contracts::ElementDataType::binary64));

  // When: the Kokkos-family dtypes consumer traverses both direct-RNE routes.
  const auto binary32 =
      data_type::convert_tensor(source, data_type::Binary32Bits{});
  const auto bfloat16 =
      data_type::convert_tensor(source, data_type::BFloat16Bits{});

  // Then: results are exact, canonical, fresh, and route-authenticated.
  constexpr std::array<std::uint32_t, 4U> expected_binary32{
      0x3f80'0000U, 0x4000'0000U, 0x4040'0000U, 0x4080'0000U};
  constexpr std::array<std::uint16_t, 4U> expected_bfloat16{0x3f80U, 0x4000U,
                                                            0x4040U, 0x4080U};
  REQUIRE(binary32.destination().values().size() == expected_binary32.size());
  REQUIRE(bfloat16.destination().values().size() == expected_bfloat16.size());
  for (std::size_t index = 0U; index < expected_binary32.size(); ++index) {
    CHECK(
        std::bit_cast<std::uint32_t>(binary32.destination().values()[index]) ==
        expected_binary32[index]);
    CHECK(bfloat16.destination().values()[index].bits() ==
          expected_bfloat16[index]);
  }
  const auto binary32_view = binary32.destination().view();
  const auto bfloat16_view = bfloat16.destination().view();
  CHECK(binary32_view.descriptor().view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(bfloat16_view.descriptor().view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(binary32_view.descriptor().storage_identity() !=
        source.descriptor().storage_identity());
  CHECK(bfloat16_view.descriptor().storage_identity() !=
        source.descriptor().storage_identity());
  CHECK(binary32_view.descriptor().storage_identity() !=
        bfloat16_view.descriptor().storage_identity());
  CHECK(binary32.executed_route() ==
        data_type::TensorConversionRoute::binary64_to_binary32_direct_rne_v1);
  CHECK(bfloat16.executed_route() ==
        data_type::TensorConversionRoute::binary64_to_bfloat16_direct_rne_v1);
  CHECK(data_type::identifier(binary32.executed_route()) ==
        "fp64_to_fp32_direct_rne_v1");
  CHECK(data_type::identifier(bfloat16.executed_route()) ==
        "fp64_to_bf16_direct_rne_v1");
  CHECK(binary32.materialization_count() == 0U);
  CHECK(bfloat16.materialization_count() == 0U);
  CHECK(storage == storage_snapshot);
}

TEST_CASE("Should preserve direct bfloat16 conversion when double rounding "
          "would differ") {
  // Given: a frozen witness whose fp64->bf16 and fp64->fp32->bf16 bits differ.
  const std::array<double, 1U> storage{
      std::bit_cast<double>(0x3ff0'1000'0800'0000ULL)};
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 0U>{});
  const auto source = data_type::TensorView<double>::contiguous(storage, shape);

  // When: the public tensor route converts directly to bfloat16.
  const auto result =
      data_type::convert_tensor(source, data_type::BFloat16Bits{});

  // Then: it retains the frozen direct result rather than the fp32 route's bit.
  REQUIRE(result.destination().values().size() == 1U);
  CHECK(result.destination().values().front().bits() == 0x3f81U);
  CHECK(result.destination().values().front().bits() != 0x3f80U);
}

TEST_CASE("Should publish no result when a late tensor value is nonfinite") {
  // Given: a late logical infinity in otherwise finite contiguous storage.
  const std::array<double, 3U> storage{1.0, 2.0,
                                       std::numeric_limits<double>::infinity()};
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 1U>{3U});
  const auto source = data_type::TensorView<double>::contiguous(storage, shape);
  std::optional<data_type::TensorConversionResult<float>> result;

  // When: conversion reaches that final logical element.
  CHECK_THROWS_AS(result.emplace(data_type::convert_tensor(
                      source, data_type::Binary32Bits{})),
                  data_type::NonFiniteError);

  // Then: no partially converted destination escapes and source bits persist.
  CHECK_FALSE(result.has_value());
  CHECK(std::bit_cast<std::uint64_t>(storage.back()) ==
        0x7ff0'0000'0000'0000ULL);
}

TEST_CASE("Should refuse conversion when storage authentication or dtype "
          "mismatches") {
  // Given: a descriptor authenticated to one allocation and a wrong dtype.
  const std::array<double, 2U> storage{1.0, 2.0};
  const std::array<double, 2U> foreign{1.0, 2.0};
  const auto descriptor = [&](contracts::ElementDataType data_type) {
    return test_support::contiguous_layout_descriptor(
        std::array<std::uint64_t, 1U>{2U}, storage.size(),
        contracts::StorageIdentity::for_owner(storage), data_type);
  };

  // When: admit exercises the stated case inputs.
  // Then: admission refuses both before logical traversal can begin.
  CHECK_THROWS_AS(
      static_cast<void>(data_type::TensorView<double>::admit(
          foreign, descriptor(contracts::ElementDataType::binary64))),
      std::invalid_argument);
  CHECK_THROWS_AS(
      static_cast<void>(data_type::TensorView<double>::admit(
          storage, descriptor(contracts::ElementDataType::binary32))),
      std::invalid_argument);
}

} // namespace
