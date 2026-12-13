#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../source/backend/hip_device/hip_device_validation.hpp"
#include "hip_device_execution_test_support.hpp"
#include "hip_device_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace contracts = kamerton::contracts;
namespace dtypes = kamerton::dtypes;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;

namespace {

TEST_CASE("Should stage offset strided stores with zero holes and exact "
          "values when reading noncontiguous elements") {
  // Given: two logical elements at positions one and three; nonlogical NaNs
  // must not be read, while unsigned values and BF16 codes remain exact.
  const float nan = std::bit_cast<float>(0x7fc0'0001U);
  std::array<float, 5U> floats{nan, 1.25F, nan, -0.0F, nan};
  const std::array<std::uint32_t, 5U> indices{99U, 17U, 99U, 0xffff'ffffU, 99U};
  const auto bf16_nan = dtypes::BFloat16::from_bits(0x7fc1U);
  std::array<dtypes::BFloat16, 5U> codes{
      bf16_nan, dtypes::BFloat16::from_bits(0x0001U),
      bf16_nan, dtypes::BFloat16::from_bits(0x8000U),
      bf16_nan,
  };
  const auto strided = [](const auto &storage) {
    return support::view(storage, std::array<std::uint64_t, 1U>{2U},
                         std::array<std::uint64_t, 1U>{2U}, 1U,
                         std::array<std::uint8_t, 1U>{0U},
                         contracts::NormalizedLayoutTransform::identity(1U));
  };
  // When: all three production staging overloads allocate physical storage.
  const auto staged_floats =
      backend::detail::stage_physical_storage(strided(floats));
  const auto staged_indices =
      backend::detail::stage_physical_storage(strided(indices));
  const auto staged_codes =
      backend::detail::stage_physical_storage(strided(codes));
  // Then: padding is zero, signed zero/subnormal codes survive, and only
  // logical nonfinite values are refused before a result can be returned.
  CHECK(staged_floats == std::vector<float>{0.0F, 1.25F, 0.0F, -0.0F, 0.0F});
  CHECK(std::bit_cast<std::uint32_t>(staged_floats.at(3U)) == 0x8000'0000U);
  CHECK(staged_indices ==
        std::vector<std::uint32_t>{0U, 17U, 0U, 0xffff'ffffU, 0U});
  CHECK(staged_codes ==
        std::vector<std::uint16_t>{0U, 0x0001U, 0U, 0x8000U, 0U});
  floats[3U] = std::numeric_limits<float>::infinity();
  codes[3U] = dtypes::BFloat16::from_bits(0x7f80U);
  CHECK_THROWS_AS(static_cast<void>(
                      backend::detail::stage_physical_storage(strided(floats))),
                  dtypes::NonFiniteError);
  CHECK_THROWS_AS(static_cast<void>(
                      backend::detail::stage_physical_storage(strided(codes))),
                  dtypes::NonFiniteError);
}

void require_device_bf16_conversion(
    const dtypes::TensorView<float> &source,
    std::span<const std::uint16_t> expected_codes,
    contracts::TensorViewClass expected_class, std::string_view role) {
  CAPTURE(role);
  const auto execution = support::bf16_device_execution();
  const auto [first, second] = support::execute_twice([&] {
    return support::device_executor().dtype_conversion_to_bf16(source,
                                                               execution);
  });

  REQUIRE(first.result.values().size() == expected_codes.size());
  REQUIRE(second.result.values().size() == expected_codes.size());
  for (std::size_t index = 0U; index < expected_codes.size(); ++index) {
    CHECK(first.result.values()[index].bits() == expected_codes[index]);
    CHECK(second.result.values()[index].bits() == expected_codes[index]);
  }
  CHECK(first.result.shape() == source.descriptor().shape());
  CHECK(first.result.view().descriptor().view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(first.result.view().descriptor().storage_identity() !=
        source.descriptor().storage_identity());
  CHECK(first.source_view_class == expected_class);
  CHECK(first.route.numeric_route == "hip_dtype_conversion_fp32_to_bf16_rne");
  CHECK(first.route.reduction_route ==
        "direct_logical_traversal_no_reduction_no_floating_atomics");
  CHECK(first.route.contraction_policy == KAMERTON_FP_CONTRACT);
  CHECK(first.route.nonfinite_status_route ==
        "device_uint32_atomic_or_persistent_nonfinite_status");
  CHECK(first.route.layout_materialization_count == 0U);
}

void require_route_refusal(
    const dtypes::TensorView<float> &source,
    const configuration::ExecutionConfiguration &execution,
    std::string_view case_id) {
  try {
    static_cast<void>(
        support::device_executor().dtype_conversion_to_bf16(source, execution));
  } catch (const backend::DeviceBackendError &error) {
    if (error.code() ==
        backend::DeviceBackendErrorCode::unsupported_execution_configuration) {
      return;
    }
  }
  throw std::runtime_error(std::string(case_id) +
                           " did not return the route refusal");
}

TEST_CASE(
    "Should execute ordinary device dtype conversion when every layout runs") {
  // Given: one logical matrix through all four positive-stride layout classes.
  const std::array<float, 6U> logical{1, 2, 3, 4, 5, 6};
  const std::array<std::uint16_t, 6U> expected{0x3F80U, 0x4000U, 0x4040U,
                                               0x4080U, 0x40A0U, 0x40C0U};
  const support::HostMatrixLayouts<float> source(logical, 2U, 3U);

  // When: each view executes twice through the BF16 device conversion kernel.
  require_device_bf16_conversion(
      source.view(contracts::TensorViewClass::contiguous_zero_offset_row_major),
      expected, contracts::TensorViewClass::contiguous_zero_offset_row_major,
      "contiguous device dtype conversion");
  require_device_bf16_conversion(
      source.view(
          contracts::TensorViewClass::transposed_or_permuted_zero_offset),
      expected, contracts::TensorViewClass::transposed_or_permuted_zero_offset,
      "transposed device dtype conversion");
  require_device_bf16_conversion(
      source.view(contracts::TensorViewClass::offset_contiguous), expected,
      contracts::TensorViewClass::offset_contiguous,
      "offset device dtype conversion");
  require_device_bf16_conversion(
      source.view(contracts::TensorViewClass::strided_noncontiguous), expected,
      contracts::TensorViewClass::strided_noncontiguous,
      "strided device dtype conversion");

  // Then: nonlogical filler NaNs remain outside the execution conversion
  // domain.
  source.require_unchanged_sentinels("dtype conversion source");
}

TEST_CASE("Should preserve boundary ranks when ordinary device dtype "
          "conversion runs") {
  // Given: an offset scalar and a rank-eight positive-stride logical tensor.
  const float nan = support::nonlogical_nan();
  const std::array<float, 2U> scalar_storage{nan, -3.5F};
  const std::array<float, 4U> rank_eight_storage{nan, 1, nan, -2};
  const std::array<std::uint16_t, 1U> expected_scalar{0xC060U};
  const std::array<std::uint16_t, 2U> expected_rank_eight{0x3F80U, 0xC000U};
  const auto scalar = support::offset_scalar(scalar_storage);
  const auto rank_eight = support::strided_rank_eight(rank_eight_storage);

  // When: both boundary ranks traverse the device logical-index mapping.
  require_device_bf16_conversion(scalar, expected_scalar,
                                 contracts::TensorViewClass::offset_contiguous,
                                 "rank-zero device dtype conversion");
  require_device_bf16_conversion(
      rank_eight, expected_rank_eight,
      contracts::TensorViewClass::strided_noncontiguous,
      "rank-eight device dtype conversion");

  // Then: the source descriptors retain their exact boundary ranks.
  CHECK(scalar.descriptor().shape().rank() == 0U);
  CHECK(rank_eight.descriptor().shape().rank() == 8U);
}

TEST_CASE("Should refuse device dtype conversion when route is unsupported") {
  // Given: one finite source and invalid dtype, provider, target, and
  // materialization identities.
  const std::array<float, 1U> storage{1};
  const auto source =
      support::contiguous(storage, std::array<std::uint64_t, 1U>{1});
  const auto cases = support::unsupported_bf16_executions();

  // When: each row submits one unsupported identity to the physical route.
  for (const auto &test_case : cases) {
    require_route_refusal(source, test_case.execution, test_case.label);
  }

  // Then: every stable row ID reached the same typed no-fallback refusal.
  CHECK(cases.size() == 4U);
}

TEST_CASE(
    "Should refuse device dtype conversion when logical input is nonfinite") {
  // Given: a late nonfinite logical value in an otherwise valid ordinary
  // source.
  const std::array<float, 3U> storage{1, 2,
                                      std::numeric_limits<float>::infinity()};
  const auto source =
      support::contiguous(storage, std::array<std::uint64_t, 1U>{3});
  const auto execution = support::bf16_device_execution();

  // When: the invalid logical value reaches ordinary finite preflight.
  // Then: refusal exposes no partial device result.
  support::require_nonfinite_error([&] {
    static_cast<void>(
        support::device_executor().dtype_conversion_to_bf16(source, execution));
  });
}

} // namespace
