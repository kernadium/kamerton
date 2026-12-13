#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>

#include "kamerton/kokkos/backend/dtype_conversion.hpp"
#include "kokkos_device_refusal_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

using HostFloatStorage = Kokkos::View<float *, Kokkos::HostSpace>;
static_assert(std::is_same_v<backend::DeviceMemorySpace, Kokkos::HostSpace> ||
              !std::constructible_from<backend::DeviceTensorView,
                                       const HostFloatStorage &,
                                       contracts::TensorViewDescriptor>);
void require_conversion(const backend::DeviceTensorView &source,
                        std::span<const float> expected,
                        contracts::TensorViewClass expected_view_class) {
  support::verify_move_only_repeated(
      [&] { return backend::device_dtype_conversion(source); },
      [&](const auto &first, const auto &second) {
        support::require_repeated_values(first.values(), second.values(),
                                         expected);
        CHECK(first.shape() == source.descriptor().shape());
        CHECK(first.values().extent(0) == expected.size());
        CHECK(first.values().data() != source.storage().data());
        CHECK(first.source_view_class() == expected_view_class);
        support::require_route(
            first.route(), "kokkos_range_policy_dtype_conversion_fp32_to_fp32",
            "direct_logical_traversal_no_reduction_no_floating_atomics");
      });
}

TEST_CASE(
    "Should convert exact logical values when every layout class executes") {
  // Given: one logical matrix in all four positive-stride layout classes.
  const std::array<float, 6U> expected{1, 2, 3, 4, 5, 6};
  const support::DeviceMatrixLayouts source(expected, 2U, 3U, "dtype_source");

  // When: each source executes twice through the Kokkos HIP kernel.
  // Then: filler NaNs remain unread and the physical source stays unchanged.
  support::run_one_role_layouts(source, "dtype conversion source",
                                [&](const auto &view, auto layout_class) {
                                  require_conversion(view, expected,
                                                     layout_class);
                                });
}

TEST_CASE(
    "Should preserve boundary ranks when ordinary dtype conversion executes") {
  // Given: an offset scalar and a rank-eight positive-stride logical tensor.
  const float quiet_nan = std::bit_cast<float>(0x7fc0'0001U);
  const std::array<float, 2U> scalar_values{quiet_nan, -3.5F};
  const std::array<float, 4U> rank_eight_values{quiet_nan, 1, quiet_nan, -2};
  auto scalar_storage = support::upload(scalar_values, "scalar_source");
  auto rank_eight_storage =
      support::upload(rank_eight_values, "rank_eight_source");
  const std::array<std::uint64_t, 0U> scalar_shape{};
  const std::array<std::uint64_t, 0U> scalar_strides{};
  const std::array<std::uint8_t, 0U> scalar_axes{};
  const std::array<std::uint64_t, 8U> rank_eight_shape{1, 1, 1, 1, 1, 1, 1, 2};
  const std::array<std::uint64_t, 8U> rank_eight_strides{4, 4, 4, 4,
                                                         4, 4, 4, 2};
  const std::array<std::uint8_t, 8U> rank_eight_axes{0, 1, 2, 3, 4, 5, 6, 7};
  const auto scalar = support::descriptor(
      scalar_storage, scalar_shape, scalar_strides, 1U, scalar_axes,
      contracts::NormalizedLayoutTransform::identity(0U));
  const auto rank_eight = support::descriptor(
      rank_eight_storage, rank_eight_shape, rank_eight_strides, 1U,
      rank_eight_axes, contracts::NormalizedLayoutTransform::identity(8U));

  // When: both boundary ranks traverse the same device index mapping.
  const std::array<float, 1U> expected_scalar{-3.5F};
  const std::array<float, 2U> expected_rank_eight{1, -2};
  require_conversion({scalar_storage, scalar}, expected_scalar,
                     contracts::TensorViewClass::offset_contiguous);
  require_conversion({rank_eight_storage, rank_eight}, expected_rank_eight,
                     contracts::TensorViewClass::strided_noncontiguous);

  // Then: the result retains each exact logical rank and extent.
  CHECK(scalar.shape().rank() == 0U);
  CHECK(rank_eight.shape().rank() == 8U);
}

TEST_CASE("Should refuse logical nonfinite input when execution conversion "
          "executes") {
  // Given: a late logical infinity in an otherwise admitted device tensor.
  const std::array<float, 3U> values{1, 2,
                                     std::numeric_limits<float>::infinity()};
  auto storage = support::upload(values, "nonfinite_source");
  const auto source_descriptor =
      support::contiguous_descriptor(storage, std::array<std::uint64_t, 1U>{3});
  const backend::DeviceTensorView source(storage, source_descriptor);

  // When: ordinary execution scans the complete logical domain.
  // Then: the result remains unpublished behind a typed non-finite refusal.
  support::require_error(
      [&] { static_cast<void>(backend::device_dtype_conversion(source)); },
      backend::DeviceErrorCode::non_finite);
}

TEST_CASE("Should refuse an unsupported dtype when device admission runs") {
  // Given: one valid allocation described as unsupported bfloat16 storage.
  const std::array<float, 2U> values{1, 2};
  auto storage = support::upload(values, "invalid_contract_source");
  const auto wrong_dtype =
      support::contiguous_descriptor(storage, std::array<std::uint64_t, 1U>{2},
                                     contracts::ElementDataType::bfloat16);

  // When: the unsupported descriptor is bound to the device allocation.
  // Then: admission returns its typed dtype refusal before execution.
  support::require_error(
      [&] {
        static_cast<void>(backend::DeviceTensorView(storage, wrong_dtype));
      },
      backend::DeviceErrorCode::unsupported_source_dtype);
}

TEST_CASE("Should refuse a mismatched extent when device admission runs") {
  // Given: a three-element descriptor and a two-element device allocation.
  const std::array<float, 2U> values{1, 2};
  auto storage = support::upload(values, "extent_mismatch_source");
  backend::DeviceFloatStorage larger_storage("larger_source", 3U);
  const auto wrong_extent = support::contiguous_descriptor(
      larger_storage, std::array<std::uint64_t, 1U>{3});

  // When: the mismatched descriptor is bound to the smaller allocation.
  // Then: admission returns its typed extent refusal before execution.
  support::require_error(
      [&] {
        static_cast<void>(backend::DeviceTensorView(storage, wrong_extent));
      },
      backend::DeviceErrorCode::storage_extent_mismatch);
}

TEST_CASE("Should refuse a forged identity when device admission runs") {
  // Given: two equal-sized allocations with identical values and a descriptor
  // authenticated for only the first allocation.
  // When: the authenticated descriptor is bound to the foreign allocation.
  // Then: admission returns its typed identity refusal before projection.
  support::require_forged_identity_refusal<backend::DeviceTensorView>(
      [](std::string_view label) {
        return support::upload(std::array<float, 2U>{1, 2}, label);
      });
}

TEST_CASE(
    "Should store real BF16 payloads when ties-to-even or signed zeros occur") {
  // Given: adjacent even/odd midpoint ties, signed zeros and subnormal limits.
  const std::array<std::uint32_t, 8U> input_bits{
      0x3f80'8000U, 0x3f81'8000U, 0xbf80'8000U, 0xbf81'8000U,
      0x0000'0000U, 0x8000'0000U, 0x0000'8000U, 0x0001'8000U};
  std::array<float, 8U> input_values{};
  for (std::size_t index = 0U; index < input_bits.size(); ++index) {
    input_values[index] = std::bit_cast<float>(input_bits[index]);
  }
  auto source_storage = support::upload(input_values, "bf16_conversion_source");
  const backend::DeviceTensorView source(
      source_storage, support::contiguous_descriptor(
                          source_storage, std::array<std::uint64_t, 1U>{8U}));

  // When: conversion creates 16-bit Kokkos::Experimental::bhalf_t device
  // storage and then widens it exactly.
  static_assert(std::is_same_v<backend::DeviceBFloat16Storage::value_type,
                               Kokkos::Experimental::bhalf_t>);
  static_assert(sizeof(backend::DeviceBFloat16Storage::value_type) == 2U);
  const auto narrowed =
      backend::device_dtype_conversion<backend::DeviceBFloat16>(source);
  const backend::DeviceBFloat16TensorView narrowed_view(
      narrowed.values(),
      support::contiguous_descriptor(narrowed.values(),
                                     std::array<std::uint64_t, 1U>{8U}));
  const auto widened = backend::device_dtype_conversion(narrowed_view);
  const auto copied =
      backend::device_dtype_conversion<backend::DeviceBFloat16>(narrowed_view);

  // Then: stored BF16 bits, not FP32 masquerading as BF16, are retained
  // exactly.
  const std::array<std::uint16_t, 8U> expected{
      0x3f80U, 0x3f82U, 0xbf80U, 0xbf82U, 0U, 0x8000U, 0U, 2U};
  const auto actual = support::download(narrowed.values());
  const auto copied_bits = support::download(copied.values());
  const auto widened_values = support::download(widened.values());
  REQUIRE(actual.size() == expected.size());
  CHECK(actual == copied_bits);
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CAPTURE(index);
    CHECK(actual[index] == expected[index]);
    CHECK(std::bit_cast<std::uint32_t>(widened_values[index]) ==
          static_cast<std::uint32_t>(expected[index]) << 16U);
  }
  CHECK(narrowed.route().numeric_route ==
        "kokkos_range_policy_dtype_conversion_fp32_to_bf16_rne");
  CHECK(widened.route().numeric_route ==
        "kokkos_range_policy_dtype_conversion_bf16_to_fp32");
  CHECK(copied.values().data() != narrowed.values().data());
}

TEST_CASE(
    "Should refuse the conversion store when BF16 output would be nonfinite") {
  // Given: a finite FP32 value whose nearest BF16 value is infinity.
  const std::array<float, 1U> values{std::numeric_limits<float>::max()};
  auto storage = support::upload(values, "bf16_store_overflow");
  const backend::DeviceTensorView source(
      storage, support::contiguous_descriptor(
                   storage, std::array<std::uint64_t, 1U>{1U}));

  // When: the selected output dtype performs its one RNE store.
  // Then: the fresh output is not published after narrowing overflow.
  support::require_error(
      [&] {
        static_cast<void>(
            backend::device_dtype_conversion<backend::DeviceBFloat16>(source));
      },
      backend::DeviceErrorCode::non_finite);
}

} // namespace
