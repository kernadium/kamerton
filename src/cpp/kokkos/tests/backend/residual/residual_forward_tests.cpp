#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>

#include "../kokkos_device_refusal_test_support.hpp"
#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/residual_forward.hpp"

namespace backend = kamerton::kokkos::backend;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE(
    "Should execute ordinary residual forward when every layout class runs") {
  // Given: one exact addition in all matrix classes, with NaN fillers outside
  // every logical domain.
  const std::array<float, 4U> expected{1.5F, 2, 2, 6};
  const support::DeviceMatrixLayouts residual_layouts({1, -2, 3, 4}, 2U, 2U,
                                                      "residual_fwd_residual");
  const support::DeviceMatrixLayouts down_layouts({0.5F, 4, -1, 2}, 2U, 2U,
                                                  "residual_fwd_down");

  // When: the same logical addition executes through two device allocations.
  // Then: output bits repeat across every admitted layout without reading
  // sentinels.
  support::run_repeated_two_role_layouts(
      {residual_layouts, "residual forward residual"},
      {down_layouts, "residual forward down"},
      backend::device_residual_forward<float>,
      {.values = expected,
       .numeric_route = "kokkos_range_policy_residual_forward_fp32",
       .reduction_route =
           "direct_elementwise_add_no_reduction_no_floating_atomics"},
      [&](const auto &first, const auto &second, const auto &, const auto &) {
        return support::TwoRoleLayoutOutcome{
            .first_output = first.next_residual_stream(),
            .second_output = second.next_residual_stream(),
            .output_shape = first.next_residual_stream_shape(),
            .first_class = first.residual_stream_view_class(),
            .second_class = first.down_projection_view_class()};
      });
}

TEST_CASE("Should preserve signed zeros and subnormals when residual addition "
          "executes") {
  // Given: exact zero-sign and subnormal additions at the fp32 store seam.
  const float negative_zero = std::bit_cast<float>(0x8000'0000U);
  const float minimum_normal = std::bit_cast<float>(0x0080'0000U);
  const float negative_minimum_normal = std::bit_cast<float>(0x8080'0000U);
  const float half_minimum = std::bit_cast<float>(0x0040'0000U);
  const float negative_half_minimum = std::bit_cast<float>(0x8040'0000U);
  const std::array<float, 4U> residual_values{0, negative_zero, minimum_normal,
                                              negative_minimum_normal};
  const std::array<float, 4U> down_values{negative_zero, negative_zero,
                                          negative_half_minimum, half_minimum};
  const std::array<float, 4U> expected{0, negative_zero, half_minimum,
                                       negative_half_minimum};
  auto residual_storage =
      support::upload(residual_values, "residual_fwd_exact_residual");
  auto down_storage = support::upload(down_values, "residual_fwd_exact_down");
  const std::array<std::uint64_t, 2U> shape{2, 2};
  const backend::DeviceTensorView residual_stream(
      residual_storage,
      support::contiguous_descriptor(residual_storage, shape));
  const backend::DeviceTensorView down_projection(
      down_storage, support::contiguous_descriptor(down_storage, shape));

  // When: the ordinary device add stores each result once.
  const auto result =
      backend::device_residual_forward(residual_stream, down_projection);

  // Then: every finite fp32 identity remains exact.
  support::require_exact_values(
      support::download(result.next_residual_stream()), expected);
}

TEST_CASE("Should preserve refusal precedence when residual ranks or "
          "dimensions are invalid") {
  // Given: rank-one and differently shaped rank-two device views.
  auto storage = support::uploaded_matrix({1, 2, 3, 4}, 2U, 2U,
                                          "residual_fwd_shape_values");
  const auto rank_one = support::vector_view(storage.storage, 4U);
  const backend::DeviceTensorView differently_shaped(
      storage.storage,
      support::contiguous_descriptor(storage.storage,
                                     std::array<std::uint64_t, 2U>{1, 4}));

  // When: run exercises the stated case inputs.
  // Then: residual rank, down rank, then full dimensions are checked.
  support::require_binary_rank_and_dimension_refusals(
      backend::device_residual_forward<float>,
      std::array{rank_one, storage.view},
      std::array{rank_one, differently_shaped},
      backend::DeviceErrorCode::dimension_mismatch,
      "residual-forward residual stream rank differs from the contract");
}

TEST_CASE(
    "Should reject residual forward when input or arithmetic is nonfinite") {
  // Given: every nonfinite input identity in either role and finite overflow.
  // When: run exercises the stated case inputs.
  // Then: input and addition failures share one execution typed refusal.
  support::require_nonfinite_binary_overflow_cases(
      backend::device_residual_forward<float>,
      std::numeric_limits<float>::max(), "residual_fwd_bad_residual",
      "residual_fwd_bad_down");
}

} // namespace
