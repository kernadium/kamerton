#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

#include "../kokkos_device_refusal_test_support.hpp"
#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/dense_forward.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should round BF16 once when compound dot plus bias completes") {
  // Given: the dot is a midpoint, but adding bias selects the next BF16 value.
  const auto input = support::uploaded_bf16_matrix({0x3f80U, 0x3b80U}, 1U, 2U,
                                                   "dense_bf16_input");
  const auto weight = support::uploaded_bf16_matrix({0x3f80U, 0x3f80U}, 1U, 2U,
                                                    "dense_bf16_weight");
  const auto bias = support::uploaded_vector(
      std::array<std::uint16_t, 1U>{0x3b80U}, 1U, "dense_bf16_bias");

  // When: dense evaluates its complete compound expression in FP32.
  const auto result =
      backend::device_dense_forward(input.view, weight.view, bias.view);

  // Then: one BF16 output store retains bias before rounding the midpoint dot.
  CHECK(support::download(result.values()).front() == 0x3f81U);
  CHECK(result.route().numeric_route ==
        "kokkos_kernels_dense_forward_bf16_widened_rne");
}

static_assert(support::move_only_v<backend::DeviceDenseForwardResult>);

void require_projection(const backend::DeviceTensorView &input,
                        const backend::DeviceTensorView &weight,
                        const backend::DeviceTensorView &bias,
                        contracts::TensorViewClass expected_input_class,
                        contracts::TensorViewClass expected_weight_class,
                        contracts::TensorViewClass expected_bias_class) {
  const auto first = backend::device_dense_forward(input, weight, bias);
  const auto second = backend::device_dense_forward(input, weight, bias);
  const std::array<float, 4U> expected{5.25F, 0.0F, 11.25F, 3.0F};

  support::require_repeated_values(first.values(), second.values(), expected);
  CHECK(first.shape() == ::kamerton::configuration::TensorShape(
                             std::array<std::uint64_t, 2U>{2, 2}));
  CHECK(first.values().extent(0) == expected.size());
  CHECK(first.input_view_class() == expected_input_class);
  CHECK(first.weight_view_class() == expected_weight_class);
  CHECK(first.bias_view_class() == expected_bias_class);
  support::require_outputs_disjoint({first.values().data()}, input, weight,
                                    bias);
  support::require_library_route(
      first.route(), "kokkos_kernels_dense_forward_fp32",
      "library_fp32_summation_in_library_order_then_bias");
}

TEST_CASE(
    "Should execute ordinary dense forward when every layout class runs") {
  // Given: one logical projection in all matrix view classes, with filler NaNs
  // guarding offsets and strides outside every logical domain.
  const support::DeviceMatrixLayouts input_layouts({1, 2, 3, 4, 5, 6}, 2U, 3U,
                                                   "dense_input");
  const support::DeviceMatrixLayouts weight_layouts({1, -1, 2, 0.5F, 1, -0.5F},
                                                    2U, 3U, "dense_weight");
  const support::DeviceVectorLayouts bias_layouts({0.25F, -1}, "dense_bias");

  // When: run_three_role_layouts sweeps every realizable matrix layout class.
  // Then: require_projection verifies each role without touching sentinels.
  support::run_three_role_layouts(
      input_layouts, "dense input", weight_layouts, "dense weight",
      bias_layouts, "dense bias",
      contracts::TensorViewClass::contiguous_zero_offset_row_major,
      require_projection);
}

TEST_CASE("Should preserve reduction and bias stores when dense rounding is "
          "visible") {
  // Given: exact dyadic dot operands paired with a bias at the FP32 boundary.
  const auto input = support::uploaded_matrix({16.0F, 0.5F, 0.25F}, 1U, 3U,
                                              "ordered_dense_in");
  const auto weight =
      support::uploaded_matrix({1, 2, 4}, 1U, 3U, "ordered_dense_weight");
  const auto bias = support::uploaded_vector({0.125F}, "ordered_dense_bias");

  // When: the library projection executes twice and adds bias before storing.
  const auto first =
      backend::device_dense_forward(input.view, weight.view, bias.view);
  const auto second =
      backend::device_dense_forward(input.view, weight.view, bias.view);

  // Then: FP32 sum plus bias repeats identically at exact 18.125.
  const std::array<float, 1U> expected{18.125F};
  support::require_repeated_values(first.values(), second.values(), expected);
}

TEST_CASE("Should preserve refusal precedence when dense ranks or dimensions "
          "are invalid") {
  // Given: separately invalid input, weight, bias ranks and dimensions.
  auto matrix_storage =
      support::upload(std::array<float, 6U>{1, 2, 3, 4, 5, 6}, "shape_matrix");
  auto bias_storage =
      support::upload(std::array<float, 2U>{0, 0}, "shape_bias");
  const auto rank_one_matrix = support::vector_view(matrix_storage, 6U);
  const auto matrix = support::matrix_view(matrix_storage, 2U, 3U);
  const auto narrow =
      support::uploaded_matrix({1, 2, 3, 4}, 2U, 2U, "shape_narrow");
  const auto bias = support::vector_view(bias_storage, 2U);
  const auto rank_two_bias = support::matrix_view(bias_storage, 1U, 2U);
  const auto wide_bias = support::uploaded_vector({0, 0, 0}, "shape_wide_bias");

  // When: support::require_ternary_rank_and_dimension_refusals exercises the
  // stated case inputs.
  // Then: input, weight, and bias ranks are checked before dimensions.
  support::require_ternary_rank_and_dimension_refusals(
      backend::device_dense_forward<float>,
      {{{matrix, matrix, bias},
        {rank_one_matrix, rank_one_matrix, rank_two_bias},
        {narrow.view, matrix, bias},
        {matrix, matrix, wide_bias.view}}},
      "dense input rank differs from the contract");
}

TEST_CASE("Should refuse dense forward when logical operands or arithmetic are "
          "nonfinite") {
  // Given: valid one-element shapes with each nonfinite source role in turn.
  const auto one = support::uploaded_matrix({1}, 1U, 1U, "dense_one");
  const auto zero = support::uploaded_vector({0}, "dense_zero");
  auto infinity_storage = support::upload(
      std::array<float, 1U>{std::numeric_limits<float>::infinity()},
      "dense_infinity");
  const auto infinity_matrix = support::matrix_view(infinity_storage, 1U, 1U);
  const auto infinity_bias = support::vector_view(infinity_storage, 1U);
  const auto maximum = support::uploaded_matrix(
      {std::numeric_limits<float>::max()}, 1U, 1U, "dense_maximum");
  const auto two = support::uploaded_matrix({2}, 1U, 1U, "dense_two");

  // When: run exercises the stated case inputs.
  // Then: every logical source role and a finite fp32 overflow refuse.
  support::require_each_error(
      backend::DeviceErrorCode::non_finite,
      [&] {
        static_cast<void>(backend::device_dense_forward(infinity_matrix,
                                                        one.view, zero.view));
      },
      [&] {
        static_cast<void>(backend::device_dense_forward(
            one.view, infinity_matrix, zero.view));
      },
      [&] {
        static_cast<void>(
            backend::device_dense_forward(one.view, one.view, infinity_bias));
      },
      [&] {
        static_cast<void>(
            backend::device_dense_forward(maximum.view, two.view, zero.view));
      });
}

} // namespace
