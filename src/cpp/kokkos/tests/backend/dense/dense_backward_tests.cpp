#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>

#include "../kokkos_device_refusal_test_support.hpp"
#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/dense_backward.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE(
    "Should retain FP32 parameter gradients when BF16 dense reverse executes") {
  // Given: BF16 activations whose parameter-gradient reduction is a midpoint.
  const auto input = support::uploaded_bf16_matrix({0x3f80U, 0x3b80U}, 2U, 1U,
                                                   "dense_reverse_bf16_input");
  const auto weight = support::uploaded_bf16_matrix(
      {0x3f80U}, 1U, 1U, "dense_reverse_bf16_weight");
  const auto gradient = support::uploaded_bf16_matrix(
      {0x3f80U, 0x3f80U}, 2U, 1U, "dense_reverse_bf16_gradient");

  // When: reverse stores activations as BF16 and both parameter products as
  // FP32.
  const auto result =
      backend::device_dense_backward(input.view, weight.view, gradient.view);

  // Then: the FP32 weight gradient retains the midpoint rather than rounding
  // it.
  CHECK(std::bit_cast<std::uint32_t>(
            support::download(result.weight_gradient()).front()) ==
        0x3f80'8000U);
  CHECK(support::download(result.bias_gradient()).front() == 2.0F);
  const auto input_gradient = support::download(result.input_gradient());
  CHECK(input_gradient[0U] == 0x3f80U);
  CHECK(input_gradient[1U] == 0x3f80U);
}

static_assert(support::move_only_v<backend::DeviceDenseBackwardResult>);

void require_backward(const backend::DeviceTensorView &input,
                      const backend::DeviceTensorView &weight,
                      const backend::DeviceTensorView &result_gradient,
                      contracts::TensorViewClass expected_input_class,
                      contracts::TensorViewClass expected_weight_class,
                      contracts::TensorViewClass expected_gradient_class) {
  const auto [first, second] = support::run_twice([&] {
    return backend::device_dense_backward(input, weight, result_gradient);
  });
  const std::array<float, 4U> expected_input{22, 28, 49, 64};
  const std::array<float, 6U> expected_weight{13, 18, 17, 24, 21, 30};
  const std::array<float, 3U> expected_bias{5, 7, 9};

  support::require_repeated_shaped(
      first.input_gradient(), second.input_gradient(), expected_input,
      first.input_gradient_shape(), input.descriptor().shape());
  support::require_repeated_shaped(
      first.weight_gradient(), second.weight_gradient(), expected_weight,
      first.weight_gradient_shape(), weight.descriptor().shape());
  support::require_repeated_shaped(
      first.bias_gradient(), second.bias_gradient(), expected_bias,
      first.bias_gradient_shape(),
      ::kamerton::configuration::TensorShape(std::array<std::uint64_t, 1U>{3}));
  CHECK(first.input_view_class() == expected_input_class);
  CHECK(first.weight_view_class() == expected_weight_class);
  CHECK(first.result_gradient_view_class() == expected_gradient_class);
  support::require_outputs_disjoint({first.input_gradient().data(),
                                     first.weight_gradient().data(),
                                     first.bias_gradient().data()},
                                    input, weight, result_gradient);
  support::require_library_route(
      first.route(), "kokkos_kernels_dense_backward_fp32",
      "library_fp32_summation_in_library_order_and_batch_bias_sum");
}

TEST_CASE(
    "Should execute ordinary dense backward when every layout class runs") {
  // Given: exact input, weight, and output-gradient views spanning every
  // matrix layout class, guarded by nonlogical NaN fillers.
  const support::DeviceMatrixLayouts input_layouts({1, 2, 3, 4}, 2U, 2U,
                                                   "backward_input");
  const support::DeviceMatrixLayouts weight_layouts({1, 2, 3, 4, 5, 6}, 3U, 2U,
                                                    "backward_weight");
  const support::DeviceMatrixLayouts gradient_layouts({1, 2, 3, 4, 5, 6}, 2U,
                                                      3U, "backward_gradient");

  // When: run_three_role_layouts sweeps every realizable matrix layout class.
  // Then: require_backward verifies each role with inert sentinels.
  support::run_three_role_layouts(
      input_layouts, "dense backward input", weight_layouts,
      "dense backward weight", gradient_layouts, "dense backward gradient",
      contracts::TensorViewClass::transposed_or_permuted_zero_offset,
      require_backward);
}

TEST_CASE(
    "Should preserve both reduction orders when dense backward accumulates") {
  // Given: ascending batch cancellation for bias_gradient and exact dyadic
  // operands for input and weight library gradients.
  const auto input =
      support::uploaded_matrix({2, 4, 8}, 3U, 1U, "ordered_backward_input");
  const auto weight =
      support::uploaded_matrix({0.5F, 1, 2}, 3U, 1U, "ordered_backward_weight");
  const auto result_gradient =
      support::uploaded_matrix({1.0e20F, 1, 2, -1.0e20F, 3, 4, 3, 5, 6}, 3U, 3U,
                               "ordered_backward_gradient");

  // When: reverse executes twice through library GEMM and ascending bias sum.
  const auto first = backend::device_dense_backward(input.view, weight.view,
                                                    result_gradient.view);
  const auto second = backend::device_dense_backward(input.view, weight.view,
                                                     result_gradient.view);

  // Then: bias_gradient preserves left-to-right batch cancellation and all
  // three gradients repeat bit-identically.
  const std::array<float, 3U> expected_bias{3, 9, 12};
  support::require_repeated_values(first.bias_gradient(),
                                   second.bias_gradient(), expected_bias);
  support::require_exact_values(support::download(first.input_gradient()),
                                support::download(second.input_gradient()));
  support::require_exact_values(support::download(first.weight_gradient()),
                                support::download(second.weight_gradient()));
}

TEST_CASE("Should preserve refusal precedence when dense-backward shapes are "
          "invalid") {
  // Given: valid matrices plus independent rank and coupled-dimension defects.
  auto matrix_storage = support::upload(std::array<float, 4U>{1, 2, 3, 4},
                                        "backward_shape_matrix");
  auto short_storage =
      support::upload(std::array<float, 2U>{1, 2}, "backward_shape_short");
  const auto matrix = support::matrix_view(matrix_storage, 2U, 2U);
  const auto vector = support::vector_view(matrix_storage, 4U);
  const auto short_batch = support::matrix_view(short_storage, 1U, 2U);
  const auto short_width = support::matrix_view(short_storage, 2U, 1U);

  // When: support::require_ternary_rank_and_dimension_refusals exercises the
  // stated case inputs.
  // Then: input, weight, and gradient ranks precede dimension checks.
  support::require_ternary_rank_and_dimension_refusals(
      backend::device_dense_backward<float>,
      {{{matrix, matrix, matrix},
        {vector, vector, vector},
        {matrix, matrix, short_batch},
        {matrix, matrix, short_width}}},
      "dense-backward input rank differs from the contract");
}

TEST_CASE(
    "Should refuse dense backward when input or arithmetic is nonfinite") {
  // Given: one-element logical roles plus a finite batch sum that overflows.
  const auto one = support::uploaded_matrix({1}, 1U, 1U, "backward_one");
  const auto zero = support::uploaded_matrix({0}, 1U, 1U, "backward_zero");
  const auto infinity = support::uploaded_matrix(
      {std::numeric_limits<float>::infinity()}, 1U, 1U, "backward_infinity");
  const auto zero_batch =
      support::uploaded_matrix({0, 0}, 2U, 1U, "backward_zeros");
  const auto maximum_gradient = support::uploaded_matrix(
      {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()},
      2U, 1U, "backward_maxima");

  // When: run exercises the stated case inputs.
  // Then: every source role and finite bias-reduction overflow refuse.
  support::require_each_error(
      backend::DeviceErrorCode::non_finite,
      [&] {
        static_cast<void>(
            backend::device_dense_backward(infinity.view, one.view, one.view));
      },
      [&] {
        static_cast<void>(
            backend::device_dense_backward(one.view, infinity.view, one.view));
      },
      [&] {
        static_cast<void>(
            backend::device_dense_backward(one.view, one.view, infinity.view));
      },
      [&] {
        static_cast<void>(backend::device_dense_backward(
            zero_batch.view, zero.view, maximum_gradient.view));
      });
}

} // namespace
