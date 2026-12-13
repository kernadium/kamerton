#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "../../source/engine/input_projection/input_projection_forward.hpp"
#include "engine_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

using BackwardResult = engine::detail::BiasFreeProjectionBackwardResult;

static_assert(!std::copy_constructible<BackwardResult>);
static_assert(std::movable<BackwardResult>);

void require_exact_gradients(const BackwardResult &result) {
  const std::array<float, 6U> expected_input{25, 28, 57, 64, 89, 100};
  const std::array<float, 4U> expected_weight{35, 44, 44, 56};
  support::require_exact_values(
      support::download(result.input_gradient_result().result()),
      expected_input);
  support::require_exact_values(
      support::download(result.weight_gradient_result().result()),
      expected_weight);
  CHECK(result.input_gradient_result().shape() ==
        ::kamerton::configuration::TensorShape(
            std::array<std::uint64_t, 2U>{3U, 2U}));
  CHECK(result.weight_gradient_result().shape() ==
        ::kamerton::configuration::TensorShape(
            std::array<std::uint64_t, 2U>{2U, 2U}));
}

void require_fresh_results(const BackwardResult &first,
                           const BackwardResult &second,
                           std::span<const float *const> sources) {
  const std::array<const float *, 2U> first_results{
      first.input_gradient_result().result().data(),
      first.weight_gradient_result().result().data()};
  const std::array<const float *, 2U> second_results{
      second.input_gradient_result().result().data(),
      second.weight_gradient_result().result().data()};
  engine_support::require_fresh_result_outputs(first_results, second_results,
                                               sources);
}

TEST_CASE("Should compute both exact projection gradients when dimensions "
          "differ") {
  // Given: asymmetric canonical input, [output,input] weight, and gradient.
  const std::array<float, 6U> input_values{1, 2, 3, 4, 5, 6};
  const std::array<float, 4U> weight_values{7, 8, 9, 10};
  const std::array<float, 6U> gradient_values{1, 2, 3, 4, 5, 6};
  const auto input = engine_support::uploaded_matrix(
      input_values, 3U, 2U, "projection_backward_input");
  const auto weight = engine_support::uploaded_matrix(
      weight_values, 2U, 2U, "projection_backward_weight");
  const auto gradient = engine_support::uploaded_matrix(
      gradient_values, 3U, 2U, "projection_backward_gradient");

  // When: two independent reverse compositions run and one result moves.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 6U});
  auto first = engine::detail::bias_free_projection_backward(
      input.view, weight.view, gradient.view, workspace);
  const auto second = engine::detail::bias_free_projection_backward(
      input.view, weight.view, gradient.view, workspace);
  auto moved = std::move(first);

  // Then: both GEMMs have exact orientations, routes, and fresh ownership.
  require_exact_gradients(moved);
  require_exact_gradients(second);
  engine_support::require_matmul_evidence(
      moved.input_gradient_result(),
      contracts::TensorViewClass::contiguous_zero_offset_row_major,
      contracts::TensorViewClass::contiguous_zero_offset_row_major);
  engine_support::require_matmul_evidence(
      moved.weight_gradient_result(),
      contracts::TensorViewClass::transposed_or_permuted_zero_offset,
      contracts::TensorViewClass::contiguous_zero_offset_row_major);
  const std::array<const float *, 3U> sources{
      input.storage.data(), weight.storage.data(), gradient.storage.data()};
  require_fresh_results(moved, second, sources);
  engine_support::require_exact_device_values(input.storage, input_values);
  engine_support::require_exact_device_values(weight.storage, weight_values);
  engine_support::require_exact_device_values(gradient.storage,
                                              gradient_values);
}

TEST_CASE("Should preserve views and guards when projection reverse uses "
          "noncanonical inputs") {
  // Given: offset input, strided weight, and transposed result gradient.
  constexpr std::uint32_t filler_bits = 0x7fc0'0001U;
  const float filler = std::bit_cast<float>(filler_bits);
  const std::array<float, 7U> input_values{filler, 1, 2, 3, 4, 5, 6};
  const std::array<float, 8U> weight_values{filler, 7, filler, 8,
                                            filler, 9, filler, 10};
  const std::array<float, 6U> gradient_values{1, 3, 5, 2, 4, 6};
  const auto input = engine_support::uploaded_offset_matrix(
      input_values, 3U, 2U, "projection_backward_offset");
  const auto weight = engine_support::uploaded_strided_matrix(
      weight_values, 2U, 2U, {4U, 2U}, 1U, {1U, 2U},
      "projection_backward_strided");
  const auto gradient = engine_support::uploaded_transposed_matrix(
      gradient_values, 3U, 2U, "projection_backward_transposed");

  // When: both reverse GEMMs traverse only authenticated logical addresses.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 6U});
  const auto result = engine::detail::bias_free_projection_backward(
      input.view, weight.view, gradient.view, workspace);

  // Then: values are exact, transpose metadata composes, and fillers survive.
  require_exact_gradients(result);
  engine_support::require_matmul_evidence(
      result.input_gradient_result(),
      contracts::TensorViewClass::transposed_or_permuted_zero_offset,
      contracts::TensorViewClass::strided_noncontiguous);
  engine_support::require_matmul_evidence(
      result.weight_gradient_result(),
      contracts::TensorViewClass::contiguous_zero_offset_row_major,
      contracts::TensorViewClass::offset_contiguous);
  engine_support::require_exact_device_values(input.storage, input_values);
  engine_support::require_exact_device_values(weight.storage, weight_values);
  engine_support::require_exact_device_values(gradient.storage,
                                              gradient_values);
  CHECK(std::bit_cast<std::uint32_t>(
            support::download(input.storage).front()) == filler_bits);
}

TEST_CASE(
    "Should reject projection reverse when ranks or dimensions mismatch") {
  // Given: valid views plus one malformed view for each admitted dimension.
  auto six = support::upload(std::array<float, 6U>{1, 2, 3, 4, 5, 6},
                             "projection_backward_six");
  auto four = support::upload(std::array<float, 4U>{1, 2, 3, 4},
                              "projection_backward_four");
  const auto input = support::matrix_view(six, 2U, 3U);
  const auto weight = support::matrix_view(six, 2U, 3U);
  const auto gradient = support::matrix_view(four, 2U, 2U);
  const auto rank_one_six = support::vector_view(six, 6U);

  // When: run exercises the stated case inputs.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 6U});
  const auto require_error = [&](const backend::DeviceTensorView &input_role,
                                 const backend::DeviceTensorView &weight_role,
                                 const backend::DeviceTensorView &gradient_role,
                                 backend::DeviceErrorCode expected) {
    // Then: admission refuses each role before either GEMM executes.
    support::require_error(
        [&] {
          static_cast<void>(engine::detail::bias_free_projection_backward(
              input_role, weight_role, gradient_role, workspace));
        },
        expected);
  };
  require_error(rank_one_six, weight, gradient,
                backend::DeviceErrorCode::rank_mismatch);
  require_error(input, rank_one_six, gradient,
                backend::DeviceErrorCode::rank_mismatch);
  require_error(input, weight, support::vector_view(four, 4U),
                backend::DeviceErrorCode::rank_mismatch);
  require_error(input, weight, support::matrix_view(four, 1U, 2U),
                backend::DeviceErrorCode::dimension_mismatch);
  require_error(input, support::matrix_view(four, 2U, 2U), gradient,
                backend::DeviceErrorCode::dimension_mismatch);
  require_error(input, support::matrix_view(six, 1U, 3U), gradient,
                backend::DeviceErrorCode::dimension_mismatch);
}

} // namespace
