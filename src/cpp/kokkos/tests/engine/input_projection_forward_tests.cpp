#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

#include "../../source/engine/input_projection/input_projection_forward.hpp"
#include "engine_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should retain FP32 weight gradients when BF16 projection reverse "
          "executes") {
  // Given: retained BF16 inputs whose ascending weight reduction is a midpoint.
  const auto input = engine_support::uploaded_matrix(
      std::array<std::uint16_t, 2U>{0x3f80U, 0x3b80U}, 2U, 1U,
      "projection_bf16_input");
  const auto weight = engine_support::uploaded_matrix(
      std::array<std::uint16_t, 1U>{0x3f80U}, 1U, 1U, "projection_bf16_weight");
  const auto gradient = engine_support::uploaded_matrix(
      std::array<std::uint16_t, 2U>{0x3f80U, 0x3f80U}, 2U, 1U,
      "projection_bf16_gradient");

  // When: the private graph seam composes both reverse products from matmul.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 4U, .right_elements = 4U, .product_elements = 4U});
  const auto result = engine::detail::bias_free_projection_backward(
      input.view, weight.view, gradient.view, workspace);

  // Then: only input gradients narrow to BF16; the weight midpoint remains
  // FP32.
  const auto input_gradient =
      support::download(result.input_gradient_result().result());
  CHECK(input_gradient[0U] == 0x3f80U);
  CHECK(input_gradient[1U] == 0x3f80U);
  CHECK(std::bit_cast<std::uint32_t>(
            support::download(result.weight_gradient_result().result())
                .front()) == 0x3f80'8000U);
}

TEST_CASE("Should apply the graph weight orientation when projecting input") {
  // Given: canonical [batch,input] input and [model,input] weight allocations.
  const std::array<float, 6U> input_values{1, 2, 3, 4, 5, 6};
  const std::array<float, 6U> weight_values{7, 8, 9, 10, 11, 12};
  const auto input = engine_support::uploaded_matrix(input_values, 2U, 3U,
                                                     "input_projection_input");
  const auto weight = engine_support::uploaded_matrix(
      weight_values, 2U, 3U, "input_projection_weight");

  // When: the private graph composition executes twice through its kernel.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 4U});
  const auto first = engine::detail::input_projection_forward(
      input.view, weight.view, workspace);
  const auto second = engine::detail::input_projection_forward(
      input.view, weight.view, workspace);

  // Then: input * weight-transpose is exact, fresh, and route-preserving.
  const std::array<float, 4U> expected{50, 68, 122, 167};
  engine_support::require_exact_device_values(first.result(), expected);
  engine_support::require_exact_device_values(second.result(), expected);
  CHECK(first.shape() == ::kamerton::configuration::TensorShape(
                             std::array<std::uint64_t, 2U>{2, 2}));
  engine_support::require_matmul_evidence(
      first, contracts::TensorViewClass::contiguous_zero_offset_row_major,
      contracts::TensorViewClass::transposed_or_permuted_zero_offset);
  CHECK(first.result().data() != input.storage.data());
  CHECK(first.result().data() != weight.storage.data());
  CHECK(first.result().data() != second.result().data());
  engine_support::require_exact_device_values(input.storage, input_values);
  engine_support::require_exact_device_values(weight.storage, weight_values);
}

TEST_CASE(
    "Should avoid materialization when a strided weight transpose composes") {
  // Given: filler-guarded offset input and positive-step strided weight views.
  const float filler = std::numeric_limits<float>::quiet_NaN();
  const std::array<float, 7U> input_storage_values{filler, 1, 2, 3, 4, 5, 6};
  const std::array<float, 12U> weight_storage_values{
      filler, 7, filler, 8, filler, 9, filler, 10, filler, 11, filler, 12};
  const auto input = engine_support::uploaded_offset_matrix(
      input_storage_values, 2U, 3U, "input_projection_offset_input");
  const auto weight = engine_support::uploaded_strided_matrix(
      weight_storage_values, 2U, 3U, {6U, 2U}, 1U, {1U, 2U},
      "input_projection_strided_weight");

  // When: input projection composes the logical transpose over both views.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 4U});
  const auto result = engine::detail::input_projection_forward(
      input.view, weight.view, workspace);

  // Then: only addressed values participate and no layout copy is reported.
  const std::array<float, 4U> expected{50, 68, 122, 167};
  engine_support::require_exact_device_values(result.result(), expected);
  engine_support::require_matmul_evidence(
      result, contracts::TensorViewClass::offset_contiguous,
      contracts::TensorViewClass::strided_noncontiguous);
  engine_support::require_exact_device_values(input.storage,
                                              input_storage_values);
  engine_support::require_exact_device_values(weight.storage,
                                              weight_storage_values);
}

TEST_CASE(
    "Should reject input projection when ranks or shared width are invalid") {
  // Given: authenticated rank-one, compatible rank-two, and narrow views.
  const std::array<float, 6U> values{1, 2, 3, 4, 5, 6};
  const std::array<float, 4U> narrow_values{1, 2, 3, 4};
  auto storage = support::upload(values, "input_projection_shape_storage");
  auto narrow = support::upload(narrow_values, "input_projection_shape_narrow");
  const auto rank_one = support::vector_view(storage, 6U);
  const auto two_by_three = support::matrix_view(storage, 2U, 3U);
  const auto two_by_two = support::matrix_view(narrow, 2U, 2U);

  // When: run exercises the stated case inputs.
  // Then: each invalid role returns the existing typed kernel refusal.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 6U});
  support::require_each_error(
      backend::DeviceErrorCode::rank_mismatch,
      [&] {
        static_cast<void>(engine::detail::input_projection_forward(
            rank_one, two_by_three, workspace));
      },
      [&] {
        static_cast<void>(engine::detail::input_projection_forward(
            two_by_three, rank_one, workspace));
      });
  support::require_error(
      [&] {
        static_cast<void>(engine::detail::input_projection_forward(
            two_by_three, two_by_two, workspace));
      },
      backend::DeviceErrorCode::shared_dimension_mismatch);
}

} // namespace
