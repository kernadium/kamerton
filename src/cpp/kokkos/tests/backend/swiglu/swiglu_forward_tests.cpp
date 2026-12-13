#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include "../kokkos_device_refusal_test_support.hpp"
#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/swiglu_forward.hpp"
#include "swiglu_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE(
    "Should execute ordinary SwiGLU forward when every layout class runs") {
  static_assert(
      support::encapsulated_forward_result_v<
          backend::DeviceSwiGluForwardResult,
          &backend::BasicDeviceSwiGluForwardOutputs<float>::gated_activation,
          &backend::BasicDeviceSwiGluForwardOutputs<
              float>::gated_activation_shape>);
  static_assert(support::encapsulated_forward_result_v<
                backend::DeviceBFloat16SwiGluForwardResult,
                &backend::BasicDeviceSwiGluForwardOutputs<
                    backend::DeviceBFloat16>::gated_activation,
                &backend::BasicDeviceSwiGluForwardOutputs<
                    backend::DeviceBFloat16>::gated_activation_shape>);
  // Given: one exact product in all matrix classes, with NaN fillers outside
  // every logical domain.
  const float negative_zero = std::bit_cast<float>(0x8000'0000U);
  const std::array<float, 4U> expected{64, -192, 512, 0};
  const support::DeviceMatrixLayouts up_layouts({2, -3, 4, -5}, 2U, 2U,
                                                "swiglu_up");
  const support::DeviceMatrixLayouts gate_layouts({32, 64, 128, negative_zero},
                                                  2U, 2U, "swiglu_gate");

  // When: each layout pair runs twice on device without copying caches.
  // Then: each role traverses every admitted class without reading sentinels.
  support::run_repeated_two_role_layouts(
      {up_layouts, "SwiGLU up"}, {gate_layouts, "SwiGLU gate"},
      backend::device_swiglu_forward<float>,
      {.values = expected,
       .numeric_route = "kokkos_range_policy_swiglu_forward_fp32",
       .reduction_route =
           "direct_elementwise_product_no_reduction_no_floating_atomics"},
      [&](const auto &first, const auto &second, const auto &up_projection_view,
          const auto &gate_projection_view) {
        support::require_two_exact_caches(
            first.backward_cache().available(),
            first.backward_cache().require().up_projection, up_projection_view,
            first.backward_cache().require().gate_projection,
            gate_projection_view);
        return support::TwoRoleLayoutOutcome{
            .first_output = first.outputs().gated_activation,
            .second_output = second.outputs().gated_activation,
            .output_shape = first.outputs().gated_activation_shape,
            .first_class = first.backward_cache()
                               .metadata()
                               .up_projection.descriptor()
                               .view_class(),
            .second_class = first.backward_cache()
                                .metadata()
                                .gate_projection.descriptor()
                                .view_class()};
      });
}

TEST_CASE("Should avoid a separate SiLU store when raw SwiGLU gates are zero") {
  // Given: exact signed-zero gate inputs and opposite-sign up values.
  const float negative_zero = std::bit_cast<float>(0x8000'0000U);
  const auto up_projection =
      support::uploaded_matrix({2, -3}, 1U, 2U, "swiglu_zero_up");
  const auto gate_projection = support::uploaded_matrix(
      {0, negative_zero}, 1U, 2U, "swiglu_zero_gate_input");

  // When: SwiGLU receives the raw gate allocation directly.
  const auto result =
      backend::device_swiglu_forward(up_projection.view, gate_projection.view);

  // Then: the compound operator's single output store preserves zero signs.
  const std::array<float, 2U> expected{0, 0};
  support::require_exact_values(
      support::download(result.outputs().gated_activation), expected);
  support::require_exact_cache(
      result.backward_cache().require().gate_projection, gate_projection.view);
}

TEST_CASE("Should preserve fp32 subnormals when SwiGLU forward runs") {
  // Given: raw minimum-normal gates have sigmoid exactly one half in fp32.
  const float minimum_normal = std::bit_cast<float>(0x0080'0000U);
  const auto up_projection =
      support::uploaded_matrix({1.0F, -1.0F}, 1U, 2U, "swiglu_subnormal_up");
  const auto gate_projection = support::uploaded_matrix(
      {minimum_normal, minimum_normal}, 1U, 2U, "swiglu_subnormal_gate");

  // When: one execution fp32 product is stored on the device.
  const auto result =
      backend::device_swiglu_forward(up_projection.view, gate_projection.view);

  // Then: positive and negative subnormal identities remain exact.
  support::require_tensor_bits(result.outputs().gated_activation,
                               {0x0040'0000U, 0x8040'0000U});
}

TEST_CASE("Should preserve refusal precedence when SwiGLU ranks or dimensions "
          "are invalid") {
  // Given: rank-one and mismatched rank-two views.
  auto wide_storage =
      support::upload(std::array<float, 4U>{1, 2, 3, 4}, "swiglu_shape_wide");
  const auto narrow = support::uploaded_matrix(std::array<float, 2U>{1, 2}, 1U,
                                               2U, "swiglu_shape_narrow");
  const auto rank_one = support::vector_view(wide_storage, 4U);
  const auto matrix = support::matrix_view(wide_storage, 2U, 2U);

  // When: support::require_binary_rank_and_dimension_refusals exercises inputs.
  // Then: up rank, gate rank, then coupled dimensions are checked.
  support::require_binary_rank_and_dimension_refusals(
      backend::device_swiglu_forward<float>, std::array{rank_one, matrix},
      std::array{rank_one, narrow.view},
      backend::DeviceErrorCode::dimension_mismatch,
      "SwiGLU up projection rank differs from the contract");
  CHECK(backend::identifier(backend::DeviceErrorCode::dimension_mismatch) ==
        "dimension_mismatch");
}

TEST_CASE("Should reject SwiGLU when input or arithmetic is nonfinite") {
  // Given: nonfinite operands and a finite product overflow.
  // When: support::upload exercises the stated case inputs.
  // Then: input and arithmetic failures share the execution typed refusal.
  support::require_nonfinite_binary_overflow_cases(
      backend::device_swiglu_forward<float>, 2.0F, "swiglu_bad_up",
      "swiglu_bad_gate");
}

TEST_CASE("Should transfer both caches when SwiGLU authority moves once") {
  // Given: one successful forward result retaining two exact device views.
  const auto [up_projection, gate_projection] =
      support::upload_unit_swiglu_pair("swiglu_move");
  auto source =
      backend::device_swiglu_forward(up_projection.view, gate_projection.view);

  // When: ownership moves without copying either cache authority.
  auto destination = std::move(source);

  // Then: the source is stale and the destination retains the exact pair.
  support::require_stale_swiglu_caches(source);
  CHECK(destination.backward_cache().available());
  support::require_exact_cache(
      destination.backward_cache().require().up_projection, up_projection.view);
  support::require_exact_cache(
      destination.backward_cache().require().gate_projection,
      gate_projection.view);
  const std::array<float, 1U> expected{64};
  support::require_exact_values(
      support::download(destination.outputs().gated_activation), expected);
}

} // namespace
