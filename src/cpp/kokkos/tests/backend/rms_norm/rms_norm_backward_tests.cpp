#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/rms_norm_backward.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "rms_norm_backward_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

static_assert(support::move_only_v<backend::DeviceRmsNormBackwardResult>);

TEST_CASE(
    "Should execute RMSNorm backward when exact cache and layouts are used") {
  // Given: exact forward statistics plus all positive-stride matrix classes and
  // every realizable vector class, guarded by nonlogical NaN fillers.
  const support::DeviceMatrixLayouts residual_layouts({3, 4, 3, 4}, 2U, 2U,
                                                      "rms_backward_residual");
  const support::DeviceMatrixLayouts gradient_layouts({2, 3, 4, 5}, 2U, 2U,
                                                      "rms_backward_gradient");
  const support::DeviceVectorLayouts scale_layouts({1, 2},
                                                   "rms_backward_scale");
  const support::DeviceVectorLayouts inverse_layouts({0.25F, 0.25F},
                                                     "rms_backward_inverse");

  const auto contiguous_class =
      contracts::TensorViewClass::contiguous_zero_offset_row_major;
  const auto forward = backend::device_rms_norm_forward(
      residual_layouts.view(contiguous_class),
      scale_layouts.view(contiguous_class), 3.5);
  const auto exact_inverse =
      support::vector_view(forward.inverse_root_mean_square(), 2U);

  // When: the exact forward cache and remaining layout combinations run twice.
  constexpr std::array<std::array<contracts::TensorViewClass, 4U>, 4U> cases{{
      {contracts::TensorViewClass::contiguous_zero_offset_row_major,
       contracts::TensorViewClass::contiguous_zero_offset_row_major,
       contracts::TensorViewClass::contiguous_zero_offset_row_major,
       contracts::TensorViewClass::contiguous_zero_offset_row_major},
      {contracts::TensorViewClass::transposed_or_permuted_zero_offset,
       contracts::TensorViewClass::offset_contiguous,
       contracts::TensorViewClass::offset_contiguous,
       contracts::TensorViewClass::strided_noncontiguous},
      {contracts::TensorViewClass::offset_contiguous,
       contracts::TensorViewClass::strided_noncontiguous,
       contracts::TensorViewClass::strided_noncontiguous,
       contracts::TensorViewClass::offset_contiguous},
      {contracts::TensorViewClass::strided_noncontiguous,
       contracts::TensorViewClass::contiguous_zero_offset_row_major,
       contracts::TensorViewClass::transposed_or_permuted_zero_offset,
       contracts::TensorViewClass::contiguous_zero_offset_row_major},
  }};
  for (const auto &entry : cases) {
    const bool use_forward_cache =
        entry[3U] ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major;
    support::require_rms_norm_backward(
        residual_layouts.view(entry[0U]), scale_layouts.view(entry[1U]),
        gradient_layouts.view(entry[2U]),
        use_forward_cache ? exact_inverse : inverse_layouts.view(entry[3U]),
        entry);
  }

  // Then: the paired forward authority and every filler remain untouched.
  const std::array<float, 2U> expected_mean{12.5F, 12.5F};
  const std::array<float, 2U> expected_inverse{0.25F, 0.25F};
  support::require_exact_values(support::download(forward.mean_square()),
                                expected_mean);
  support::require_exact_values(
      support::download(forward.inverse_root_mean_square()), expected_inverse);
  residual_layouts.require_unchanged_sentinels("RMSNorm backward residual");
  gradient_layouts.require_unchanged_sentinels("RMSNorm backward gradient");
  scale_layouts.require_unchanged_sentinels("RMSNorm backward scale");
  inverse_layouts.require_unchanged_sentinels("RMSNorm backward inverse");
}

TEST_CASE(
    "Should preserve both RMSNorm backward reductions when order matters") {
  // Given: cancellation across model width and across batch.
  const auto residual = support::uploaded_matrix({1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                 3U, 3U, "rms_order_residual");
  const auto scale = support::uploaded_vector({1, 1, 1}, "rms_order_scale");
  const auto gradient =
      support::uploaded_matrix({1.0e20F, -1.0e20F, 3, -1.0e20F, 0, 0, 3, 0, 0},
                               3U, 3U, "rms_order_gradient");
  const auto inverse = support::uploaded_vector({1, 1, 1}, "rms_order_inverse");

  // When: both reductions traverse their contracted axis in ascending order.
  const auto result = backend::device_rms_norm_backward(
      residual.view, scale.view, gradient.view, inverse.view);

  // Then: the row projection leaves two, and the first batch sum leaves three.
  const auto input_gradient = support::download(result.input_gradient());
  const auto scale_gradient =
      support::download(result.normalization_scale_gradient());
  REQUIRE(input_gradient.size() == 9U);
  REQUIRE(scale_gradient.size() == 3U);
  CHECK(input_gradient[2U] == 2.0F);
  CHECK(scale_gradient[0U] == 3.0F);
}

TEST_CASE("Should preserve a finite subnormal when RMSNorm backward runs") {
  // Given: two normal operands whose scale-gradient product is subnormal.
  const float small_normal = std::bit_cast<float>(0x1f80'0000U);
  const auto residual = support::uploaded_matrix({small_normal}, 1U, 1U,
                                                 "rms_subnormal_residual");
  const auto scale = support::uploaded_vector({0}, "rms_subnormal_scale");
  const auto gradient = support::uploaded_matrix({small_normal}, 1U, 1U,
                                                 "rms_subnormal_gradient");
  const auto inverse = support::uploaded_vector({1}, "rms_subnormal_inverse");

  // When: reverse evaluation forms the exact 0x00200000 product.
  const auto result = backend::device_rms_norm_backward(
      residual.view, scale.view, gradient.view, inverse.view);

  // Then: the canonical scale-gradient store preserves those bits.
  CHECK(support::scalar_bits(result.normalization_scale_gradient()) ==
        0x0020'0000U);
}

void require_backward_failure(
    std::string_view case_id, backend::DeviceErrorCode expected_error,
    const std::array<backend::DeviceTensorView, 4U> &views,
    std::string_view expected_message = {}) {
  INFO(case_id);
  support::require_error(
      [&] {
        static_cast<void>(backend::device_rms_norm_backward(
            views[0U], views[1U], views[2U], views[3U]));
      },
      expected_error, expected_message);
}

TEST_CASE("Should refuse RMSNorm backward shapes when validation order runs") {
  // Given: valid rank-one and rank-two views plus smaller dimensions.
  const support::RmsNormShapeViews views("rms_shape_vector");
  const auto &matrix = views.matrix;
  const auto &scale = views.scale;
  using ErrorCode = backend::DeviceErrorCode;

  // When: require_backward_failure exercises each structural defect.
  // Then: all input ranks precede every coupled dimension refusal.
  require_backward_failure(
      "residual_rank", ErrorCode::rank_mismatch,
      {views.matrix_as_vector, scale, matrix, scale},
      "RMSNorm-backward residual stream rank differs from the contract");
  require_backward_failure("scale_rank", ErrorCode::rank_mismatch,
                           {matrix, views.scale_as_matrix, matrix, scale});
  require_backward_failure("gradient_rank", ErrorCode::rank_mismatch,
                           {matrix, scale, views.matrix_as_vector, scale});
  require_backward_failure("inverse_rank", ErrorCode::rank_mismatch,
                           {matrix, scale, matrix, views.scale_as_matrix});
  require_backward_failure("scale_dimension", ErrorCode::dimension_mismatch,
                           {matrix, views.short_scale, matrix, scale});
  require_backward_failure("gradient_dimension", ErrorCode::dimension_mismatch,
                           {matrix, scale, views.scale_as_matrix, scale});
  require_backward_failure("inverse_dimension", ErrorCode::dimension_mismatch,
                           {matrix, scale, matrix, views.short_scale});
}

TEST_CASE("Should refuse RMSNorm backward when device values are nonfinite") {
  // Given: one-element roles, finite input-gradient overflow, and finite batch
  // accumulation overflow.
  const support::RmsNormNonfiniteScalarViews scalars("rms_nonfinite");
  const auto &unit_matrix = scalars.one_matrix;
  const auto &unit_vector = scalars.one_vector;
  const auto two_matrix =
      support::uploaded_matrix({2}, 1U, 1U, "rms_nonfinite_two");
  const auto maximum_vector = support::uploaded_vector(
      {std::numeric_limits<float>::max()}, "rms_nonfinite_maximum");
  const auto batch_residual =
      support::uploaded_matrix({1, 1}, 2U, 1U, "rms_nonfinite_ones_matrix");
  const auto batch_inverse =
      support::uploaded_vector({1, 1}, "rms_nonfinite_ones_vector");
  const auto batch_gradient = support::uploaded_matrix(
      {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()},
      2U, 1U, "rms_nonfinite_maxima");
  constexpr auto non_finite = backend::DeviceErrorCode::non_finite;

  // When: require_backward_failure exercises each nonfinite case.
  // Then: each source role and both finite overflow routes fail closed.
  require_backward_failure(
      "nonfinite_residual", non_finite,
      {scalars.infinity_matrix, unit_vector, unit_matrix, unit_vector});
  require_backward_failure(
      "nonfinite_scale", non_finite,
      {unit_matrix, scalars.infinity_vector, unit_matrix, unit_vector});
  require_backward_failure(
      "nonfinite_gradient", non_finite,
      {unit_matrix, unit_vector, scalars.infinity_matrix, unit_vector});
  require_backward_failure(
      "nonfinite_inverse", non_finite,
      {unit_matrix, unit_vector, unit_matrix, scalars.infinity_vector});
  require_backward_failure(
      "finite_input_gradient_overflow", non_finite,
      {unit_matrix, unit_vector, two_matrix.view, maximum_vector.view});
  require_backward_failure("finite_batch_accumulation_overflow", non_finite,
                           {batch_residual.view, unit_vector,
                            batch_gradient.view, batch_inverse.view});
}

} // namespace
