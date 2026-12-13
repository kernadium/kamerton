// One fixture; owner=Kokkos
// One RMSNorm forward fixture joins admitted layouts, BF16 activations and FP32
// statistics with shape, epsilon and nonfinite refusal precedence. Splitting
// this fixture would duplicate its shared setup or separate coupled authority
// and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <string_view>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "rms_norm_backward_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should retain FP32 RMS statistics when the BF16 activation route "
          "executes") {
  // Given: BF16 residuals whose mean square is not representable as BF16.
  const auto residual = support::uploaded_bf16_matrix({0x3f80U, 0x3b80U}, 1U,
                                                      2U, "rms_bf16_residual");
  const auto scale = support::uploaded_vector(
      std::array<std::uint16_t, 2U>{0x3f80U, 0x3f80U}, 2U, "rms_bf16_scale");

  // When: the preselected FP32 statistic route retains its exact stored
  // inverse.
  const auto result =
      backend::device_rms_norm_forward(residual.view, scale.view, 0x1.fffep-2);

  // Then: statistics do not narrow to BF16 and normalized outputs do.
  CHECK(support::scalar_bits(result.mean_square()) == 0x3f00'0080U);
  CHECK(support::download(result.inverse_root_mean_square()).front() == 1.0F);
  const auto normalized = support::download(result.normalized());
  CHECK(normalized[0U] == 0x3f80U);
  CHECK(normalized[1U] == 0x3b80U);

  // A second legal epsilon makes the actual retained inverse off the BF16
  // grid too: rounding to BF16 and widening would clear all sixteen low bits.
  const auto off_grid =
      backend::device_rms_norm_forward(residual.view, scale.view, 0x1p-3);
  const auto inverse = support::download(off_grid.inverse_root_mean_square());
  REQUIRE(inverse.size() == 1U);
  CHECK(std::isfinite(inverse.front()));
  CHECK((std::bit_cast<std::uint32_t>(inverse.front()) & 0xffffU) != 0U);
}

static_assert(support::move_only_v<backend::DeviceRmsNormForwardResult>);

void require_forward(const backend::DeviceTensorView &residual_stream,
                     const backend::DeviceTensorView &normalization_scale,
                     contracts::TensorViewClass expected_residual_class,
                     contracts::TensorViewClass expected_scale_class) {
  const auto first = backend::device_rms_norm_forward(residual_stream,
                                                      normalization_scale, 3.5);
  const auto second = backend::device_rms_norm_forward(
      residual_stream, normalization_scale, 3.5);
  const std::array<float, 4U> expected_normalized{1.5F, 0.5F, 1.5F, 0.5F};
  const std::array<float, 2U> expected_mean_square{12.5F, 12.5F};
  const std::array<float, 2U> expected_inverse{0.25F, 0.25F};

  support::require_repeated_values(first.normalized(), second.normalized(),
                                   expected_normalized);
  support::require_repeated_values(first.mean_square(), second.mean_square(),
                                   expected_mean_square);
  support::require_repeated_values(first.inverse_root_mean_square(),
                                   second.inverse_root_mean_square(),
                                   expected_inverse);

  const ::kamerton::configuration::TensorShape statistic_shape(
      std::array<std::uint64_t, 1U>{2});
  CHECK(first.normalized_shape() == residual_stream.descriptor().shape());
  CHECK(first.mean_square_shape() == statistic_shape);
  CHECK(first.inverse_root_mean_square_shape() == statistic_shape);
  CHECK(first.residual_stream_view_class() == expected_residual_class);
  CHECK(first.normalization_scale_view_class() == expected_scale_class);
  support::require_outputs_disjoint({first.normalized().data(),
                                     first.mean_square().data(),
                                     first.inverse_root_mean_square().data()},
                                    residual_stream, normalization_scale);
  support::require_route(first.route(),
                         "kokkos_range_policy_rms_norm_forward_fp32",
                         "ascending_model_width_statistics_store_then_"
                         "normalization_no_floating_atomics");
}

TEST_CASE(
    "Should execute ordinary RMSNorm forward when every layout class runs") {
  // Given: one exact RMSNorm pair in every realizable positive-stride layout,
  // guarded by nonlogical NaN fillers.
  const support::DeviceMatrixLayouts residual_layouts({3, 4, 3, 4}, 2U, 2U,
                                                      "rms_residual");
  const support::DeviceVectorLayouts scale_layouts({2, 0.5F}, "rms_scale");

  // When: each residual class and each realizable scale class executes twice.
  for (const auto &[residual_class, scale_class] :
       support::matrix_vector_layout_cases()) {
    require_forward(residual_layouts.view(residual_class),
                    scale_layouts.view(scale_class), residual_class,
                    scale_class);
  }

  // Then: no filler outside a logical view was read or overwritten.
  residual_layouts.require_unchanged_sentinels("RMSNorm residual");
  scale_layouts.require_unchanged_sentinels("RMSNorm scale");
}

TEST_CASE(
    "Should preserve ascending RMSNorm reduction when rounding is visible") {
  // Given: squares whose fp32 sum differs if the large term moves first.
  const auto residual =
      support::uploaded_matrix({1, 1, 4096}, 1U, 3U, "rms_ordered_residual");
  const auto scale = support::uploaded_vector({1, 1, 1}, "rms_ordered_scale");

  // When: statistics traverse model width from zero to width minus one.
  const auto result =
      backend::device_rms_norm_forward(residual.view, scale.view, 1.0);

  // Then: (1 + 1 + 4096^2) / 3 has the expected fp32 identity.
  CHECK(support::scalar_bits(result.mean_square()) == 0x4aaa'aaacU);
}

TEST_CASE(
    "Should preserve finite fp32 subnormals when RMSNorm statistics run") {
  // Given: a normal residual whose square is the exact subnormal 0x00200000.
  const auto residual = support::uploaded_matrix(
      {std::bit_cast<float>(0x1f80'0000U)}, 1U, 1U, "rms_subnormal_residual");
  const auto scale = support::uploaded_vector({1}, "rms_subnormal_scale");

  // When: a representable positive fp32 subnormal epsilon is applied.
  const auto result = backend::device_rms_norm_forward(
      residual.view, scale.view,
      static_cast<double>(std::numeric_limits<float>::denorm_min()));

  // Then: the retained mean-square cache preserves its exact subnormal bits.
  CHECK(support::scalar_bits(result.mean_square()) == 0x0020'0000U);
  const auto inverse = support::download(result.inverse_root_mean_square());
  const auto normalized = support::download(result.normalized());
  REQUIRE(inverse.size() == 1U);
  REQUIRE(normalized.size() == 1U);
  CHECK(std::isfinite(inverse.front()));
  CHECK(std::isfinite(normalized.front()));
}

TEST_CASE("Should refuse RMSNorm shapes when validation order is exercised") {
  // Given: valid storage plus independent residual-rank, scale-rank, and width
  // defects.
  const support::RmsNormShapeViews views("rms_shape_scale");

  // When: support::require_error exercises the stated case inputs.
  // Then: both ranks and coupled dimensions precede epsilon validation.
  support::require_error(
      [&] {
        static_cast<void>(backend::device_rms_norm_forward(
            views.matrix_as_vector, views.scale, 0.0));
      },
      backend::DeviceErrorCode::rank_mismatch,
      "RMSNorm residual stream rank differs from the contract");
  support::require_error(
      [&] {
        static_cast<void>(backend::device_rms_norm_forward(
            views.matrix, views.scale_as_matrix, 0.0));
      },
      backend::DeviceErrorCode::rank_mismatch);
  support::require_error(
      [&] {
        static_cast<void>(backend::device_rms_norm_forward(
            views.matrix, views.short_scale, 0.0));
      },
      backend::DeviceErrorCode::dimension_mismatch);
}

TEST_CASE("Should refuse RMSNorm epsilon when fp32 admission is invalid") {
  // Given: one valid RMSNorm tensor pair.
  const auto residual =
      support::uploaded_matrix({1}, 1U, 1U, "rms_epsilon_residual");
  const auto scale = support::uploaded_vector({1}, "rms_epsilon_scale");
  const std::array<double, 6U> invalid_epsilon_values{
      0.0,
      -1.0,
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::denorm_min(),
  };

  // When: support::require_error exercises the stated case inputs.
  for (const double invalid_epsilon : invalid_epsilon_values) {
    CAPTURE(invalid_epsilon);
    // Then: every invalid or fp32-unrepresentable epsilon has one code.
    support::require_error(
        [&] {
          static_cast<void>(backend::device_rms_norm_forward(
              residual.view, scale.view, invalid_epsilon));
        },
        backend::DeviceErrorCode::invalid_epsilon);
  }
  CHECK(backend::identifier(backend::DeviceErrorCode::invalid_epsilon) ==
        "invalid_epsilon");
}

TEST_CASE("Should refuse RMSNorm nonfinite values when device arithmetic "
          "observes them") {
  // Given: one-element roles, a finite root-argument overflow, and a finite
  // normalization overflow.
  const support::RmsNormNonfiniteScalarViews scalars("rms");
  const auto root_overflow =
      support::uploaded_matrix({1.1e19F}, 1U, 1U, "rms_large_residual");
  const auto sparse_residual =
      support::uploaded_matrix({1, 0}, 1U, 2U, "rms_sparse_residual");
  const auto overflow_scale = support::uploaded_vector(
      {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()},
      "rms_large_scale");
  const auto require_nonfinite =
      [](std::string_view case_id, const backend::DeviceTensorView &residual,
         const backend::DeviceTensorView &scale, double epsilon) {
        INFO(case_id);
        support::require_error(
            [&] {
              static_cast<void>(
                  backend::device_rms_norm_forward(residual, scale, epsilon));
            },
            backend::DeviceErrorCode::non_finite);
      };

  // When: run exercises the stated case inputs.
  // Then: both logical input roles and finite arithmetic overflow close.
  require_nonfinite("nonfinite_residual", scalars.infinity_matrix,
                    scalars.one_vector, 1.0);
  require_nonfinite("nonfinite_scale", scalars.one_matrix,
                    scalars.infinity_vector, 1.0);
  require_nonfinite("finite_root_overflow", root_overflow.view,
                    scalars.one_vector, 3.0e38);
  require_nonfinite(
      "finite_normalization_overflow", sparse_residual.view,
      overflow_scale.view,
      static_cast<double>(std::numeric_limits<float>::denorm_min()));
}

} // namespace
