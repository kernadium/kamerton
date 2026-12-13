#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <utility>

#include "../../source/engine/final_normalization/final_normalization_forward.hpp"
#include "engine_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

using ForwardResult = backend::DeviceRmsNormForwardResult;

static_assert(!std::copy_constructible<ForwardResult>);
static_assert(std::movable<ForwardResult>);

void require_exact_result(const ForwardResult &result) {
  const std::array<float, 4U> expected_normalized{1.5F, 0.5F, -1.5F, 0.5F};
  const std::array<float, 2U> expected_mean_square{12.5F, 12.5F};
  const std::array<float, 2U> expected_inverse{0.25F, 0.25F};
  support::require_exact_values(support::download(result.normalized()),
                                expected_normalized);
  support::require_exact_values(support::download(result.mean_square()),
                                expected_mean_square);
  support::require_exact_values(
      support::download(result.inverse_root_mean_square()), expected_inverse);
  CHECK(result.normalized_shape() ==
        ::kamerton::configuration::TensorShape(
            std::array<std::uint64_t, 2U>{2U, 2U}));
  CHECK(result.mean_square_shape() == ::kamerton::configuration::TensorShape(
                                          std::array<std::uint64_t, 1U>{2U}));
  CHECK(result.inverse_root_mean_square_shape() ==
        ::kamerton::configuration::TensorShape(
            std::array<std::uint64_t, 1U>{2U}));
  support::require_route(result.route(),
                         "kokkos_range_policy_rms_norm_forward_fp32",
                         "ascending_model_width_statistics_store_then_"
                         "normalization_no_floating_atomics");
}

TEST_CASE("Should execute exact graph normalization when the final graph stage "
          "runs") {
  // Given: canonical final residual and gain-only normalization inputs.
  const std::array<float, 4U> residual_values{3, 4, -3, 4};
  const std::array<float, 2U> scale_values{2, 0.5F};
  const auto residual = engine_support::uploaded_matrix(residual_values, 2U, 2U,
                                                        "final_norm_residual");
  const auto scale =
      engine_support::uploaded_vector(scale_values, 2U, "final_norm_scale");

  // When: independent final-normalization compositions run and one moves.
  auto first = engine::detail::final_normalization_forward(residual.view,
                                                           scale.view, 3.5);
  const auto second = engine::detail::final_normalization_forward(
      residual.view, scale.view, 3.5);
  auto moved = std::move(first);

  // Then: results and retained statistics are exact and freshly owned.
  require_exact_result(moved);
  require_exact_result(second);
  CHECK(moved.residual_stream_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(moved.normalization_scale_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  const std::array<const float *, 3U> first_outputs{
      moved.normalized().data(), moved.mean_square().data(),
      moved.inverse_root_mean_square().data()};
  const std::array<const float *, 3U> second_outputs{
      second.normalized().data(), second.mean_square().data(),
      second.inverse_root_mean_square().data()};
  const std::array<const float *, 2U> sources{residual.storage.data(),
                                              scale.storage.data()};
  engine_support::require_fresh_result_outputs(first_outputs, second_outputs,
                                               sources);
  engine_support::require_exact_device_values(residual.storage,
                                              residual_values);
  engine_support::require_exact_device_values(scale.storage, scale_values);
}

TEST_CASE("Should preserve views and guards when final normalization uses "
          "strided inputs") {
  // Given: a transposed residual and positive-step strided scale with fillers.
  constexpr std::uint32_t filler_bits = 0x7fc0'0001U;
  const float filler = std::bit_cast<float>(filler_bits);
  const std::array<float, 4U> residual_values{3, -3, 4, 4};
  const std::array<float, 4U> scale_values{2, filler, 0.5F, filler};
  const auto residual = engine_support::uploaded_transposed_matrix(
      residual_values, 2U, 2U, "final_norm_transposed_residual");
  const auto scale = engine_support::uploaded_strided_vector(
      scale_values, 2U, 2U, "final_norm_strided_scale");

  // When: the private final-normalization route reads logical elements only.
  const auto result = engine::detail::final_normalization_forward(
      residual.view, scale.view, 3.5);

  // Then: exact values and source metadata survive without materialization.
  require_exact_result(result);
  CHECK(result.residual_stream_view_class() ==
        contracts::TensorViewClass::transposed_or_permuted_zero_offset);
  CHECK(result.normalization_scale_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  engine_support::require_exact_device_values(residual.storage,
                                              residual_values);
  engine_support::require_exact_device_values(scale.storage, scale_values);
  CHECK(std::bit_cast<std::uint32_t>(support::download(scale.storage)[1U]) ==
        filler_bits);
  CHECK(std::bit_cast<std::uint32_t>(support::download(scale.storage)[3U]) ==
        filler_bits);
}

TEST_CASE("Should propagate typed refusals when final normalization admission "
          "fails") {
  // Given: valid sources plus malformed rank, width, and epsilon choices.
  auto residual = support::upload(std::array<float, 4U>{3, 4, -3, 4},
                                  "final_norm_bad_residual");
  auto scale =
      support::upload(std::array<float, 2U>{2, 0.5F}, "final_norm_bad_scale");
  const auto wide_scale = engine_support::uploaded_vector(
      std::array<float, 3U>{1, 1, 1}, 3U, "final_norm_wide_scale");
  const auto residual_view = support::matrix_view(residual, 2U, 2U);
  const auto rank_one_residual = support::vector_view(residual, 4U);
  const auto scale_view = support::vector_view(scale, 2U);
  const auto rank_two_scale = support::matrix_view(scale, 1U, 2U);
  const auto &wide_scale_view = wide_scale.view;

  // When: run exercises the stated case inputs.
  const auto require_error = [&](const backend::DeviceTensorView &residual_role,
                                 const backend::DeviceTensorView &scale_role,
                                 double epsilon,
                                 backend::DeviceErrorCode expected) {
    // Then: the private composition preserves each existing typed refusal.
    support::require_error(
        [&] {
          static_cast<void>(engine::detail::final_normalization_forward(
              residual_role, scale_role, epsilon));
        },
        expected);
  };
  require_error(rank_one_residual, scale_view, 3.5,
                backend::DeviceErrorCode::rank_mismatch);
  require_error(residual_view, rank_two_scale, 3.5,
                backend::DeviceErrorCode::rank_mismatch);
  require_error(residual_view, wide_scale_view, 3.5,
                backend::DeviceErrorCode::dimension_mismatch);
  require_error(residual_view, scale_view, 0.0,
                backend::DeviceErrorCode::invalid_epsilon);
  require_error(residual_view, scale_view,
                std::numeric_limits<double>::quiet_NaN(),
                backend::DeviceErrorCode::invalid_epsilon);
}

} // namespace
