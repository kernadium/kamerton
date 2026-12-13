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

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/mean_squared_error_forward.hpp"
#include "mean_squared_error_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should execute execution MSE forward when every layout class runs") {
  static_assert(support::encapsulated_forward_result_v<
                backend::DeviceMeanSquaredErrorForwardResult,
                &backend::DeviceMeanSquaredErrorForwardOutputs::loss,
                &backend::DeviceMeanSquaredErrorForwardOutputs::loss_shape>);
  static_assert(support::encapsulated_forward_result_v<
                backend::DeviceBFloat16MeanSquaredErrorForwardResult,
                &backend::DeviceMeanSquaredErrorForwardOutputs::loss,
                &backend::DeviceMeanSquaredErrorForwardOutputs::loss_shape>);
  // Given: one exact loss in all positive-stride classes, with nonlogical NaN
  // fillers guarding offset and strided storage.
  const support::MeanSquaredErrorLayoutFixture layouts("mse_fwd_");
  const std::array<float, 1U> expected_loss{4.5F};

  // When: each layout pair runs twice through physical MSE forward reductions.
  // Then: scalar losses, move-only caches, and sentinels hold for each pair.
  for (const auto &[expected_prediction_class, expected_target_class] :
       kamerton::test::two_role_layout_cases()) {
    const auto prediction = layouts.prediction.view(expected_prediction_class);
    const auto target = layouts.target.view(expected_target_class);
    support::verify_move_only_repeated(
        [&] {
          return backend::device_mean_squared_error_forward(prediction, target);
        },
        [&](auto &first, const auto &second) {
          support::require_repeated_values(
              first.outputs().loss, second.outputs().loss, expected_loss);
          CHECK(first.outputs().loss_shape.rank() == 0U);
          CHECK(first.outputs().loss_shape.checked_element_count() == 1U);
          CHECK(first.backward_cache()
                    .metadata()
                    .prediction.descriptor()
                    .view_class() == expected_prediction_class);
          CHECK(first.backward_cache()
                    .metadata()
                    .target.descriptor()
                    .view_class() == expected_target_class);
          support::require_outputs_disjoint({first.outputs().loss.data()},
                                            prediction, target);
          support::require_route(
              first.route(),
              "kokkos_range_policy_mean_squared_error_forward_fp32",
              "ascending_full_element_mean_single_device_lane_no_floating_"
              "atomics");
          support::require_two_exact_caches(
              first.backward_cache().available(),
              first.backward_cache().require().prediction, prediction,
              first.backward_cache().require().target, target);
          auto moved = std::move(first);
          CHECK_FALSE(first.backward_cache().available());
          CHECK(moved.backward_cache().available());
          support::require_exact_cache(
              moved.backward_cache().require().prediction, prediction);
          support::require_exact_cache(moved.backward_cache().require().target,
                                       target);
        });
  }
  layouts.require_unchanged_sentinels();
}

TEST_CASE("Should preserve ascending reduction order when fp32 MSE executes") {
  // Given: squared errors whose fp32 sum changes if the large term moves first.
  const auto prediction =
      support::uploaded_vector({1, 1, 4096}, "mse_fwd_order_prediction");
  const auto target =
      support::uploaded_vector({0, 0, 0}, "mse_fwd_order_target");

  // When: logical indices accumulate from zero through element-count minus one.
  const auto result =
      backend::device_mean_squared_error_forward(prediction.view, target.view);

  // Then: (1^2 + 1^2 + 4096^2) / 3 has the frozen fp32 identity.
  CHECK(support::scalar_bits(result.outputs().loss) == 0x4aaa'aaacU);
}

TEST_CASE("Should execute MSE forward when shapes reach rank-zero or "
          "rank-eight bounds") {
  // Given: one offset scalar and one maximum-rank contiguous pair.
  const std::array<float, 2U> scalar_prediction_values{99, 3};
  const std::array<float, 2U> scalar_target_values{99, 1};
  auto scalar_prediction_storage =
      support::upload(scalar_prediction_values, "mse_fwd_scalar_prediction");
  auto scalar_target_storage =
      support::upload(scalar_target_values, "mse_fwd_scalar_target");
  const backend::DeviceTensorView scalar_prediction(
      scalar_prediction_storage,
      support::offset_scalar_descriptor(scalar_prediction_storage));
  const backend::DeviceTensorView scalar_target(
      scalar_target_storage,
      support::offset_scalar_descriptor(scalar_target_storage));

  const std::array<std::uint64_t, 8U> rank_eight_shape{1, 1, 1, 1, 1, 1, 1, 2};
  const auto rank_eight_prediction =
      support::uploaded_tensor(std::array<float, 2U>{1, 3}, rank_eight_shape,
                               "mse_fwd_rank_eight_prediction");
  const auto rank_eight_target =
      support::uploaded_tensor(std::array<float, 2U>{0, 1}, rank_eight_shape,
                               "mse_fwd_rank_eight_target");

  // When: both contract rank boundaries reduce on the device.
  const auto scalar_result = backend::device_mean_squared_error_forward(
      scalar_prediction, scalar_target);
  const auto rank_eight_result = backend::device_mean_squared_error_forward(
      rank_eight_prediction.view, rank_eight_target.view);

  // Then: each returns the exact all-element scalar mean.
  const std::array<float, 1U> expected_scalar{4};
  const std::array<float, 1U> expected_rank_eight{2.5F};
  support::require_exact_values(support::download(scalar_result.outputs().loss),
                                expected_scalar);
  support::require_exact_values(
      support::download(rank_eight_result.outputs().loss), expected_rank_eight);
  CHECK(scalar_result.backward_cache()
            .metadata()
            .prediction.descriptor()
            .view_class() == contracts::TensorViewClass::offset_contiguous);
  CHECK(rank_eight_result.backward_cache()
            .require()
            .prediction.descriptor()
            .shape()
            .rank() == 8U);
}

TEST_CASE(
    "Should preserve subnormal arithmetic when finite fp32 MSE executes") {
  // Given: one normal prediction whose exact square is a subnormal.
  const auto prediction = support::uploaded_vector(
      std::array<float, 1U>{std::bit_cast<float>(0x1f80'0000U)}, 1U,
      "mse_fwd_subnormal_prediction");
  const auto target = support::uploaded_vector(std::array<float, 1U>{0}, 1U,
                                               "mse_fwd_subnormal_target");

  // When: subtraction, square, sum, and division each materialize in fp32.
  const auto result =
      backend::device_mean_squared_error_forward(prediction.view, target.view);

  // Then: the finite subnormal is not flushed to zero.
  CHECK(support::scalar_bits(result.outputs().loss) == 0x0020'0000U);
}

TEST_CASE("Should refuse before execution when MSE shapes mismatch") {
  // Given: equal element counts with distinct logical shapes.
  const std::array<float, 2U> values{1, 2};
  const auto prediction =
      support::uploaded_matrix(values, 1U, 2U, "mse_fwd_shape_prediction");
  const auto target =
      support::uploaded_vector(values, 2U, "mse_fwd_shape_target");

  // When: support::require_error exercises the stated case inputs.
  // Then: complete shape equality precedes allocation and arithmetic.
  support::require_error(
      [&] {
        static_cast<void>(backend::device_mean_squared_error_forward(
            prediction.view, target.view));
      },
      backend::DeviceErrorCode::shape_mismatch);
}

TEST_CASE("Should reject MSE forward when input or arithmetic is nonfinite") {
  // Given: all nonfinite identities in both roles, finite subtraction and
  // square overflow, and finite squares whose ordered sum overflows.
  const std::array<std::array<float, 2U>, 8U> one_element_cases{{
      {std::numeric_limits<float>::infinity(), 0},
      {-std::numeric_limits<float>::infinity(), 0},
      {std::numeric_limits<float>::quiet_NaN(), 0},
      {0, std::numeric_limits<float>::infinity()},
      {0, -std::numeric_limits<float>::infinity()},
      {0, std::numeric_limits<float>::quiet_NaN()},
      {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()},
      {std::numeric_limits<float>::max(), 0},
  }};
  const std::array<std::uint64_t, 1U> one_shape{1};

  // When: run exercises the stated case inputs.
  // Then: no scalar or cache is published and borrowed bytes are intact.
  support::require_nonfinite_binary_cases(
      [](const backend::DeviceTensorView &lhs,
         const backend::DeviceTensorView &rhs) {
        return backend::device_mean_squared_error_forward(lhs, rhs);
      },
      one_element_cases, one_shape, "mse_fwd_bad_prediction",
      "mse_fwd_bad_target");

  const std::array<float, 4U> accumulating_prediction{1.0e19F, 1.0e19F, 1.0e19F,
                                                      1.0e19F};
  const std::array<float, 4U> accumulating_target{};
  const auto prediction = support::uploaded_vector(
      accumulating_prediction, 4U, "mse_fwd_accumulation_overflow_prediction");
  const auto target = support::uploaded_vector(
      accumulating_target, 4U, "mse_fwd_accumulation_overflow_target");
  support::require_error(
      [&] {
        static_cast<void>(backend::device_mean_squared_error_forward(
            prediction.view, target.view));
      },
      backend::DeviceErrorCode::non_finite);
  support::require_exact_values(support::download(prediction.storage),
                                accumulating_prediction);
  support::require_exact_values(support::download(target.storage),
                                accumulating_target);
}

} // namespace
