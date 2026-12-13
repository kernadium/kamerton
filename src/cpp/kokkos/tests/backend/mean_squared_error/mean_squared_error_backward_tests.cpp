// One cache; owner=Kokkos
// One MSE reverse-cache fixture joins all admitted layouts, BF16 stores,
// move-once ownership, retryable admission and terminal overflow. Splitting
// this fixture would duplicate its shared setup or separate coupled authority
// and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include "../kokkos_device_refusal_test_support.hpp"
#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/mean_squared_error_backward.hpp"
#include "mean_squared_error_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should retain FP32 loss and exact target cache when BF16 MSE "
          "reverse executes") {
  // Given: rounded BF16 prediction and target with an FP32-only squared error.
  const auto prediction =
      support::uploaded_bf16_matrix({0x3f80U}, 1U, 1U, "mse_bf16_prediction");
  const auto target =
      support::uploaded_bf16_matrix({0x3b80U}, 1U, 1U, "mse_bf16_target");
  const auto gradient =
      support::uploaded_scalar(1.0F, "mse_bf16_loss_gradient");
  auto forward =
      backend::device_mean_squared_error_forward(prediction.view, target.view);
  CHECK(forward.backward_cache().require().target.storage().data() ==
        target.storage.data());

  // When: loss remains FP32 and its FP32 upstream feeds one BF16 reverse store.
  const auto result =
      backend::device_mean_squared_error_backward(forward, gradient.view);

  // Then: the loss is not narrowed and the activation gradient has BF16 bits.
  CHECK(support::scalar_bits(forward.outputs().loss) ==
        std::bit_cast<std::uint32_t>(0x1.fc02p-1F));
  CHECK(support::download(result.prediction_gradient()).front() == 0x3fffU);
  CHECK_FALSE(forward.backward_cache().available());
}

static_assert(
    support::move_only_v<backend::DeviceMeanSquaredErrorBackwardResult> &&
    std::movable<backend::DeviceMeanSquaredErrorForwardResult>);

void require_backward(const backend::DeviceTensorView &prediction,
                      const backend::DeviceTensorView &target,
                      const backend::DeviceTensorView &loss_gradient,
                      contracts::TensorViewClass expected_prediction_class,
                      contracts::TensorViewClass expected_target_class,
                      contracts::TensorViewClass expected_gradient_class,
                      std::span<const float> expected) {
  auto first_forward =
      backend::device_mean_squared_error_forward(prediction, target);
  auto second_forward =
      backend::device_mean_squared_error_forward(prediction, target);

  // When: two distinct exact forward authorities execute reverse once each.
  const auto first =
      backend::device_mean_squared_error_backward(first_forward, loss_gradient);
  const auto second = backend::device_mean_squared_error_backward(
      second_forward, loss_gradient);

  // Then: exact bits repeat in fresh canonical storage and both pairs are
  // spent.
  support::require_repeated_values(first.prediction_gradient(),
                                   second.prediction_gradient(), expected);
  CHECK(first.prediction_gradient_shape() == prediction.descriptor().shape());
  support::require_backward_cache_consumed(first_forward, second_forward, [&] {
    static_cast<void>(backend::device_mean_squared_error_backward(
        first_forward, loss_gradient));
  });
  CHECK(first.prediction_view_class() == expected_prediction_class);
  CHECK(first.target_view_class() == expected_target_class);
  CHECK(first.loss_gradient_view_class() == expected_gradient_class);
  support::require_outputs_disjoint({first.prediction_gradient().data()},
                                    prediction, target, loss_gradient,
                                    first_forward.outputs().loss);
  support::require_route(
      first.route(), "kokkos_range_policy_mean_squared_error_backward_fp32",
      "direct_factor_two_divide_then_upstream_no_reduction_no_floating_"
      "atomics");
}

TEST_CASE(
    "Should execute execution MSE backward when every layout class runs") {
  // Given: exact errors in every prediction/target class and both realizable
  // scalar classes, with NaN fillers outside all logical views.
  const support::MeanSquaredErrorLayoutFixture layouts("mse_bwd_");
  const auto contiguous_gradient =
      support::uploaded_scalar(0.5F, "mse_bwd_gradient_contiguous");
  const support::OffsetScalarView offset_gradient(0.5F,
                                                  "mse_bwd_gradient_offset");
  const std::array<float, 4U> expected{0.25F, 0.5F, -0.75F, 0.5F};

  // When: require_backward exercises the stated case inputs.
  // Then: every realizable role/class combination runs directly.
  const auto cases = kamerton::test::two_role_layout_cases();
  for (std::size_t index = 0U; index < cases.size(); ++index) {
    const auto [prediction_class, target_class] = cases[index];
    const bool use_offset_gradient = (index % 2U) == 1U;
    const auto gradient_class =
        use_offset_gradient
            ? contracts::TensorViewClass::offset_contiguous
            : contracts::TensorViewClass::contiguous_zero_offset_row_major;
    require_backward(layouts.prediction.view(prediction_class),
                     layouts.target.view(target_class),
                     use_offset_gradient ? offset_gradient.view
                                         : contiguous_gradient.view,
                     prediction_class, target_class, gradient_class, expected);
  }

  // Then: filler bytes remain outside all forward and reverse traversals.
  layouts.require_unchanged_sentinels();
  support::require_unchanged_offset_sentinel(offset_gradient.storage,
                                             "MSE loss gradient");
}

TEST_CASE(
    "Should preserve derivative stores when MSE inputs exercise subnormals") {
  // Given: an order-sensitive three-element derivative and one exact boundary
  // pair containing negative zero plus the minimum normal.
  const auto ordered_prediction = support::uploaded_vector(
      {std::bit_cast<float>(0xdc21'005bU), 0, 0}, "mse_bwd_ordered_prediction");
  const auto ordered_target =
      support::uploaded_vector({0, 0, 0}, "mse_bwd_ordered_target");
  const auto ordered_upstream = support::uploaded_scalar(
      std::bit_cast<float>(0xc918'ccceU), "mse_bwd_ordered_upstream");
  auto ordered_forward = backend::device_mean_squared_error_forward(
      ordered_prediction.view, ordered_target.view);

  // When: factor two, division by three, then upstream each store in fp32.
  const auto ordered_result = backend::device_mean_squared_error_backward(
      ordered_forward, ordered_upstream.view);

  // Then: multiplying before division would differ by one ULP.
  const auto ordered_observed =
      support::download(ordered_result.prediction_gradient());
  REQUIRE(ordered_observed.size() == 3U);
  CHECK(std::bit_cast<std::uint32_t>(ordered_observed.front()) == 0x6580'215aU);

  const float negative_zero = std::bit_cast<float>(0x8000'0000U);
  const float minimum_normal = std::bit_cast<float>(0x0080'0000U);
  const auto boundary_prediction = support::uploaded_vector(
      {negative_zero, minimum_normal}, "mse_bwd_boundary_prediction");
  const auto boundary_target =
      support::uploaded_vector({0, 0}, "mse_bwd_boundary_target");
  const auto half_upstream =
      support::uploaded_scalar(0.5F, "mse_bwd_half_upstream");
  auto boundary_forward = backend::device_mean_squared_error_forward(
      boundary_prediction.view, boundary_target.view);
  const auto boundary_result = backend::device_mean_squared_error_backward(
      boundary_forward, half_upstream.view);
  support::require_tensor_bits(boundary_result.prediction_gradient(),
                               {0x8000'0000U, 0x0040'0000U});
}

TEST_CASE("Should consume exactly once when a rank-zero MSE cache moves") {
  // Given: exact scalar inputs and one scalar upstream.
  const auto scalar_prediction =
      support::uploaded_scalar(3.0F, "mse_bwd_scalar_prediction");
  const auto scalar_target =
      support::uploaded_scalar(1.0F, "mse_bwd_scalar_target");
  const auto half_upstream =
      support::uploaded_scalar(0.5F, "mse_bwd_scalar_upstream");
  auto original = backend::device_mean_squared_error_forward(
      scalar_prediction.view, scalar_target.view);

  // When: authority moves before scalar reverse consumes the destination.
  auto moved = std::move(original);
  const auto scalar_result =
      backend::device_mean_squared_error_backward(moved, half_upstream.view);

  // Then: both owners are stale and the scalar derivative is exact.
  const std::array<float, 1U> expected_scalar{2};
  support::require_exact_values(
      support::download(scalar_result.prediction_gradient()), expected_scalar);
  CHECK(scalar_result.prediction_gradient_shape().rank() == 0U);
  CHECK_FALSE(original.backward_cache().available());
  CHECK_FALSE(moved.backward_cache().available());
}

TEST_CASE("Should preserve MSE cache when admission refuses retryably") {
  // Given: one finite pair plus malformed/nonfinite upstream and mutable cache.
  const auto prediction =
      support::uploaded_vector({1, 2}, "mse_bwd_retry_prediction");
  const auto target = support::uploaded_vector({0, 0}, "mse_bwd_retry_target");
  const std::array<float, 1U> one_values{1};
  auto one_storage = support::upload(one_values, "mse_bwd_retry_one");
  const backend::DeviceTensorView valid_upstream =
      support::scalar_view(one_storage);
  const backend::DeviceTensorView rank_one_upstream =
      support::vector_view(one_storage, 1U);
  const auto nonfinite_upstream = support::uploaded_scalar(
      std::array<float, 1U>{std::numeric_limits<float>::infinity()},
      "mse_bwd_retry_infinity");
  auto forward =
      backend::device_mean_squared_error_forward(prediction.view, target.view);

  // When: structure and device input status refuse before cache recovery retry.
  // Then: structure and device input status preserve corrected retry.
  const auto corrected = support::retry_backward_after_preservable_errors(
      forward, backend::device_mean_squared_error_backward<float>,
      {{rank_one_upstream, backend::DeviceErrorCode::shape_mismatch},
       {nonfinite_upstream.view, backend::DeviceErrorCode::non_finite}},
      prediction.storage, 1.0F, valid_upstream);

  // Then: corrected bytes drive the result and the pair becomes stale once.
  const std::array<float, 2U> expected{1, 1};
  support::require_exact_values(
      support::download(corrected.prediction_gradient()), expected);
  support::require_error(
      [&] {
        static_cast<void>(backend::device_mean_squared_error_backward(
            forward, rank_one_upstream));
      },
      backend::DeviceErrorCode::shape_mismatch);
  support::require_error(
      [&] {
        static_cast<void>(backend::device_mean_squared_error_backward(
            forward, valid_upstream));
      },
      backend::DeviceErrorCode::stale_or_missing_cache);
}

TEST_CASE("Should consume MSE cache when reverse arithmetic overflows") {
  // Given: a finite forward whose local derivative is two and maximum upstream.
  const std::array<float, 1U> prediction_values{1};
  const auto prediction = support::uploaded_vector(
      prediction_values, 1U, "mse_bwd_overflow_prediction");
  const auto target = support::uploaded_vector({0}, "mse_bwd_overflow_target");
  const auto maximum_upstream = support::uploaded_scalar(
      std::numeric_limits<float>::max(), "mse_bwd_overflow_maximum");
  const auto one_upstream =
      support::uploaded_scalar(1.0F, "mse_bwd_overflow_one");
  auto forward =
      backend::device_mean_squared_error_forward(prediction.view, target.view);

  // When: run exercises the stated case inputs.
  // Then: post-entry overflow publishes nothing and forbids retry.
  support::require_overflow_consumes_cache(
      forward, backend::device_mean_squared_error_backward<float>,
      maximum_upstream.view, one_upstream.view);
  support::require_exact_values(support::download(prediction.storage),
                                prediction_values);
}

} // namespace
