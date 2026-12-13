// One cache; owner=Kokkos
// One softmax reverse-cache fixture joins probability authority, BF16
// derivative stores, subnormals and retryable versus consumed error paths.
// Splitting this fixture would duplicate its shared setup or separate coupled
// authority and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <utility>

#include "kamerton/kokkos/backend/softmax_cross_entropy_backward.hpp"
#include "softmax_cross_entropy_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE(
    "Should retain FP32 probability cache when BF16 logits reverse executes") {
  // Given: equal large BF16 logits and a uint32 selected class.
  const auto logits = support::uploaded_bf16_matrix({0x5f80U, 0x5f80U}, 1U, 2U,
                                                    "ce_bf16_large_logits");
  const auto selected = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{1U}, 1U, "ce_bf16_class");
  const auto gradient = support::uploaded_scalar(1.0F, "ce_bf16_loss_gradient");
  auto forward =
      backend::device_softmax_cross_entropy_forward(logits.view, selected.view);
  CHECK(forward.backward_cache().require().data() ==
        forward.outputs().softmax_probability.data());

  // When: reverse reads the retained FP32 probabilities and stores BF16
  // gradients.
  const auto result = backend::device_softmax_cross_entropy_backward(
      forward, selected.view, gradient.view);

  // Then: log two is retained without cancellation and the cache is consumed
  // once.
  CHECK(support::scalar_bits(forward.outputs().loss) == 0x3f31'7218U);
  const auto result_bits = support::download(result.logits_gradient());
  CHECK(result_bits[0U] == 0x3f00U);
  CHECK(result_bits[1U] == 0xbf00U);
  CHECK_FALSE(forward.backward_cache().available());

  // Unequal BF16 logits additionally discriminate an early BF16 statistic
  // store, including a round-then-widen hidden inside FP32 cache storage.
  const auto unequal = support::uploaded_bf16_matrix({0xbec0U, 0x0000U}, 1U, 2U,
                                                     "ce_bf16_unequal_logits");
  auto unequal_forward = backend::device_softmax_cross_entropy_forward(
      unequal.view, selected.view);
  const auto probability =
      support::download(unequal_forward.backward_cache().require());
  REQUIRE(probability.size() == 2U);
  for (const float value : probability) {
    CHECK(value > 0.0F);
    CHECK(value < 1.0F);
    CHECK((std::bit_cast<std::uint32_t>(value) & 0xffffU) != 0U);
  }
  const auto unequal_result = backend::device_softmax_cross_entropy_backward(
      unequal_forward, selected.view, gradient.view);
  const auto unequal_gradient =
      support::download(unequal_result.logits_gradient());
  REQUIRE(unequal_gradient.size() == 2U);
  CHECK(unequal_gradient[0U] == 0x3ed1U);
  CHECK(unequal_gradient[1U] == 0xbed1U);
  CHECK_FALSE(unequal_forward.backward_cache().available());
}

static_assert(
    support::move_only_v<backend::DeviceSoftmaxCrossEntropyBackwardResult> &&
    std::movable<backend::DeviceSoftmaxCrossEntropyForwardResult>);

void require_uniform_backward(
    const backend::DeviceTensorView &logits,
    const backend::DeviceUInt32TensorView &class_index,
    const backend::DeviceTensorView &loss_gradient,
    contracts::TensorViewClass expected_class_index_class,
    contracts::TensorViewClass expected_loss_gradient_class) {
  auto first_forward =
      backend::device_softmax_cross_entropy_forward(logits, class_index);
  auto second_forward =
      backend::device_softmax_cross_entropy_forward(logits, class_index);

  // When: two independent exact probability authorities execute reverse.
  const auto first = backend::device_softmax_cross_entropy_backward(
      first_forward, class_index, loss_gradient);
  const auto second = backend::device_softmax_cross_entropy_backward(
      second_forward, class_index, loss_gradient);

  // Then: batch mean and upstream scaling repeat in fresh canonical storage.
  const std::array<float, 4U> expected{-0.75F, 0.75F, 0.75F, -0.75F};
  support::require_repeated_values(first.logits_gradient(),
                                   second.logits_gradient(), expected);
  CHECK(first.logits_gradient_shape() == logits.descriptor().shape());
  support::require_backward_cache_consumed(first_forward, second_forward, [&] {
    static_cast<void>(backend::device_softmax_cross_entropy_backward(
        first_forward, class_index, loss_gradient));
  });
  CHECK(first.softmax_probability_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(first.class_index_view_class() == expected_class_index_class);
  CHECK(first.loss_gradient_view_class() == expected_loss_gradient_class);
  support::require_outputs_disjoint(
      {first.logits_gradient().data()}, logits, loss_gradient,
      first_forward.outputs().loss,
      first_forward.outputs().softmax_probability);
  support::require_route(
      first.route(), "kokkos_range_policy_softmax_cross_entropy_backward_fp32",
      "probability_minus_one_hot_then_batch_divide_then_upstream_no_reduction_"
      "no_floating_atomics");
}

TEST_CASE(
    "Should execute softmax backward when each realizable input class runs") {
  // Given: two uniform rows, all uint32 vector classes, both scalar classes,
  // and nonlogical sentinels around offset and strided inputs.
  const auto logits = support::uploaded_matrix({1000, 1000, -1000, -1000}, 2U,
                                               2U, "sce_bwd_logits");
  const support::DeviceClassIndexLayouts classes(
      std::array<std::uint32_t, 2U>{0, 1}, "sce_bwd_class");
  const auto contiguous_gradient =
      support::uploaded_scalar(3.0F, "sce_bwd_gradient_contiguous");
  const support::OffsetScalarView offset_gradient(3.0F,
                                                  "sce_bwd_gradient_offset");

  // When: require_uniform_backward exercises the stated case inputs.
  // Then: every structural class executes directly from fresh caches.
  require_uniform_backward(
      logits.view,
      classes.view(
          contracts::TensorViewClass::contiguous_zero_offset_row_major),
      contiguous_gradient.view,
      contracts::TensorViewClass::contiguous_zero_offset_row_major,
      contracts::TensorViewClass::contiguous_zero_offset_row_major);
  require_uniform_backward(
      logits.view, classes.view(contracts::TensorViewClass::offset_contiguous),
      offset_gradient.view, contracts::TensorViewClass::offset_contiguous,
      contracts::TensorViewClass::offset_contiguous);
  require_uniform_backward(
      logits.view,
      classes.view(contracts::TensorViewClass::strided_noncontiguous),
      contiguous_gradient.view,
      contracts::TensorViewClass::strided_noncontiguous,
      contracts::TensorViewClass::contiguous_zero_offset_row_major);
  classes.require_unchanged_sentinels();
  support::require_unchanged_offset_sentinel(offset_gradient.storage,
                                             "SCE scalar gradient");
}

TEST_CASE("Should preserve derivative stores when subnormal or moved softmax "
          "caches reverse") {
  // Given: one equal row, selected tail class, negative upstream, and a moved
  // exact probability authority.
  const auto logits =
      support::uploaded_matrix({0, 0}, 1U, 2U, "sce_bwd_order_logits");
  const auto class_index = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{1}, 1U, "sce_bwd_order_class");
  const auto negative_half =
      support::uploaded_scalar(-0.5F, "sce_bwd_negative_half");
  auto original = backend::device_softmax_cross_entropy_forward(
      logits.view, class_index.view);
  auto moved = std::move(original);

  // When: probability-minus-one-hot, batch division, then scaling execute.
  const auto result = backend::device_softmax_cross_entropy_backward(
      moved, class_index.view, negative_half.view);

  // Then: exact signed quarters and ownership transfer are preserved.
  const std::array<float, 2U> expected{-0.25F, 0.25F};
  support::require_exact_values(support::download(result.logits_gradient()),
                                expected);
  CHECK_FALSE(original.backward_cache().available());
  CHECK_FALSE(moved.backward_cache().available());

  const float minimum_normal = std::bit_cast<float>(0x0080'0000U);
  const auto minimum =
      support::uploaded_scalar(minimum_normal, "sce_bwd_minimum");
  auto subnormal_forward = backend::device_softmax_cross_entropy_forward(
      logits.view, class_index.view);
  const auto subnormal = backend::device_softmax_cross_entropy_backward(
      subnormal_forward, class_index.view, minimum.view);
  support::require_tensor_bits(subnormal.logits_gradient(),
                               {0x0040'0000U, 0x8040'0000U});

  const auto ordered_logits = support::uploaded_matrix(
      {2, 0, 2, 0, 2, 0}, 3U, 2U, "sce_bwd_ordered_logits");
  const auto ordered_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 3U>{1, 1, 1}, 3U, "sce_bwd_ordered_class");
  const auto ordered_upstream = support::uploaded_scalar(
      std::bit_cast<float>(0x25cd'2ebaU), "sce_bwd_ordered_upstream");
  auto ordered_forward = backend::device_softmax_cross_entropy_forward(
      ordered_logits.view, ordered_class.view);
  const auto ordered = backend::device_softmax_cross_entropy_backward(
      ordered_forward, ordered_class.view, ordered_upstream.view);
  const auto ordered_observed = support::download(ordered.logits_gradient());
  REQUIRE(ordered_observed.size() == 6U);
  CHECK(std::bit_cast<std::uint32_t>(ordered_observed.front()) == 0x24f0'f72eU);
}

void require_backward_cache_refusal(
    backend::DeviceSoftmaxCrossEntropyForwardResult &forward,
    const backend::DeviceUInt32TensorView &class_index,
    const backend::DeviceTensorView &upstream,
    backend::DeviceErrorCode expected_error, bool expected_cache_available) {
  support::require_error(
      [&] {
        static_cast<void>(backend::device_softmax_cross_entropy_backward(
            forward, class_index, upstream));
      },
      expected_error);
  CHECK(forward.backward_cache().available() == expected_cache_available);
}

TEST_CASE("Should preserve probability cache when softmax admission refuses "
          "retryably") {
  // Given: one finite cache with mutable labels, probability, and upstream.
  const auto logits = support::uploaded_matrix(std::array<float, 2U>{0, 0}, 1U,
                                               2U, "sce_bwd_retry_logits");
  const auto class_index = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{0}, 1U, "sce_bwd_retry_class");
  const auto valid_upstream =
      support::uploaded_scalar(1.0F, "sce_bwd_retry_one");
  const auto nonfinite_upstream = support::uploaded_scalar(
      std::numeric_limits<float>::infinity(), "sce_bwd_retry_infinity");
  auto forward = backend::device_softmax_cross_entropy_forward(
      logits.view, class_index.view);

  // When: Kokkos::deep_copy exercises the stated case inputs.
  Kokkos::deep_copy(class_index.storage, 2U);
  Kokkos::deep_copy(forward.outputs().softmax_probability,
                    std::numeric_limits<float>::infinity());
  // Then: range wins competing status; every preflight failure retries.
  require_backward_cache_refusal(
      forward, class_index.view, valid_upstream.view,
      backend::DeviceErrorCode::class_index_out_of_range, true);
  Kokkos::deep_copy(class_index.storage, 0U);
  require_backward_cache_refusal(forward, class_index.view, valid_upstream.view,
                                 backend::DeviceErrorCode::non_finite, true);
  Kokkos::deep_copy(forward.outputs().softmax_probability, 0.5F);
  require_backward_cache_refusal(forward, class_index.view,
                                 nonfinite_upstream.view,
                                 backend::DeviceErrorCode::non_finite, true);

  // When: all exact inputs are corrected before one successful entry.
  const auto corrected = backend::device_softmax_cross_entropy_backward(
      forward, class_index.view, valid_upstream.view);

  // Then: corrected probability bytes drive the result and become stale.
  const std::array<float, 2U> expected{-0.5F, 0.5F};
  support::require_exact_values(support::download(corrected.logits_gradient()),
                                expected);
  CHECK_FALSE(forward.backward_cache().available());
}

TEST_CASE("Should apply structural precedence when softmax cache is stale") {
  // Given: one valid forward with separately malformed label and scalar ranks.
  const auto logits = support::uploaded_matrix(std::array<float, 2U>{0, 0}, 1U,
                                               2U, "sce_bwd_shape_logits");
  auto class_storage = support::upload_indices(
      std::array<std::uint32_t, 2U>{0, 0}, "sce_bwd_shape_class");
  auto one_storage =
      support::upload(std::array<float, 1U>{1}, "sce_bwd_shape_one");
  const backend::DeviceUInt32TensorView valid_class =
      support::index_vector_view(class_storage, 1U);
  const backend::DeviceUInt32TensorView rank_two_class(
      class_storage, support::index_contiguous_descriptor(
                         class_storage, std::array<std::uint64_t, 2U>{1, 2}));
  const backend::DeviceUInt32TensorView wrong_batch_class =
      support::index_vector_view(class_storage, 2U);
  const backend::DeviceTensorView valid_upstream =
      support::scalar_view(one_storage);
  const backend::DeviceTensorView rank_one_upstream =
      support::vector_view(one_storage, 1U);
  auto forward =
      backend::device_softmax_cross_entropy_forward(logits.view, valid_class);
  const auto expect_backward =
      [&](const backend::DeviceUInt32TensorView &class_index_view,
          const backend::DeviceTensorView &result_gradient,
          backend::DeviceErrorCode expected_code) {
        support::require_error(
            [&] {
              static_cast<void>(backend::device_softmax_cross_entropy_backward(
                  forward, class_index_view, result_gradient));
            },
            expected_code);
      };

  // When: support::require_error exercises the stated case inputs.
  // Then: complete structure refuses without consuming authority.
  expect_backward(rank_two_class, rank_one_upstream,
                  backend::DeviceErrorCode::rank_mismatch);
  expect_backward(valid_class, rank_one_upstream,
                  backend::DeviceErrorCode::rank_mismatch);
  expect_backward(wrong_batch_class, valid_upstream,
                  backend::DeviceErrorCode::dimension_mismatch);
  CHECK(forward.backward_cache().available());
  static_cast<void>(backend::device_softmax_cross_entropy_backward(
      forward, valid_class, valid_upstream));
  expect_backward(rank_two_class, valid_upstream,
                  backend::DeviceErrorCode::rank_mismatch);
  expect_backward(valid_class, valid_upstream,
                  backend::DeviceErrorCode::stale_or_missing_cache);
}

TEST_CASE("Should consume probability authority when reverse overflows") {
  // Given: a valid cache mutated to finite maximum and finite upstream two.
  const std::array<float, 2U> logits_values{0, 0};
  const auto logits = support::uploaded_matrix(logits_values, 1U, 2U,
                                               "sce_bwd_overflow_logits");
  const auto class_index = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{0}, 1U, "sce_bwd_overflow_class");
  const auto upstream = support::uploaded_scalar(2.0F, "sce_bwd_overflow_two");
  auto forward = backend::device_softmax_cross_entropy_forward(
      logits.view, class_index.view);
  Kokkos::deep_copy(forward.outputs().softmax_probability,
                    std::numeric_limits<float>::max());

  // When: run exercises the stated case inputs.
  // Then: post-entry scaling overflow publishes nothing and forbids retry.
  require_backward_cache_refusal(forward, class_index.view, upstream.view,
                                 backend::DeviceErrorCode::non_finite, false);
  support::require_error(
      [&] {
        static_cast<void>(backend::device_softmax_cross_entropy_backward(
            forward, class_index.view, upstream.view));
      },
      backend::DeviceErrorCode::stale_or_missing_cache);
  support::require_exact_values(support::download(logits.storage),
                                logits_values);
}

} // namespace
