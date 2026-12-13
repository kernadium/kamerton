#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <utility>

#include "../kokkos_device_refusal_test_support.hpp"
#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/softmax_cross_entropy_forward.hpp"
#include "softmax_cross_entropy_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE(
    "Should execute execution softmax loss when every layout class runs") {
  static_assert(
      support::encapsulated_forward_result_v<
          backend::DeviceSoftmaxCrossEntropyForwardResult,
          &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<float>::loss,
          &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
              float>::softmax_probability,
          &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
              float>::loss_shape,
          &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
              float>::softmax_probability_shape,
          &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
              float>::logits_view_class,
          &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
              float>::class_index_view_class>);
  static_assert(support::encapsulated_forward_result_v<
                backend::BasicDeviceSoftmaxCrossEntropyForwardResult<
                    backend::DeviceBFloat16>,
                &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
                    backend::DeviceBFloat16>::loss,
                &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
                    backend::DeviceBFloat16>::softmax_probability,
                &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
                    backend::DeviceBFloat16>::loss_shape,
                &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
                    backend::DeviceBFloat16>::softmax_probability_shape,
                &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
                    backend::DeviceBFloat16>::logits_view_class,
                &backend::BasicDeviceSoftmaxCrossEntropyForwardOutputs<
                    backend::DeviceBFloat16>::class_index_view_class>);
  // Given: two uniform rows represented by every matrix class and every
  // realizable uint32 vector class, with nonlogical sentinels around views.
  const support::DeviceMatrixLayouts logits({1000, 1000, -1000, -1000}, 2U, 2U,
                                            "sce_fwd");
  const support::DeviceClassIndexLayouts classes(
      std::array<std::uint32_t, 2U>{0, 1}, "sce_fwd_class");
  const std::array<float, 4U> expected_probability{0.5F, 0.5F, 0.5F, 0.5F};
  // When: each admitted layout pair runs twice on the device executor.
  // Then: outputs repeat bitwise, probability caches transfer once, and
  // sentinels stay unread.
  for (const auto &[expected_logits_class, expected_class_index_class] :
       support::matrix_vector_layout_cases()) {
    const auto logits_view = logits.view(expected_logits_class);
    const auto class_index_view = classes.view(expected_class_index_class);
    support::verify_move_only_repeated(
        [&] {
          return backend::device_softmax_cross_entropy_forward(
              logits_view, class_index_view);
        },
        [&](auto &first, const auto &second) {
          const auto first_loss = support::download(first.outputs().loss);
          REQUIRE(first_loss.size() == 1U);
          CHECK(std::bit_cast<std::uint32_t>(first_loss.front()) ==
                0x3f31'7218U);
          support::require_exact_values(
              first_loss, support::download(second.outputs().loss));
          support::require_repeated_shaped(
              first.outputs().softmax_probability,
              second.outputs().softmax_probability, expected_probability,
              first.outputs().softmax_probability_shape,
              logits_view.descriptor().shape());
          CHECK(first.outputs().loss_shape.rank() == 0U);
          CHECK(first.outputs().loss.data() != second.outputs().loss.data());
          CHECK(first.backward_cache().available());
          CHECK(first.backward_cache().require().data() ==
                first.outputs().softmax_probability.data());
          CHECK(first.outputs().logits_view_class == expected_logits_class);
          CHECK(first.outputs().class_index_view_class ==
                expected_class_index_class);
          support::require_outputs_disjoint(
              {first.outputs().loss.data(),
               first.outputs().softmax_probability.data()},
              logits_view);
          support::require_route(
              first.route(),
              "kokkos_range_policy_softmax_cross_entropy_"
              "forward_fp32_kokkos_exp_log",
              "ascending_output_width_max_exp_probability_then_"
              "batch_mean_single_device_lane_no_floating_atomics");
          const float *probability_identity =
              first.outputs().softmax_probability.data();
          auto moved = std::move(first);
          CHECK_FALSE(first.backward_cache().available());
          CHECK(moved.backward_cache().available());
          CHECK(moved.backward_cache().require().data() ==
                probability_identity);
          support::require_error(
              [&] { static_cast<void>(first.backward_cache().require()); },
              backend::DeviceErrorCode::stale_or_missing_cache);
        });
  }
  logits.require_unchanged_sentinels("SCE forward logits");
  classes.require_unchanged_sentinels();
}

TEST_CASE(
    "Should retain log two when equal large logits would otherwise cancel") {
  // Given: equal logits so large that adding log two to a logit loses it.
  const auto logits =
      support::uploaded_matrix(std::array<float, 2U>{0x1p64F, 0x1p64F}, 1U, 2U,
                               "sce_large_equal_logits");
  const auto selected = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{1U}, 1U, "sce_large_equal_class");

  // When: loss executes log denominator + (row maximum - selected logit).
  const auto result =
      backend::device_softmax_cross_entropy_forward(logits.view, selected.view);

  // Then: the native FP32 loss retains log two and both probabilities are
  // exact.
  CHECK(support::scalar_bits(result.outputs().loss) == 0x3f31'7218U);
  const std::array<float, 2U> probabilities{0.5F, 0.5F};
  support::require_exact_values(
      support::download(result.outputs().softmax_probability), probabilities);
}

TEST_CASE("Should preserve frozen stores when softmax loss inputs exercise "
          "subnormals") {
  // Given: two nonuniform rows and one row with a subnormal tail probability.
  const auto logits =
      support::uploaded_matrix({2, 0, -1, 3}, 2U, 2U, "sce_fwd_kat_logits");
  const auto class_index = support::uploaded_index_vector(
      std::array<std::uint32_t, 2U>{0, 1}, 2U, "sce_fwd_kat_class");

  // When: stabilized exp/log and every ascending store execute twice.
  const auto first = backend::device_softmax_cross_entropy_forward(
      logits.view, class_index.view);
  const auto second = backend::device_softmax_cross_entropy_forward(
      logits.view, class_index.view);

  // Then: the stabilized log1p route matches the exact binary64-rounded fp32
  // loss and frozen probabilities.
  const auto loss = support::download(first.outputs().loss);
  const auto probability =
      support::download(first.outputs().softmax_probability);
  REQUIRE(loss.size() == 1U);
  CHECK(std::bit_cast<std::uint32_t>(loss.front()) == 0x3d94'8f50U);
  support::require_tensor_bits(
      first.outputs().softmax_probability,
      {0x3f61'7beaU, 0x3df4'20a9U, 0x3c93'57d1U, 0x3f7b'6541U});
  support::require_exact_values(loss, support::download(second.outputs().loss));
  support::require_exact_values(
      probability, support::download(second.outputs().softmax_probability));

  const auto tail =
      support::uploaded_matrix({0, -100}, 1U, 2U, "sce_fwd_tail_logits");
  const auto tail_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{0}, 1U, "sce_fwd_tail_class");
  const auto tail_result =
      backend::device_softmax_cross_entropy_forward(tail.view, tail_class.view);
  const auto tail_probability =
      support::download(tail_result.outputs().softmax_probability);
  REQUIRE(tail_probability.size() == 2U);
  const std::uint32_t rare_bits =
      std::bit_cast<std::uint32_t>(tail_probability.back());
  CHECK(rare_bits > 0U);
  CHECK(rare_bits < 0x0080'0000U);
}

void require_loss_within_two_ulps(const backend::DeviceFloatStorage &loss,
                                  double binary64_reference) {
  const auto observed = support::download(loss);
  REQUIRE(observed.size() == 1U);
  const float expected_loss = static_cast<float>(binary64_reference);
  const std::uint32_t observed_bits =
      std::bit_cast<std::uint32_t>(observed.front());
  const std::uint32_t expected_bits =
      std::bit_cast<std::uint32_t>(expected_loss);
  const std::uint32_t ulp_distance = observed_bits >= expected_bits
                                         ? observed_bits - expected_bits
                                         : expected_bits - observed_bits;
  CHECK(observed.front() > 0.0F);
  CHECK(ulp_distance <= 2U);
}

TEST_CASE("Should avoid log-one-plus cancellation when a confident softmax row "
          "executes") {
  // Given: two separate confident rows where naive binary32 log(1 + small)
  // suffers severe or complete cancellation (for [0, -20], 1.0f + expf(-20)
  // rounds to exact 1.0f so naive logf returns 0.0f).
  const auto extreme_logits =
      support::uploaded_matrix({0.0F, -20.0F}, 1U, 2U, "sce_fwd_extreme_logit");
  const auto extreme_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{0U}, 1U, "sce_fwd_extreme_class");
  const auto wide_logits = support::uploaded_matrix(
      {12.0F, 0.0F, -1.0F, -2.0F}, 1U, 4U, "sce_fwd_confident_logits");
  const auto wide_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{0U}, 1U, "sce_fwd_confident_class");

  // When: each confident row executes independently through binary32 log1p.
  const auto extreme_result = backend::device_softmax_cross_entropy_forward(
      extreme_logits.view, extreme_class.view);
  const auto wide_result = backend::device_softmax_cross_entropy_forward(
      wide_logits.view, wide_class.view);

  // Then: each row retains positive binary32 loss within two ULPs of binary64.
  require_loss_within_two_ulps(extreme_result.outputs().loss,
                               std::log1p(std::exp(-20.0)));
  require_loss_within_two_ulps(
      wide_result.outputs().loss,
      std::log1p(std::exp(-12.0) + std::exp(-13.0) + std::exp(-14.0)));
}

TEST_CASE("Should retain later tied maxima when softmax log-one-plus separates "
          "the first argmax") {
  // Given: a single row with two tied maximum logits.
  const auto tied_logits = support::uploaded_matrix(
      {5.0F, 5.0F, -1.0F, -2.0F}, 1U, 4U, "sce_fwd_tied_logits");
  const auto tied_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{1U}, 1U, "sce_fwd_tied_class");

  // When: binary32 log1p separates only the first argmax column.
  const auto tied_result = backend::device_softmax_cross_entropy_forward(
      tied_logits.view, tied_class.view);

  // Then: the second tied maximum still contributes 1.0 to non_maximum_sum.
  require_loss_within_two_ulps(
      tied_result.outputs().loss,
      std::log1p(1.0 + std::exp(-6.0) + std::exp(-7.0)));
  const auto probabilities =
      support::download(tied_result.outputs().softmax_probability);
  REQUIRE(probabilities.size() == 4U);
  CHECK(probabilities[0U] == probabilities[1U]);
}

TEST_CASE("Should preserve refusal precedence when softmax structure or label "
          "dtype is invalid") {
  // Given: valid storage with separately malformed ranks, batches, and dtype.
  const std::array<float, 4U> values{0, 0, 0, 0};
  const std::array<std::uint32_t, 2U> indices{0, 1};
  auto logits_storage = support::upload(values, "sce_fwd_shape_logits");
  auto class_storage = support::upload_indices(indices, "sce_fwd_shape_class");
  const auto logits_rank_one = support::vector_view(logits_storage, 4U);
  const auto logits = support::matrix_view(logits_storage, 2U, 2U);
  const backend::DeviceUInt32TensorView class_rank_two(
      class_storage, support::index_contiguous_descriptor(
                         class_storage, std::array<std::uint64_t, 2U>{1, 2}));
  const backend::DeviceUInt32TensorView class_short =
      support::index_vector_view(class_storage, 1U);

  // When: support::require_binary_rank_and_dimension_refusals exercises inputs.
  // Then: logits rank, label rank, and batch dimension refuse in order.
  support::require_binary_rank_and_dimension_refusals(
      backend::device_softmax_cross_entropy_forward<float>,
      std::array{logits_rank_one, logits},
      std::array{class_rank_two, class_short},
      backend::DeviceErrorCode::dimension_mismatch);
  support::require_error(
      [&] {
        static_cast<void>(backend::DeviceUInt32TensorView(
            class_storage, support::index_contiguous_descriptor(
                               class_storage, std::array<std::uint64_t, 1U>{2},
                               contracts::ElementDataType::binary32)));
      },
      backend::DeviceErrorCode::unsupported_source_dtype);
}

TEST_CASE(
    "Should refuse atomically when labels or softmax arithmetic are invalid") {
  // Given: every nonfinite identity, an invalid class, and finite overflow.
  const std::array<float, 3U> nonfinite_values{
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN()};
  const auto valid_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{0}, 1U, "sce_fwd_valid_class");
  const auto require_nonfinite_preserved =
      [&](std::array<float, 2U> values,
          const backend::DeviceUInt32TensorView &selected,
          std::string_view label, backend::DeviceErrorCode expected) {
        const auto logits = support::uploaded_matrix(values, 1U, 2U, label);
        support::require_error(
            [&] {
              static_cast<void>(backend::device_softmax_cross_entropy_forward(
                  logits.view, selected));
            },
            expected);
        support::require_exact_values(support::download(logits.storage),
                                      values);
      };

  // When: require_nonfinite_preserved exercises the stated case inputs.
  for (float nonfinite_value : nonfinite_values) {
    // Then: preflight rejects each nonfinite input without source mutation.
    require_nonfinite_preserved({0, nonfinite_value}, valid_class.view,
                                "sce_fwd_nonfinite_logits",
                                backend::DeviceErrorCode::non_finite);
  }

  const auto invalid_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{2}, 1U, "sce_fwd_invalid_class");
  require_nonfinite_preserved(
      {0, 0}, invalid_class.view, "sce_fwd_finite_logits",
      backend::DeviceErrorCode::class_index_out_of_range);
  require_nonfinite_preserved(
      {std::numeric_limits<float>::quiet_NaN(), 0}, invalid_class.view,
      "sce_fwd_competing_logits",
      backend::DeviceErrorCode::class_index_out_of_range);

  const auto tail_class = support::uploaded_index_vector(
      std::array<std::uint32_t, 1U>{1}, 1U, "sce_fwd_overflow_class");
  require_nonfinite_preserved(
      {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()},
      tail_class.view, "sce_fwd_overflow_logits",
      backend::DeviceErrorCode::non_finite);
}

TEST_CASE("Should refuse admission when uint32 storage identity is forged") {
  // Given: equal-sized class-index allocations and one authenticated
  // descriptor.
  // When: run exercises the stated case inputs.
  // Then: the foreign allocation cannot consume the owner's metadata.
  support::require_forged_identity_refusal<backend::DeviceUInt32TensorView>(
      [](std::string_view label) {
        return support::upload_indices(std::array<std::uint32_t, 2U>{0U, 1U},
                                       label);
      },
      contracts::ElementDataType::unsigned32);
}

} // namespace
