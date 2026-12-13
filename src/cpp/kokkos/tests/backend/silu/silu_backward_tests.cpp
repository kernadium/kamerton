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
#include "kamerton/kokkos/backend/silu_backward.hpp"
#include "kamerton/kokkos/backend/silu_forward.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE(
    "Should retain one-use raw cache when standalone BF16 SiLU executes") {
  // Given: signed-zero BF16 inputs and exact unit BF16 upstream gradients.
  const auto gate =
      support::uploaded_bf16_matrix({0U, 0x8000U}, 1U, 2U, "silu_bf16_gate");
  const auto gradient = support::uploaded_bf16_matrix({0x3f80U, 0x3f80U}, 1U,
                                                      2U, "silu_bf16_gradient");
  auto forward = backend::device_silu_forward(gate.view);

  // When: standalone reverse, not a graph SiLU handoff, consumes its authority.
  const auto result = backend::device_silu_backward(forward, gradient.view);

  // Then: signed zeros and the exact derivative one-half occupy uint16 storage.
  const auto output = support::download(forward.outputs().silu_gate);
  const auto reverse = support::download(result.input_gradient());
  CHECK(output[0U] == 0U);
  CHECK(output[1U] == 0x8000U);
  CHECK(reverse[0U] == 0x3f00U);
  CHECK(reverse[1U] == 0x3f00U);
  CHECK_FALSE(forward.backward_cache().available());
  const backend::DeviceBFloat16TensorView wrong_shape =
      support::matrix_view(gradient.storage, 2U, 1U);
  support::require_error(
      [&] {
        static_cast<void>(backend::device_silu_backward(forward, wrong_shape));
      },
      backend::DeviceErrorCode::shape_mismatch);
  support::require_error(
      [&] {
        static_cast<void>(
            backend::device_silu_backward(forward, gradient.view));
      },
      backend::DeviceErrorCode::stale_or_missing_cache);
}

static_assert(support::move_only_v<backend::DeviceSiluBackwardResult> &&
              std::movable<backend::DeviceSiluForwardResult>);

void require_backward(const backend::DeviceTensorView &gate_projection,
                      const backend::DeviceTensorView &result_gradient,
                      contracts::TensorViewClass expected_gate_class,
                      contracts::TensorViewClass expected_gradient_class,
                      std::span<const float> expected) {
  auto first_forward = backend::device_silu_forward(gate_projection);
  auto second_forward = backend::device_silu_forward(gate_projection);
  const float *retained_gate_pointer =
      first_forward.backward_cache().require().storage().data();

  // When: two distinct exact forward authorities execute reverse once each.
  const auto first =
      backend::device_silu_backward(first_forward, result_gradient);
  const auto second =
      backend::device_silu_backward(second_forward, result_gradient);

  // Then: bits repeat, gradients are fresh, and both authorities are consumed.
  support::require_repeated_values(first.input_gradient(),
                                   second.input_gradient(), expected);
  CHECK(first.input_gradient_shape() == gate_projection.descriptor().shape());
  CHECK(retained_gate_pointer == gate_projection.storage().data());
  support::require_backward_cache_consumed(first_forward, second_forward, [&] {
    static_cast<void>(
        backend::device_silu_backward(first_forward, result_gradient));
  });
  support::require_error(
      [&] { static_cast<void>(first_forward.backward_cache().require()); },
      backend::DeviceErrorCode::stale_or_missing_cache);
  CHECK(first.gate_projection_view_class() == expected_gate_class);
  CHECK(first.result_gradient_view_class() == expected_gradient_class);
  support::require_outputs_disjoint({first.input_gradient().data()},
                                    gate_projection, result_gradient,
                                    first_forward.outputs().silu_gate);
  support::require_route(
      first.route(), "kokkos_range_policy_silu_backward_fp32_kokkos_exp",
      "direct_sign_selected_derivative_no_reduction_no_floating_atomics");
}

TEST_CASE(
    "Should execute execution SiLU backward when every layout class runs") {
  // Given: zero gates and exact even gradients in every admitted layout class.
  const std::array<float, 4U> expected{1, 2, 3, 4};
  const support::DeviceMatrixLayouts gate({0, 0, 0, 0}, 2U, 2U,
                                          "silu_bwd_gate");
  const support::DeviceMatrixLayouts gradient({2, 4, 6, 8}, 2U, 2U,
                                              "silu_bwd_gradient");

  // When: run_two_role_layouts exercises require_backward across layout pairs.
  // Then: gate and upstream cover all four classes without touching sentinels.
  support::run_two_role_layouts(
      gate, "SiLU backward gate", gradient, "SiLU backward gradient", 2U,
      [&](const auto &gate_view, const auto &gradient_view,
          contracts::TensorViewClass gate_class,
          contracts::TensorViewClass gradient_class) {
        require_backward(gate_view, gradient_view, gate_class, gradient_class,
                         expected);
      });
}

TEST_CASE("Should preserve a subnormal when SiLU backward uses stable signs") {
  // Given: large finite gates on both sign-selected exponential branches.
  const auto gate_projection =
      support::uploaded_vector({-100.0F, 100.0F}, "silu_bwd_stable_gate");
  const auto result_gradient =
      support::uploaded_vector({1, 1}, "silu_bwd_stable_gradient");
  auto forward = backend::device_silu_forward(gate_projection.view);

  // When: the frozen ordered derivative executes on gfx1151.
  const auto result =
      backend::device_silu_backward(forward, result_gradient.view);
  const auto observed = support::download(result.input_gradient());

  // Then: the negative derivative is subnormal and the positive limit is one.
  REQUIRE(observed.size() == 2U);
  const std::uint32_t negative_bits =
      std::bit_cast<std::uint32_t>(observed[0U]);
  CHECK((negative_bits & 0x8000'0000U) == 0x8000'0000U);
  CHECK((negative_bits & 0x7f80'0000U) == 0U);
  CHECK((negative_bits & 0x007f'ffffU) != 0U);
  CHECK(observed[1U] == 1.0F);
}

TEST_CASE("Should differentiate rank-zero when SiLU cache moves once") {
  // Given: one scalar cache authority and an exact scalar upstream gradient.
  const auto gate_projection =
      support::uploaded_scalar(0.0F, "silu_bwd_scalar_gate");
  const auto result_gradient =
      support::uploaded_scalar(2.0F, "silu_bwd_scalar_gradient");
  auto original = backend::device_silu_forward(gate_projection.view);
  const float *retained_pointer =
      original.backward_cache().require().storage().data();

  // When: move ownership transfers before backward consumes the cache.
  auto moved = std::move(original);
  CHECK_FALSE(original.backward_cache().available());
  CHECK(moved.backward_cache().available());
  CHECK(moved.backward_cache().require().storage().data() == retained_pointer);
  const auto result =
      backend::device_silu_backward(moved, result_gradient.view);

  // Then: scalar shape and derivative remain exact under the moved authority.
  const auto observed = support::download(result.input_gradient());
  REQUIRE(observed.size() == 1U);
  CHECK(observed.front() == 1.0F);
  CHECK(result.input_gradient_shape().rank() == 0U);
  support::require_error(
      [&] { static_cast<void>(original.backward_cache().require()); },
      backend::DeviceErrorCode::stale_or_missing_cache);
}

TEST_CASE(
    "Should preserve retry when SiLU admission refuses before arithmetic") {
  // Given: one retryable zero-gate authority and several upstream defects.
  const auto gate_projection =
      support::uploaded_vector({0, 0}, "silu_bwd_retry_gate");
  const auto finite_gradient =
      support::uploaded_vector({2, 4}, "silu_bwd_retry_finite");
  auto nonfinite_storage = support::upload(
      std::array<float, 2U>{std::numeric_limits<float>::infinity(), 1},
      "silu_bwd_retry_nonfinite");
  const backend::DeviceTensorView mismatched_gradient =
      support::matrix_view(nonfinite_storage, 1U, 2U);
  const backend::DeviceTensorView nonfinite_gradient =
      support::vector_view(nonfinite_storage, 2U);
  auto retryable = backend::device_silu_forward(gate_projection.view);

  // When: support::require_backward_error_preserves_cache exercises inputs.
  // Then: shape and device input-status refusals preserve one valid retry.
  support::require_backward_error_preserves_cache(
      retryable, backend::device_silu_backward<float>, mismatched_gradient,
      backend::DeviceErrorCode::shape_mismatch);
  support::require_backward_error_preserves_cache(
      retryable, backend::device_silu_backward<float>, nonfinite_gradient,
      backend::DeviceErrorCode::non_finite);
  const auto corrected =
      backend::device_silu_backward(retryable, finite_gradient.view);
  const std::array<float, 2U> corrected_expected{1, 2};
  support::require_exact_values(support::download(corrected.input_gradient()),
                                corrected_expected);

  // Given: a separate finite request whose derivative multiplication overflows.
  const auto gate_two = support::uploaded_vector({2}, "silu_bwd_overflow_gate");
  const auto maximum_gradient = support::uploaded_vector(
      {std::numeric_limits<float>::max()}, "silu_bwd_overflow_gradient");
  const auto one_gradient =
      support::uploaded_vector({1}, "silu_bwd_one_gradient");
  auto consumed_on_entry = backend::device_silu_forward(gate_two.view);

  // When: run exercises the stated case inputs.
  // Then: arithmetic refusal occurs after consumption and cannot retry.
  support::require_overflow_consumes_cache(
      consumed_on_entry, backend::device_silu_backward<float>,
      maximum_gradient.view, one_gradient.view);
  CHECK(backend::identifier(backend::DeviceErrorCode::shape_mismatch) ==
        "shape_mismatch");
  CHECK(backend::identifier(backend::DeviceErrorCode::stale_or_missing_cache) ==
        "stale_or_missing_cache");
}

} // namespace
