// One cache; owner=Kokkos
// One paired SwiGLU reverse-cache fixture joins raw gates, BF16 derivative
// stores, signed zeros and move-once versus retryable authority. Splitting this
// fixture would duplicate its shared setup or separate coupled authority and
// exact-store assertions.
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
#include "kamerton/kokkos/backend/swiglu_backward.hpp"
#include "swiglu_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should retain BF16 raw-gate caches when compound SwiGLU reverse "
          "executes") {
  // Given: exactly representable BF16 operands and a saturated stable sigmoid.
  const auto up = support::uploaded_bf16_matrix({0x3b80U, 0xc040U}, 1U, 2U,
                                                "swiglu_bf16_up");
  const auto gate = support::uploaded_bf16_matrix({0x4200U, 0x8000U}, 1U, 2U,
                                                  "swiglu_bf16_raw_gate");
  const auto gradient = support::uploaded_bf16_matrix(
      {0x3b80U, 0x3f80U}, 1U, 2U, "swiglu_bf16_gradient");
  auto forward = backend::device_swiglu_forward(up.view, gate.view);
  CHECK(forward.backward_cache().require().gate_projection.storage().data() ==
        gate.storage.data());
  CHECK(forward.backward_cache()
            .require()
            .gate_projection.descriptor()
            .element_data_type() == contracts::ElementDataType::bfloat16);

  // When: reverse consumes the retained uint16 raw gates exactly once.
  const auto result = backend::device_swiglu_backward(forward, gradient.view);

  // Then: only final branch gradients store to BF16; signed zeros are retained.
  const auto gated = support::download(forward.outputs().gated_activation);
  const auto up_gradient = support::download(result.up_projection_gradient());
  const auto gate_gradient =
      support::download(result.gate_projection_gradient());
  CHECK(gated[0U] == 0x3e00U);
  CHECK(gated[1U] == 0U);
  CHECK(up_gradient[0U] == 0x3e00U);
  CHECK(up_gradient[1U] == 0x8000U);
  CHECK(gate_gradient[0U] == 0x3780U);
  CHECK(gate_gradient[1U] == 0xbfc0U);
  CHECK_FALSE(forward.backward_cache().available());
  support::require_error(
      [&] {
        static_cast<void>(
            backend::device_swiglu_backward(forward, gradient.view));
      },
      backend::DeviceErrorCode::stale_or_missing_cache);
}

static_assert(support::move_only_v<backend::DeviceSwiGluBackwardResult>);

void require_backward(const backend::DeviceTensorView &up_projection,
                      const backend::DeviceTensorView &gate_projection,
                      const backend::DeviceTensorView &result_gradient,
                      contracts::TensorViewClass expected_up_class,
                      contracts::TensorViewClass expected_gate_class,
                      contracts::TensorViewClass expected_gradient_class,
                      std::span<const float> expected_up_gradient,
                      std::span<const float> expected_gate_gradient) {
  auto [first_forward, second_forward] = support::run_twice([&] {
    return backend::device_swiglu_forward(up_projection, gate_projection);
  });

  // When: two independent paired authorities execute on the physical device.
  const auto first =
      backend::device_swiglu_backward(first_forward, result_gradient);
  const auto second =
      backend::device_swiglu_backward(second_forward, result_gradient);

  // Then: both branch stores repeat and own fresh, mutually distinct storage.
  support::require_repeated_values(first.up_projection_gradient(),
                                   second.up_projection_gradient(),
                                   expected_up_gradient);
  support::require_repeated_values(first.gate_projection_gradient(),
                                   second.gate_projection_gradient(),
                                   expected_gate_gradient);
  CHECK(first.up_projection_gradient_shape() ==
        up_projection.descriptor().shape());
  CHECK(first.up_projection_view_class() == expected_up_class);
  CHECK(first.gate_projection_view_class() == expected_gate_class);
  CHECK(first.result_gradient_view_class() == expected_gradient_class);
  CHECK(first.gate_projection_gradient_shape() ==
        up_projection.descriptor().shape());
  support::require_outputs_disjoint({first.up_projection_gradient().data(),
                                     first.gate_projection_gradient().data()},
                                    up_projection, gate_projection,
                                    result_gradient);
  support::require_route(
      first.route(), "kokkos_range_policy_swiglu_backward_fp32",
      "direct_two_branch_products_no_reduction_no_floating_atomics");
  support::require_backward_cache_consumed(first_forward, second_forward, [&] {
    static_cast<void>(
        backend::device_swiglu_backward(first_forward, result_gradient));
  });
}

TEST_CASE(
    "Should execute ordinary SwiGLU backward when every layout class runs") {
  // Given: exact branch inputs in all matrix classes with NaN fillers outside
  // every logical domain.
  const std::array<float, 4U> expected_up_gradient{32, 128, 384, 1024};
  const std::array<float, 4U> expected_gate_gradient{2, 6, 12, 20};
  const support::DeviceMatrixLayouts up({2, 3, 4, 5}, 2U, 2U, "swiglu_bwd_up");
  const support::DeviceMatrixLayouts gate({32, 64, 128, 256}, 2U, 2U,
                                          "swiglu_bwd_gate");
  const support::DeviceMatrixLayouts gradient({1, 2, 3, 4}, 2U, 2U,
                                              "swiglu_bwd_gradient");

  // When: run_three_role_layouts sweeps every realizable matrix layout class.
  // Then: require_backward checks every operand role with inert sentinels.
  support::run_three_role_layouts(
      up, "SwiGLU backward up", gate, "SwiGLU backward gate", gradient,
      "SwiGLU backward gradient",
      contracts::TensorViewClass::transposed_or_permuted_zero_offset,
      [&](const auto &up_view, const auto &gate_view, const auto &gradient_view,
          contracts::TensorViewClass up_class,
          contracts::TensorViewClass gate_class,
          contracts::TensorViewClass gradient_class) {
        require_backward(up_view, gate_view, gradient_view, up_class,
                         gate_class, gradient_class, expected_up_gradient,
                         expected_gate_gradient);
      });
}

TEST_CASE("Should preserve signed zeros and subnormals when both SwiGLU "
          "branches store") {
  // Given: exact zero signs and minimum-normal products at the reverse seam.
  const float negative_zero = std::bit_cast<float>(0x8000'0000U);
  const float minimum_normal = std::bit_cast<float>(0x0080'0000U);
  const auto up_projection = support::uploaded_matrix(
      {2, -3, minimum_normal, -minimum_normal}, 2U, 2U, "swiglu_bwd_exact_up");
  const auto gate_projection = support::uploaded_matrix(
      {0, negative_zero, minimum_normal, minimum_normal}, 2U, 2U,
      "swiglu_bwd_exact_gate");
  const auto result_gradient = support::uploaded_matrix(
      {1, 1, 1, 1}, 2U, 2U, "swiglu_bwd_exact_gradient");
  auto forward =
      backend::device_swiglu_forward(up_projection.view, gate_projection.view);

  // When: each declared product crosses its own fp32 store boundary.
  const auto result =
      backend::device_swiglu_backward(forward, result_gradient.view);

  // Then: exact signed-zero and subnormal identities are retained.
  support::require_tensor_bits(
      result.up_projection_gradient(),
      {0x0000'0000U, 0x8000'0000U, 0x0040'0000U, 0x0040'0000U});
  support::require_tensor_bits(
      result.gate_projection_gradient(),
      {0x3f80'0000U, 0xbfc0'0000U, 0x0040'0000U, 0x8040'0000U});
}

TEST_CASE(
    "Should preserve paired cache when SwiGLU admission refuses retryably") {
  // Given: one forward authority, malformed gradients, and mutable exact input.
  const auto up_projection =
      support::uploaded_matrix({2, 4}, 1U, 2U, "swiglu_bwd_retry_up");
  const auto gate_projection =
      support::uploaded_matrix({32, 64}, 1U, 2U, "swiglu_bwd_retry_gate");
  auto gradient_storage =
      support::upload(std::array<float, 2U>{1, 2}, "swiglu_bwd_retry_gradient");
  const backend::DeviceTensorView finite_gradient =
      support::matrix_view(gradient_storage, 1U, 2U);
  const backend::DeviceTensorView rank_one_gradient =
      support::vector_view(gradient_storage, 2U);
  const auto narrow_gradient =
      support::uploaded_matrix({std::numeric_limits<float>::infinity()}, 1U, 1U,
                               "swiglu_bwd_retry_narrow");
  const auto nonfinite_gradient =
      support::uploaded_matrix({std::numeric_limits<float>::infinity(), 1}, 1U,
                               2U, "swiglu_bwd_retry_nonfinite");
  auto forward =
      backend::device_swiglu_forward(up_projection.view, gate_projection.view);

  // When: structural and device-input refusals preserve retry before restoring.
  const auto corrected = support::retry_backward_after_preservable_errors(
      forward, backend::device_swiglu_backward<float>,
      {{rank_one_gradient, backend::DeviceErrorCode::rank_mismatch,
        "SwiGLU-backward result gradient rank differs from the contract"},
       {narrow_gradient.view, backend::DeviceErrorCode::dimension_mismatch},
       {nonfinite_gradient.view, backend::DeviceErrorCode::non_finite}},
      up_projection.storage, 2.0F, finite_gradient);

  // Then: both products use corrected device values and consume the pair once.
  const std::array<float, 2U> expected_up{32, 128};
  const std::array<float, 2U> expected_gate{2, 4};
  support::require_exact_values(
      support::download(corrected.up_projection_gradient()), expected_up);
  support::require_exact_values(
      support::download(corrected.gate_projection_gradient()), expected_gate);
  support::require_stale_swiglu_caches(forward);

  // Then: structural precedence remains stable even when authority is stale.
  support::require_error(
      [&] {
        static_cast<void>(
            backend::device_swiglu_backward(forward, rank_one_gradient));
      },
      backend::DeviceErrorCode::rank_mismatch);
  support::require_error(
      [&] {
        static_cast<void>(
            backend::device_swiglu_backward(forward, narrow_gradient.view));
      },
      backend::DeviceErrorCode::dimension_mismatch);
  support::require_error(
      [&] {
        static_cast<void>(
            backend::device_swiglu_backward(forward, finite_gradient));
      },
      backend::DeviceErrorCode::stale_or_missing_cache);
}

TEST_CASE("Should consume paired cache when SwiGLU arithmetic overflows") {
  // Given: finite forwards that overflow each branch in turn under a finite
  // maximum upstream gradient.
  const std::array<std::array<float, 2U>, 2U> branch_values{{
      {1, 2},
      {2, 1},
  }};
  const auto maximum_gradient =
      support::uploaded_matrix({std::numeric_limits<float>::max()}, 1U, 1U,
                               "swiglu_bwd_overflow_maximum");
  const auto one_gradient =
      support::uploaded_matrix({1}, 1U, 1U, "swiglu_bwd_overflow_one");

  // When: each overflowing branch runs against a maximum upstream gradient.
  for (std::size_t branch_index = 0U; branch_index < branch_values.size();
       ++branch_index) {
    CAPTURE(branch_index);
    const auto &branch = branch_values[branch_index];
    const auto up_projection = support::uploaded_matrix(
        {branch[0U]}, 1U, 1U, "swiglu_bwd_overflow_up");
    const auto gate_projection = support::uploaded_matrix(
        {branch[1U]}, 1U, 1U, "swiglu_bwd_overflow_gate");
    auto forward = backend::device_swiglu_forward(up_projection.view,
                                                  gate_projection.view);
    // Then: each overflow after arithmetic entry consumes and refuses retry.
    support::require_overflow_consumes_cache(
        forward, backend::device_swiglu_backward<float>, maximum_gradient.view,
        one_gradient.view);
  }
}

TEST_CASE("Should consume paired authority once when a SwiGLU cache moves") {
  // Given: a valid authority whose ownership moves before reverse evaluation.
  const auto [up_projection, gate_projection] =
      support::upload_unit_swiglu_pair("swiglu_bwd_move");
  const auto result_gradient =
      support::uploaded_matrix({4}, 1U, 1U, "swiglu_bwd_move_gradient");
  auto source =
      backend::device_swiglu_forward(up_projection.view, gate_projection.view);

  // When: move transfers the pair and reverse consumes the destination.
  auto destination = std::move(source);
  const auto result =
      backend::device_swiglu_backward(destination, result_gradient.view);

  // Then: source and destination are stale while both outputs remain exact.
  CHECK_FALSE(source.backward_cache().available());
  CHECK_FALSE(destination.backward_cache().available());
  const std::array<float, 1U> expected_up{128};
  const std::array<float, 1U> expected_gate{8};
  support::require_exact_values(
      support::download(result.up_projection_gradient()), expected_up);
  support::require_exact_values(
      support::download(result.gate_projection_gradient()), expected_gate);
}

} // namespace
