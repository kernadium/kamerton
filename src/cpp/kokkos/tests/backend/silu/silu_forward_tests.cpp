#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/silu_forward.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

void require_forward(const backend::DeviceTensorView &gate_projection,
                     contracts::TensorViewClass expected_view_class,
                     std::span<const float> expected) {
  // When: the same admitted view executes twice through the physical device.
  const auto first = backend::device_silu_forward(gate_projection);
  const auto second = backend::device_silu_forward(gate_projection);

  // Then: output bits repeat, storage is fresh, and the exact input is cached.
  support::require_repeated_values(first.outputs().silu_gate,
                                   second.outputs().silu_gate, expected);
  CHECK(first.outputs().silu_gate_shape ==
        gate_projection.descriptor().shape());
  CHECK(first.backward_cache().metadata().descriptor().view_class() ==
        expected_view_class);
  support::require_outputs_disjoint({first.outputs().silu_gate.data()},
                                    gate_projection);
  support::require_exact_cache(first.backward_cache().require(),
                               gate_projection);
  support::require_route(
      first.route(), "kokkos_range_policy_silu_forward_fp32_kokkos_exp",
      "direct_sign_selected_nonpositive_exponential_no_reduction_no_floating_"
      "atomics");
}

TEST_CASE(
    "Should execute execution SiLU forward when every layout class runs") {
  static_assert(
      support::encapsulated_forward_result_v<
          backend::DeviceSiluForwardResult,
          &backend::BasicDeviceSiluForwardOutputs<float>::silu_gate,
          &backend::BasicDeviceSiluForwardOutputs<float>::silu_gate_shape>);
  static_assert(support::encapsulated_forward_result_v<
                backend::BasicDeviceSiluForwardResult<backend::DeviceBFloat16>,
                &backend::BasicDeviceSiluForwardOutputs<
                    backend::DeviceBFloat16>::silu_gate,
                &backend::BasicDeviceSiluForwardOutputs<
                    backend::DeviceBFloat16>::silu_gate_shape>);
  // Given: exact signed-zero and saturation cases guarded by NaN fillers.
  const float negative_zero = std::bit_cast<float>(0x8000'0000U);
  const float largest = std::numeric_limits<float>::max();
  const std::array<float, 4U> logical_values{
      negative_zero,
      0.0F,
      largest,
      -largest,
  };
  const std::array<float, 4U> expected{
      negative_zero,
      0.0F,
      largest,
      negative_zero,
  };
  const support::DeviceMatrixLayouts layouts(logical_values, 2U, 2U, "silu");

  // When: require_forward exercises the stated case inputs.
  // Then: direct traversal honors each positive-stride layout.
  for (const auto layout_class : {
           contracts::TensorViewClass::contiguous_zero_offset_row_major,
           contracts::TensorViewClass::transposed_or_permuted_zero_offset,
           contracts::TensorViewClass::offset_contiguous,
           contracts::TensorViewClass::strided_noncontiguous,
       }) {
    require_forward(layouts.view(layout_class), layout_class, expected);
  }

  // Then: no nonlogical filler was read or overwritten.
  layouts.require_unchanged_sentinels("SiLU forward");
}

TEST_CASE("Should select a stable SiLU exponential when magnitudes differ") {
  // Given: values that exercise both branches without a positive exponent.
  const auto gate_projection = support::uploaded_vector(
      {-100.0F, 100.0F, -1.0F, 1.0F}, "silu_stable_branches");

  // When: both sign-selected branches execute twice.
  const auto first = backend::device_silu_forward(gate_projection.view);
  const auto second = backend::device_silu_forward(gate_projection.view);
  const auto observed = support::download(first.outputs().silu_gate);
  const auto repeated = support::download(second.outputs().silu_gate);

  // Then: the ordinary device route repeats and remains finite at magnitude
  // 100.
  support::require_exact_values(observed, repeated);
  REQUIRE(observed.size() == 4U);
  for (const float value : observed) {
    CHECK(std::isfinite(value));
  }
  CHECK(std::signbit(observed[0U]));
  CHECK(observed[1U] == 100.0F);
  CHECK(observed[2U] > -0.27F);
  CHECK(observed[2U] < -0.26F);
  CHECK(observed[3U] > 0.73F);
  CHECK(observed[3U] < 0.74F);
}

TEST_CASE("Should preserve fp32 subnormals when SiLU forward runs") {
  // Given: the smallest positive and negative normal fp32 values.
  const auto gate_projection = support::uploaded_vector(
      {std::bit_cast<float>(0x0080'0000U), std::bit_cast<float>(0x8080'0000U)},
      "silu_subnormal_results");

  // When: sigmoid rounds to exactly one half at both inputs.
  const auto result = backend::device_silu_forward(gate_projection.view);

  // Then: the products retain their signed subnormal fp32 identities.
  support::require_tensor_bits(result.outputs().silu_gate,
                               {0x0040'0000U, 0x8040'0000U});
}

TEST_CASE("Should execute rank-zero SiLU forward when shape S is scalar") {
  // Given: a backend-free rank-zero descriptor for one scalar.
  const auto gate_projection = support::uploaded_scalar(0.0F, "silu_rank_zero");

  // When: the generic logical traversal evaluates the scalar.
  const auto result = backend::device_silu_forward(gate_projection.view);

  // Then: rank-zero remains rank-zero and owns one fresh output element.
  CHECK(support::scalar_bits(result.outputs().silu_gate) == 0U);
  CHECK(result.outputs().silu_gate_shape.rank() == 0U);
  CHECK(result.outputs().silu_gate_shape ==
        gate_projection.view.descriptor().shape());
  support::require_exact_cache(result.backward_cache().require(),
                               gate_projection.view);
}

TEST_CASE("Should refuse nonfinite SiLU inputs when device arithmetic observes "
          "them") {
  // Given: each nonfinite fp32 input identity in independent storage.
  const std::array<float, 3U> nonfinite_values{
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };

  // When: run exercises the stated case inputs.
  for (std::size_t index = 0U; index < nonfinite_values.size(); ++index) {
    CAPTURE(index);
    const std::array<float, 1U> value{nonfinite_values[index]};
    const auto gate_projection =
        support::uploaded_vector(value, 1U, "silu_nonfinite");
    // Then: every logical nonfinite value closes through one typed refusal.
    support::require_error(
        [&] {
          static_cast<void>(backend::device_silu_forward(gate_projection.view));
        },
        backend::DeviceErrorCode::non_finite);
    support::require_exact_values(support::download(gate_projection.storage),
                                  value);
  }
  CHECK(backend::identifier(backend::DeviceErrorCode::non_finite) ==
        "non_finite");
}

} // namespace
