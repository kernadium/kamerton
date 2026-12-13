#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/residual_backward.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

void require_backward(const backend::DeviceTensorView &result_gradient,
                      contracts::TensorViewClass expected_view_class,
                      std::span<const float> expected) {
  // When: the same logical gradient executes through two physical calls.
  // Then: both exact copies repeat and all output allocations are independent.
  support::verify_move_only_repeated(
      [&] { return backend::device_residual_backward(result_gradient); },
      [&](const auto &first, const auto &second) {
        support::require_repeated_shaped(
            first.residual_stream_gradient(), second.residual_stream_gradient(),
            expected, first.residual_stream_gradient_shape(),
            result_gradient.descriptor().shape());
        support::require_repeated_shaped(
            first.down_projection_gradient(), second.down_projection_gradient(),
            expected, first.down_projection_gradient_shape(),
            result_gradient.descriptor().shape());
        CHECK(first.result_gradient_view_class() == expected_view_class);
        support::require_outputs_disjoint(
            {first.residual_stream_gradient().data(),
             first.down_projection_gradient().data()},
            result_gradient);
        support::require_route(
            first.route(), "kokkos_range_policy_residual_backward_fp32",
            "direct_two_output_copy_no_reduction_no_floating_atomics");
      });
}

TEST_CASE(
    "Should execute ordinary residual backward when every layout class runs") {
  // Given: one logical gradient in every admitted matrix class, with NaN
  // fillers outside each noncanonical view.
  const std::array<float, 4U> expected{1, -2, 3, 4};
  const support::DeviceMatrixLayouts layouts(expected, 2U, 2U,
                                             "residual_bwd_gradient");

  // When: require_backward exercises the stated case inputs.
  // Then: each layout is copied directly into two canonical outputs.
  support::run_one_role_layouts(layouts, "residual backward gradient",
                                [&](const auto &view, auto layout_class) {
                                  require_backward(view, layout_class,
                                                   expected);
                                });
}

TEST_CASE("Should preserve exact identities when both residual copies contain "
          "finite fp32 values") {
  // Given: signed zero, both smallest subnormals, and the finite maximum.
  const std::array<float, 4U> values{
      std::bit_cast<float>(0x8000'0000U),
      std::bit_cast<float>(0x0000'0001U),
      std::bit_cast<float>(0x8000'0001U),
      std::numeric_limits<float>::max(),
  };
  auto storage = support::upload(values, "residual_bwd_finite_bits");
  const backend::DeviceTensorView result_gradient(
      storage, support::contiguous_descriptor(
                   storage, std::array<std::uint64_t, 2U>{2, 2}));

  // When: the identity derivative stores both branch gradients separately.
  const auto result = backend::device_residual_backward(result_gradient);

  // Then: copying introduces no rounding or false arithmetic overflow.
  support::require_exact_values(
      support::download(result.residual_stream_gradient()), values);
  support::require_exact_values(
      support::download(result.down_projection_gradient()), values);
}

TEST_CASE("Should refuse before execution when residual backward inputs have "
          "rank one") {
  // Given: one finite rank-one gradient.
  const std::array<float, 2U> values{1, 2};
  auto storage = support::upload(values, "residual_bwd_rank_one");
  const backend::DeviceTensorView result_gradient(
      storage, support::contiguous_descriptor(
                   storage, std::array<std::uint64_t, 1U>{2}));

  // When: run exercises the stated case inputs.
  // Then: the structural refusal remains distinct from numeric status.
  support::require_error(
      [&] {
        static_cast<void>(backend::device_residual_backward(result_gradient));
      },
      backend::DeviceErrorCode::rank_mismatch,
      "residual-backward result-gradient rank differs from the contract");
}

TEST_CASE("Should reject residual backward when an input is nonfinite") {
  // Given: each nonfinite fp32 identity in independent borrowed storage.
  const std::array<float, 3U> nonfinite_values{
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  const std::array<std::uint64_t, 2U> shape{1, 1};

  // When: run exercises the stated case inputs.
  for (const float value : nonfinite_values) {
    const std::array<float, 1U> values{value};
    auto storage = support::upload(values, "residual_bwd_nonfinite");
    const backend::DeviceTensorView result_gradient(
        storage, support::contiguous_descriptor(storage, shape));
    // Then: no two-output result is published and input bytes are unchanged.
    support::require_error(
        [&] {
          static_cast<void>(backend::device_residual_backward(result_gradient));
        },
        backend::DeviceErrorCode::non_finite);
    support::require_exact_values(support::download(storage), values);
  }
}

} // namespace
