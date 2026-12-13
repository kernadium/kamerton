#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <span>

#include "hip_residual_graph_execution_test_support.hpp"

using namespace kamerton::hip::backend::graph_execution_test_support;

namespace {

TEST_CASE("Should refuse a residual graph when its block inventory is empty") {
  // Given: a valid residual view and no block parameter records.
  const std::array<float, 1U> residual_storage{1};
  const auto residual = support::contiguous(
      residual_storage, std::array<std::uint64_t, 2U>{1, 1});
  const backend::DeviceResidualGraphForwardRequest request{
      .residual_stream = residual,
      .blocks = std::span<const backend::DeviceResidualBlockParameters>{},
      .rms_epsilon = 1.0,
  };
  const auto execution = support::bf16_device_execution();

  // When: support::require_backend_error exercises the stated case inputs.
  // Then: N=0 is a typed refusal before device allocation or launch.
  support::require_backend_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            request, execution));
      },
      backend::DeviceBackendErrorCode::invalid_extent);
}

TEST_CASE(
    "Should refuse an input-projected graph when its preflight is invalid") {
  // Given: one two-block graph plus mismatched projection, empty inventory,
  // and unsupported provider requests.
  const graph_support::PositiveStrideGraph graph;
  const auto residual_request = graph.request();
  constexpr std::uint64_t rows =
      backend::backward_test_support::block_batch_rows;
  constexpr std::uint64_t model_width =
      backend::backward_test_support::block_model_width;
  constexpr std::uint64_t input_width = graph_support::graph_input_width;
  std::array<float, rows * input_width> input_storage{};
  input_storage.fill(1.0F);
  std::array<float, model_width * input_width> weight_storage{};
  weight_storage[0U] = 1.0F;
  std::array<float, model_width * model_width> mismatched_weight_storage{};
  mismatched_weight_storage[0U] = 1.0F;
  const auto input = support::contiguous(input_storage, {rows, input_width});
  const auto weight =
      support::contiguous(weight_storage, {model_width, input_width});
  const auto mismatched_weight = support::contiguous(
      mismatched_weight_storage, {model_width, model_width});
  const auto make_request =
      [&](const dtypes::TensorView<float> &projection_weight,
          std::span<const backend::DeviceResidualBlockParameters> blocks) {
        return backend::DeviceInputProjectedResidualGraphForwardRequest{
            .input = input,
            .input_projection_weight = projection_weight,
            .blocks = blocks,
            .rms_epsilon = residual_request.rms_epsilon,
        };
      };
  const auto execution = support::bf16_device_execution();

  // When: support::require_kernel_error exercises the stated case inputs.
  // Then: each error is typed before device allocation or launch.
  support::require_kernel_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            make_request(mismatched_weight, residual_request.blocks),
            execution));
      },
      kernels::KernelErrorCode::dimension_mismatch);
  support::require_backend_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            make_request(
                weight,
                std::span<const backend::DeviceResidualBlockParameters>{}),
            execution));
      },
      backend::DeviceBackendErrorCode::invalid_extent);
  const auto wrong_device = support::wrong_gpu_device_execution();
  graph_support::require_device_binding_refusal([&] {
    static_cast<void>(support::device_executor().staged_graph_forward(
        make_request(weight, residual_request.blocks), wrong_device));
  });
}

TEST_CASE("Should preserve a residual or input-projected graph when backward "
          "preflight refuses") {
  // Given: valid two-block requests plus refused route, owner, shape, and
  // finite-domain inputs.
  const graph_support::PositiveStrideGraph residual_graph;
  const graph_support::InputProjectedPositiveStrideGraph input_projected_graph;
  const graph_support::RefusedResidualGradients refused;

  // When: each refused input and then the valid gradient reach the backward.
  // Then: preflight refused without consuming the authority, and the valid
  // gradient consumed it once.
  SUBCASE("residual_graph") {
    const auto result = graph_support::require_preflight_preserves_cache(
        residual_graph.request(), residual_graph.result_gradient(),
        refused.gradients());
    CHECK(result.blocks.size() == 2U);
  }
  SUBCASE("input_projected_graph") {
    const auto result = graph_support::require_preflight_preserves_cache(
        input_projected_graph.request(),
        input_projected_graph.result_gradient(), refused.gradients());
    CHECK(result.blocks.size() == 2U);
  }
}

TEST_CASE("Should refuse an input-projected graph when projection overflows") {
  // Given: finite raw input and weight whose product overflows before one
  // otherwise finite zero-valued residual block.
  const graph_support::ScalarResidualGraphFixture fixture;
  const auto &scalar = fixture.scalar();

  // When: the input-projected forward runs on the device.
  // Then: the projection's persistent status prevents publication.
  graph_support::require_nonfinite_forward(
      fixture.zero_graph(scalar.maximum_gradient(), scalar.two_weight()));
}

TEST_CASE("Should refuse final normalization when composite preflight is "
          "invalid") {
  // Given: a valid graph plus wrong-rank, wrong-width, nonfinite, and
  // unsupported final-normalization requests.
  const graph_support::PositiveStrideOutputHeadFixture fixture;
  constexpr std::uint64_t model_width =
      backend::backward_test_support::block_model_width;
  std::array<float, model_width> scale_storage{};
  scale_storage.fill(1.0F);
  const std::array<float, 1U> narrow_storage{1};
  std::array<float, model_width> nonfinite_storage{};
  nonfinite_storage.fill(1.0F);
  nonfinite_storage[1U] = std::numeric_limits<float>::infinity();
  const auto execution = support::bf16_device_execution();

  // When: support::require_kernel_error exercises the stated case inputs.
  // Then: every refusal is typed before device allocation or launch.
  support::require_kernel_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            fixture.final_normalized_request(
                support::contiguous(scale_storage, {1U, model_width})),
            execution));
      },
      kernels::KernelErrorCode::rank_mismatch);
  support::require_kernel_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            fixture.final_normalized_request(
                support::contiguous(narrow_storage, {1})),
            execution));
      },
      kernels::KernelErrorCode::dimension_mismatch);
  support::require_nonfinite_error([&] {
    static_cast<void>(support::device_executor().staged_graph_forward(
        fixture.final_normalized_request(
            support::contiguous(nonfinite_storage, {model_width})),
        execution));
  });
  support::require_backend_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            fixture.final_normalized_request(fixture.scale()),
            support::wrong_gpu_device_execution()));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
}

} // namespace
