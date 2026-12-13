#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_residual_graph_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace graph_support = kamerton::hip::backend::graph_test_support;
namespace support = kamerton::hip::backend::test_support;

namespace {

TEST_CASE("Should consume a staged graph cache when its backward overflows on "
          "the device") {
  // Given: zero-valued graphs and a finite terminal gradient whose reverse
  // overflows inside the stated stage only after consumption.
  const graph_support::ScalarResidualGraphFixture fixture;
  const auto &scalar = fixture.scalar();
  const auto zero_graph =
      fixture.zero_graph(scalar.zero_matrix(), scalar.zero_matrix());
  const std::array<float, 1U> two_storage{2.0F};
  const auto two_scale = support::contiguous(two_storage, {1U});

  // When: the forward and then its overflowing backward run on the device.
  // Then: the stage's non-finite status refuses every gradient publication
  // and the retained authority stays consumed.
  SUBCASE("chained_final_normalization") {
    // The output head's derivative stays finite; the retained final scale two
    // overflows in the chained reverse.
    graph_support::require_overflow_consumes_cache<
        backend::DeviceOutputProjectedResidualGraphForwardRequest>(
        fixture.output_head_request(zero_graph, two_scale, scalar.one_matrix(),
                                    std::nullopt),
        scalar.maximum_gradient());
  }
  SUBCASE("final_normalization") {
    // The terminal gradient times the final scale two overflows.
    graph_support::require_overflow_consumes_cache<
        backend::DeviceFinalNormalizedResidualGraphForwardRequest>(
        {.graph = zero_graph, .final_normalization_scale = two_scale},
        scalar.maximum_gradient());
  }
  SUBCASE("residual_blocks") {
    // Two zero blocks whose down projection two overflows the reverse.
    const backend::DeviceResidualBlockParameters block{
        .normalization_scale = scalar.one_scale(),
        .up_projection_weight = scalar.zero_matrix(),
        .gate_projection_weight = scalar.zero_matrix(),
        .down_projection_weight = scalar.two_weight(),
    };
    const std::array<backend::DeviceResidualBlockParameters, 2U> blocks{block,
                                                                        block};
    graph_support::require_overflow_consumes_cache<
        backend::DeviceResidualGraphForwardRequest>(
        {
            .residual_stream = scalar.zero_matrix(),
            .blocks =
                std::span<const backend::DeviceResidualBlockParameters>(blocks),
            .rms_epsilon = 1.0,
        },
        scalar.maximum_gradient());
  }
  SUBCASE("input_projection_weight_gradient") {
    // A largest-finite input times the upstream value two overflows only the
    // input-projection weight gradient.
    graph_support::require_overflow_consumes_cache<
        backend::DeviceInputProjectedResidualGraphForwardRequest>(
        fixture.zero_graph(scalar.maximum_gradient(), scalar.zero_matrix()),
        scalar.two_weight());
  }
}

TEST_CASE("Should preserve a final-normalized graph when backward preflight "
          "refuses") {
  // Given: one valid final-normalized request plus refused route, owner,
  // shape, and finite-domain inputs.
  const graph_support::InputProjectedPositiveStrideGraph graph;
  std::array<float, backend::backward_test_support::block_model_width>
      scale_storage{};
  scale_storage.fill(1.0F);
  const backend::DeviceFinalNormalizedResidualGraphForwardRequest request{
      .graph = graph.request(),
      .final_normalization_scale = support::contiguous(
          scale_storage, {backend::backward_test_support::block_model_width}),
  };
  const graph_support::RefusedResidualGradients refused;

  // When: each refused input and then the valid gradient reach the backward.
  const auto result = graph_support::require_preflight_preserves_cache(
      request, graph.result_gradient(), refused.gradients());

  // Then: all preflight failures left the authority usable; execution
  // consumed it exactly once.
  CHECK(result.blocks.size() == 2U);
}

} // namespace
