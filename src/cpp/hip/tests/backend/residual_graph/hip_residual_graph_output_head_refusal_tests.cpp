#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_residual_graph_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace dtypes = kamerton::dtypes;
namespace graph_support = kamerton::hip::backend::graph_test_support;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;

namespace {

class EightWideZeroBlockGraph final {
public:
  EightWideZeroBlockGraph()
      : blocks_{{
            {.normalization_scale = unit_scale(),
             .up_projection_weight = support::contiguous(
                 zero_storage_, std::array<std::uint64_t, 2U>{8U, 8U}),
             .gate_projection_weight = support::contiguous(
                 zero_storage_, std::array<std::uint64_t, 2U>{8U, 8U}),
             .down_projection_weight = support::contiguous(
                 zero_storage_, std::array<std::uint64_t, 2U>{8U, 8U})},
        }} {
    for (std::size_t index = 0U; index < 8U; ++index) {
      identity_storage_[(index * 8U) + index] = 1.0F;
    }
  }
  EightWideZeroBlockGraph(const EightWideZeroBlockGraph &) = delete;
  EightWideZeroBlockGraph &operator=(const EightWideZeroBlockGraph &) = delete;
  EightWideZeroBlockGraph(EightWideZeroBlockGraph &&) = delete;
  EightWideZeroBlockGraph &operator=(EightWideZeroBlockGraph &&) = delete;

  [[nodiscard]] backend::DeviceFinalNormalizedResidualGraphForwardRequest
  request_with_final_scale(
      const dtypes::TensorView<float> &final_scale) const & {
    return {
        .graph = {support::contiguous(input_storage_,
                                      std::array<std::uint64_t, 2U>{1U, 8U}),
                  support::contiguous(identity_storage_,
                                      std::array<std::uint64_t, 2U>{8U, 8U}),
                  blocks_, 1.0},
        .final_normalization_scale = final_scale,
    };
  }
  backend::DeviceFinalNormalizedResidualGraphForwardRequest
  request_with_final_scale(const dtypes::TensorView<float> &) const && = delete;

  [[nodiscard]] dtypes::TensorView<float> unit_scale() const & {
    return support::contiguous(scale_storage_,
                               std::array<std::uint64_t, 1U>{8U});
  }
  dtypes::TensorView<float> unit_scale() const && = delete;

private:
  std::array<float, 8U> input_storage_{2, 2, 2, 2, 0, 0, 0, 0};
  std::array<float, 64U> identity_storage_{};
  std::array<float, 8U> scale_storage_{1, 1, 1, 1, 1, 1, 1, 1};
  std::array<float, 64U> zero_storage_{};
  std::array<backend::DeviceResidualBlockParameters, 1U> blocks_;
};

TEST_CASE("Should refuse a final-normalized graph when RMSNorm overflows") {
  // Given: a finite 8-wide graph with normalized element 2/sqrt(3) and a
  // BF16-finite scale whose first final normalized product overflows.
  const EightWideZeroBlockGraph zero_graph;
  const std::array<float, 8U> final_scale_storage{
      std::bit_cast<float>(0x7F7F'0000U), 1, 1, 1, 1, 1, 1, 1};
  const auto final_scale = support::contiguous(
      final_scale_storage, std::array<std::uint64_t, 1U>{8});
  const auto request = zero_graph.request_with_final_scale(final_scale);

  // When: the final-normalized forward runs on the device.
  // Then: the distinct final status prevents output publication.
  graph_support::require_nonfinite_forward(request);
}

TEST_CASE("Should refuse an output head when composite preflight is invalid") {
  // Given: one valid final-normalized graph plus malformed output weights,
  // biases, finite domains, and provider identity.
  const graph_support::PositiveStrideOutputHeadFixture fixture;
  constexpr std::uint64_t model_width =
      backend::backward_test_support::block_model_width;
  std::array<float, 3U * model_width> weight_storage{};
  weight_storage[0U] = 1.0F;
  const std::array<float, 3U> narrow_weight_storage{1, 0, -1};
  const std::array<float, 3U> bias_storage{0.25F, -0.5F, 0.75F};
  const std::array<float, 2U> narrow_bias_storage{0, 0};
  std::array<float, 3U * model_width> nonfinite_weight_storage{};
  nonfinite_weight_storage[4U] = std::numeric_limits<float>::infinity();
  const std::array<float, 3U> nonfinite_bias_storage{
      0, std::numeric_limits<float>::infinity(), 0};
  const auto weight = fixture.weight();
  const auto bias = fixture.bias();
  const auto execution = support::bf16_device_execution();

  // When: support::require_kernel_error exercises the stated case inputs.
  // Then: every malformed output-head request is typed before launch.
  const auto require_refusal = [&](const auto &output_weight,
                                   const auto &output_bias,
                                   kernels::KernelErrorCode code) {
    support::require_kernel_error(
        [&] {
          static_cast<void>(support::device_executor().staged_graph_forward(
              fixture.output_projected_request(output_weight, output_bias),
              execution));
        },
        code);
  };
  require_refusal(support::contiguous(weight_storage, {3U * model_width}), bias,
                  kernels::KernelErrorCode::rank_mismatch);
  require_refusal(support::contiguous(narrow_weight_storage, {3, 1}), bias,
                  kernels::KernelErrorCode::dimension_mismatch);
  require_refusal(weight, support::contiguous(bias_storage, {1, 3}),
                  kernels::KernelErrorCode::rank_mismatch);
  require_refusal(weight, support::contiguous(narrow_bias_storage, {2}),
                  kernels::KernelErrorCode::dimension_mismatch);
  support::require_each_nonfinite_error(
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            fixture.output_projected_request(
                support::contiguous(nonfinite_weight_storage,
                                    {3U, model_width}),
                bias),
            execution));
      },
      [&] {
        static_cast<void>(support::device_executor().staged_graph_forward(
            fixture.output_projected_request(
                weight, support::contiguous(nonfinite_bias_storage, {3})),
            execution));
      });
}

TEST_CASE("Should refuse an output head when its bias addition overflows") {
  // Given: a finite 8-wide graph with normalized element 2/sqrt(3), a finite
  // output projection product, and a largest finite BF16 bias whose final
  // addition overflows.
  const EightWideZeroBlockGraph zero_graph;
  std::array<float, 64U> output_weight_storage{};
  output_weight_storage[0U] = std::bit_cast<float>(0x7EFF'0000U);
  std::array<float, 8U> output_bias_storage{};
  output_bias_storage[0U] = std::bit_cast<float>(0x7F7F'0000U);
  const auto output_weight = support::contiguous(
      output_weight_storage, std::array<std::uint64_t, 2U>{8, 8});
  const auto output_bias = support::contiguous(
      output_bias_storage, std::array<std::uint64_t, 1U>{8});
  const backend::DeviceOutputProjectedResidualGraphForwardRequest request{
      .graph = zero_graph.request_with_final_scale(zero_graph.unit_scale()),
      .output_projection_weight = output_weight,
      .output_projection_bias = output_bias,
  };

  // When: the output-projected forward runs on the device.
  // Then: the distinct output status prevents graph publication.
  graph_support::require_nonfinite_forward(request);
}

TEST_CASE("Should preserve an output head when backward preflight refuses") {
  // Given: one valid biased output-head authority plus invalid route, owner,
  // shape, and finite-domain requests.
  const graph_support::PositiveStrideOutputHeadFixture fixture;
  const std::array<float, 4U> wrong_shape_storage{1, 1, 1, 1};
  const std::array<float, 6U> gradient_storage{0.5F,  -1.5F,  2.0F,
                                               0.25F, -0.75F, 1.25F};
  const std::array<float, 6U> nonfinite_storage{
      0.5F,  -1.5F,  std::numeric_limits<float>::infinity(),
      0.25F, -0.75F, 1.25F};

  // When: each refused input and then the valid gradient reach the backward;
  // a [2,2] gradient is the wrong shape for this [2,3] output head.
  const auto result = graph_support::require_preflight_preserves_cache(
      fixture.output_projected_request(),
      support::contiguous(gradient_storage, {2, 3}),
      {.wrong_shape = support::contiguous(wrong_shape_storage, {2, 2}),
       .nonfinite = support::contiguous(nonfinite_storage, {2, 3})});

  // Then: all preflight failures left authority usable; execution consumed
  // it exactly once.
  CHECK(result.output_projection_bias_gradient.has_value());
}

TEST_CASE("Should consume an output head when backward arithmetic overflows") {
  // Given: a zero-valued complete graph, retained weight two, and a maximum
  // finite terminal gradient whose output-head product overflows on-device.
  const graph_support::ScalarResidualGraphFixture fixture;
  const auto &scalar = fixture.scalar();
  const auto request = fixture.output_head_request(
      fixture.zero_graph(scalar.zero_matrix(), scalar.zero_matrix()),
      scalar.one_scale(), scalar.two_weight(), scalar.zero_vector());

  // When: the forward and then its overflowing backward run on the device.
  // Then: output status refuses publication and authority is stale.
  graph_support::require_overflow_consumes_cache(request,
                                                 scalar.maximum_gradient());
}

} // namespace
