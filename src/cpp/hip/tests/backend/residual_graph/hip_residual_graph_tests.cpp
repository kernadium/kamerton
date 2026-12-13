#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "../residual_block/hip_residual_block_backward_test_support.hpp"
#include "hip_residual_graph_execution_test_support.hpp"
#include "hip_residual_graph_test_support.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

using namespace kamerton::hip::backend::graph_execution_test_support;

namespace {

template <backend::StagedResidualGraphRequest StageRequest>
[[nodiscard]] auto execute_repeated_staged_graph(
    const StageRequest &request,
    const dtypes::TensorView<float> &result_gradient) {
  using ForwardResult =
      typename backend::StagedResidualGraph<StageRequest>::ForwardResult;
  return support::execute_repeated_forward_backward(
      request, result_gradient,
      &backend::HipDeviceExecutor::staged_graph_forward<StageRequest>,
      &backend::HipDeviceExecutor::staged_graph_backward<ForwardResult>);
}

template <backend::StagedResidualGraphRequest StageRequest>
struct StagedGraphComparison final {
  typename backend::StagedResidualGraph<StageRequest>::ForwardResult
      first_forward;
  typename backend::StagedResidualGraph<StageRequest>::ForwardResult
      second_forward;
  typename backend::StagedResidualGraph<StageRequest>::BackwardResult
      first_backward;
  typename backend::StagedResidualGraph<StageRequest>::BackwardResult
      second_backward;
  typename backend::StagedResidualGraph<StageRequest>::ForwardResult
      contiguous_forward;
  typename backend::StagedResidualGraph<StageRequest>::BackwardResult
      contiguous_backward;
};

template <backend::StagedResidualGraphRequest StageRequest>
[[nodiscard]] StagedGraphComparison<StageRequest>
execute_strided_and_contiguous_graph(
    const StageRequest &strided_request, const StageRequest &contiguous_request,
    const dtypes::TensorView<float> &strided_gradient) {
  const auto contiguous_gradient =
      support::materialize_contiguous(strided_gradient);
  auto [first_forward, second_forward, first_backward, second_backward] =
      execute_repeated_staged_graph(strided_request, strided_gradient);
  const auto execution = support::bf16_device_execution();
  auto &executor = support::device_executor();
  auto contiguous_forward =
      executor.staged_graph_forward(contiguous_request, execution);
  auto contiguous_backward = executor.staged_graph_backward(
      contiguous_forward, contiguous_gradient.view(), execution);
  return {
      .first_forward = std::move(first_forward),
      .second_forward = std::move(second_forward),
      .first_backward = std::move(first_backward),
      .second_backward = std::move(second_backward),
      .contiguous_forward = std::move(contiguous_forward),
      .contiguous_backward = std::move(contiguous_backward),
  };
}

void require_stage_values_match(std::span<const float> first,
                                std::span<const float> second,
                                std::span<const float> contiguous,
                                std::string_view label) {
  support::require_finite_and_repeats(first, second, label);
  support::require_bitwise_repeat(
      first, contiguous, std::string(label) + " strided vs contiguous");
}

template <backend::StagedResidualGraphRequest StageRequest,
          typename OutputAccessor>
[[nodiscard]] StagedGraphComparison<StageRequest> execute_and_verify_output(
    const StageRequest &strided_request, const StageRequest &contiguous_request,
    const dtypes::TensorView<float> &strided_gradient,
    OutputAccessor output_accessor, std::string_view output_label) {
  auto run = execute_strided_and_contiguous_graph(
      strided_request, contiguous_request, strided_gradient);
  require_stage_values_match(
      output_accessor(run.first_forward), output_accessor(run.second_forward),
      output_accessor(run.contiguous_forward), output_label);
  return run;
}

template <typename ContiguousCopy, typename Graph>
[[nodiscard]] auto execute_stream_graph(const Graph &graph,
                                        std::string_view output_label) {
  const ContiguousCopy contiguous_graph(graph.request());
  return execute_and_verify_output(
      graph.request(), contiguous_graph.request(), graph.result_gradient(),
      [](const auto &forward) {
        return forward.next_residual_stream().values();
      },
      output_label);
}

TEST_CASE("Should execute a device-resident residual graph when two "
          "positive-stride blocks run") {
  // Given: two independently-owned strided blocks and a strided upstream view,
  // paired with contiguous copies of their exact logical inputs.
  const graph_support::PositiveStrideGraph graph;

  // When: strided reverse traversals run twice alongside a contiguous-copy
  // GPU run on gfx1151.
  const auto run = execute_stream_graph<ContiguousResidualGraphCopy>(
      graph, "two-block residual-graph output");
  // Then: the graph result and all nine gradients match bitwise and repeat.
  require_stage_values_match(
      run.first_backward.residual_stream_gradient.values(),
      run.second_backward.residual_stream_gradient.values(),
      run.contiguous_backward.residual_stream_gradient.values(),
      "two-block initial residual-stream gradient");
  REQUIRE(run.first_backward.blocks.size() == 2U);
  REQUIRE(run.second_backward.blocks.size() == 2U);
  REQUIRE(run.contiguous_backward.blocks.size() == 2U);
  for (std::size_t index = 0U; index < 2U; ++index) {
    const std::string role = index == 0U ? "first block" : "second block";
    require_repeat(run.first_backward.blocks[index],
                   run.second_backward.blocks[index], role);
    require_repeat(run.first_backward.blocks[index],
                   run.contiguous_backward.blocks[index],
                   role + " strided vs contiguous");
  }
  support::require_route_evidence(
      run.first_forward.route(),
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_residual_graph_"
      "forward",
      "actual_per_product_vendor_matrix_reduction_fixed_binary_tree_256_rms_"
      "norm_and_ascending_projection_no_floating_atomics");
  CHECK(run.first_backward.route.numeric_route ==
        "vendor_bf16_fp32_accumulation_native_fp32_statistics_residual_graph_"
        "backward");
  CHECK(run.first_backward.route.reduction_route ==
        "actual_per_product_vendor_matrix_reduction_fixed_binary_tree_256_rms_"
        "projection_and_fixed_split_256_rms_scale_gradient_no_floating_"
        "atomics");
  CHECK(run.first_backward.route.runtime_architecture.starts_with("gfx1151"));
  CHECK(run.first_backward.route.layout_materialization_count == 0U);
}

TEST_CASE("Should retain input projection on device when a residual graph "
          "traverses forward and backward") {
  // Given: a strided raw input and transposed [model,input] weight whose
  // projection is the two-block fixture's initial residual stream, paired with
  // contiguous copies of their logical inputs.
  const graph_support::InputProjectedPositiveStrideGraph graph;

  // When: strided projection and both block directions run twice alongside a
  // contiguous-copy GPU run on gfx1151.
  const auto run = execute_stream_graph<ContiguousInputProjectedGraphCopy>(
      graph, "input-projected residual-graph output");
  // Then: only final values cross the host and every gradient matches bitwise.
  require_prefix_gradients_repeat(run.first_backward, run.second_backward,
                                  "input-projected");
  require_prefix_gradients_repeat(run.first_backward, run.contiguous_backward,
                                  "input-projected strided vs contiguous");
  require_canonical_tensor(run.first_backward.input_gradient,
                           graph.input().descriptor().shape());
  require_canonical_tensor(run.first_backward.input_projection_weight_gradient,
                           graph.weight().descriptor().shape());
  require_input_projection_views(run.first_forward);
  support::require_route_evidence(
      run.first_forward.route(),
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_input_projected_"
      "residual_graph_forward",
      "actual_per_product_vendor_matrix_reduction_ascending_input_projection_"
      "then_fixed_binary_tree_256_rms_norm_and_ascending_block_projection_no_"
      "floating_atomics");
  support::require_route_evidence(
      run.first_backward.route,
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_input_projected_"
      "residual_graph_backward",
      "actual_per_product_vendor_matrix_reduction_ascending_block_then_input_"
      "projection_gradients_no_floating_atomics");
}

TEST_CASE("Should retain final RMSNorm on device when an input-projected graph "
          "executes forward and backward") {
  // Given: the strided two-block composite plus strided final scale and
  // terminal gradient views, paired with contiguous copies of every operand.
  const float padding = std::numeric_limits<float>::quiet_NaN();
  constexpr std::uint64_t rows =
      backend::backward_test_support::block_batch_rows;
  constexpr std::uint64_t width =
      backend::backward_test_support::block_model_width;
  std::array<float, rows *(width + 2U)> gradient_storage{};
  for (std::uint64_t row = 0U; row < rows; ++row) {
    gradient_storage[row * (width + 2U)] = padding;
    gradient_storage[(row * (width + 2U)) + width + 1U] = padding;
    for (std::uint64_t col = 0U; col < width; ++col) {
      gradient_storage[(row * (width + 2U)) + 1U + col] =
          static_cast<float>(static_cast<int>((row * 3U + col) % 5U) - 2) *
          0.25F;
    }
  }
  const auto result_gradient =
      backend::backward_test_support::offset_matrix_view(
          gradient_storage, rows, width, width + 2U, 1U, 1U);
  const StridedFinalNormalizedGraph strided_graph;
  const ContiguousFinalNormalizedGraphCopy contiguous_graph(
      strided_graph.request());

  // When: the strided prefix and final normalization run twice alongside a
  // contiguous-copy GPU run on gfx1151.
  const auto run = execute_and_verify_output(
      strided_graph.request(), contiguous_graph.request(), result_gradient,
      [](const auto &f) { return f.normalized().values(); },
      "final-normalized residual-graph output");
  // Then: final outputs and gradients match the contiguous copy bitwise.
  require_stage_values_match(
      run.first_backward.final_normalization_scale_gradient.values(),
      run.second_backward.final_normalization_scale_gradient.values(),
      run.contiguous_backward.final_normalization_scale_gradient.values(),
      "final-normalization scale gradient");
  require_prefix_gradients_repeat(run.first_backward, run.second_backward,
                                  "final-normalized");
  require_prefix_gradients_repeat(run.first_backward, run.contiguous_backward,
                                  "final-normalized strided vs contiguous");
  require_canonical_tensor(
      run.first_forward.normalized(),
      configuration::TensorShape(std::array<std::uint64_t, 2U>{rows, width}));
  require_input_projection_views(run.first_forward);
  CHECK(run.first_forward.final_normalization_scale_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  support::require_route_evidence(
      run.first_forward.route(),
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_final_normalized_"
      "residual_graph_forward",
      "actual_per_product_vendor_matrix_reduction_ascending_input_and_block_"
      "projections_then_fixed_binary_tree_256_final_rms_norm_no_floating_"
      "atomics");
  require_canonical_prefix_gradients(run.first_backward, strided_graph);
  support::require_route_evidence(
      run.first_backward.route,
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_final_normalized_"
      "residual_graph_backward",
      "actual_per_product_vendor_matrix_reduction_ascending_final_rms_block_"
      "and_input_projection_gradients_no_floating_atomics");
}

} // namespace
