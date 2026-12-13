#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "../residual_block/hip_residual_block_backward_test_support.hpp"
#include "hip_residual_graph_execution_test_support.hpp"
#include "hip_residual_graph_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/tensor.hpp"

using namespace kamerton::hip::backend::graph_execution_test_support;

namespace {

template <typename Gradients>
void require_canonical_complete_gradients(
    const Gradients &actual, const StridedFinalNormalizedGraph &strided,
    const dtypes::TensorView<float> &weight,
    const dtypes::TensorView<float> &bias) {
  require_canonical_prefix_gradients(actual, strided);
  require_canonical_tensor(actual.output_projection_weight_gradient,
                           weight.descriptor().shape());
  require_canonical_tensor(
      require_bias_gradient(actual.output_projection_bias_gradient),
      bias.descriptor().shape());
}

template <typename ForwardResult>
void require_output_head_views(const ForwardResult &actual) {
  require_input_projection_views(actual);
  CHECK(actual.final_normalization_scale_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  CHECK(actual.output_projection_weight_view_class() ==
        contracts::TensorViewClass::transposed_or_permuted_zero_offset);
}

inline void require_matches_contiguous_output_head(
    const backend::DeviceOutputProjectedResidualGraphForwardRequest &request,
    const dtypes::TensorView<float> &result_gradient,
    const backend::DeviceOutputProjectedResidualGraphForwardResult &actual_fwd,
    const backend::DeviceOutputProjectedResidualGraphBackwardResult &actual_bwd,
    std::string_view label, bool expected_bias) {
  const ContiguousOutputProjectedGraphCopy contiguous_graph(request);
  const auto contiguous_gradient =
      support::materialize_contiguous(result_gradient);
  const auto execution = support::bf16_device_execution();
  auto &executor = support::device_executor();
  auto contiguous_fwd =
      executor.staged_graph_forward(contiguous_graph.request(), execution);
  const auto contiguous_bwd = executor.staged_graph_backward(
      contiguous_fwd, contiguous_gradient.view(), execution);
  support::require_bitwise_repeat(actual_fwd.output().values(),
                                  contiguous_fwd.output().values(),
                                  std::string(label) + " forward contiguous");
  require_repeat(actual_bwd, contiguous_bwd,
                 std::string(label) + " backward contiguous", expected_bias);
}

inline void require_matches_contiguous_graph_loss(
    const backend::DeviceGraphLossForwardRequest &request,
    const backend::DeviceGraphLossForwardResult &actual_fwd,
    const backend::DeviceGraphLossBackwardResult &actual_bwd,
    std::string_view label) {
  const ContiguousOutputProjectedGraphCopy contiguous_graph(request.graph);
  const auto execution = support::bf16_device_execution();
  auto &executor = support::device_executor();
  std::visit(
      [&](const auto &target_view) {
        const auto contiguous_target =
            support::materialize_contiguous(target_view);
        auto contiguous_fwd = executor.graph_loss_forward(
            {.graph = contiguous_graph.request(),
             .loss_identity = request.loss_identity,
             .target =
                 backend::DeviceGraphLossTarget(contiguous_target.view())},
            execution);
        const auto contiguous_bwd =
            executor.graph_loss_backward(contiguous_fwd, execution);
        support::require_bitwise_repeat(
            actual_fwd.loss().values(), contiguous_fwd.loss().values(),
            std::string(label) + " loss contiguous");
        require_repeat(actual_bwd, contiguous_bwd,
                       std::string(label) + " backward contiguous");
      },
      request.target);
}

TEST_CASE("Should execute the conditional output head when the full graph "
          "runs forward and backward") {
  // Given: one strided final scale, transposed output weight, and optional
  // strided bias over the existing two-block graph at hipBLASLt-admitted width.
  const float padding = std::numeric_limits<float>::quiet_NaN();
  constexpr std::uint64_t model_width =
      backend::backward_test_support::block_model_width;
  constexpr std::uint64_t output_width = 8U;
  std::array<float, output_width * model_width> weight_storage{};
  weight_storage[0U] = 1.0F;
  weight_storage[2U] = 0.5F;
  weight_storage[4U] = 1.0F;
  weight_storage[5U] = -0.5F;
  weight_storage[output_width + 1U] = 0.75F;
  weight_storage[(2U * output_width) + 6U] = -0.25F;
  std::array<float, 2U * output_width> bias_storage{};
  for (std::uint64_t col = 0U; col < output_width; ++col) {
    bias_storage[2U * col] = padding;
    bias_storage[(2U * col) + 1U] =
        static_cast<float>(static_cast<int>(col % 4U) - 1) * 0.25F;
  }
  constexpr std::uint64_t grad_stride = output_width + 2U;
  std::array<float, 2U * grad_stride> gradient_storage{};
  for (std::uint64_t row = 0U; row < 2U; ++row) {
    gradient_storage[row * grad_stride] = padding;
    gradient_storage[(row * grad_stride) + output_width + 1U] = padding;
    for (std::uint64_t col = 0U; col < output_width; ++col) {
      gradient_storage[(row * grad_stride) + 1U + col] =
          static_cast<float>(static_cast<int>((row + col) % 5U) - 2) * 0.5F;
    }
  }
  const auto weight = backend::backward_test_support::transposed_matrix_view(
      weight_storage, output_width, model_width, output_width, 0U);
  const auto bias = backend::backward_test_support::offset_vector_view(
      bias_storage, output_width, 2U, 1U);
  const auto result_gradient =
      backend::backward_test_support::offset_matrix_view(
          gradient_storage, 2U, output_width, grad_stride, 1U, 1U);
  const StridedFinalNormalizedGraph strided_graph;
  const backend::DeviceFinalNormalizedResidualGraphForwardRequest prefix =
      strided_graph.request();
  const backend::DeviceOutputProjectedResidualGraphForwardRequest biased{
      .graph = prefix,
      .output_projection_weight = weight,
      .output_projection_bias = bias,
  };
  const backend::DeviceOutputProjectedResidualGraphForwardRequest bias_free{
      .graph = prefix,
      .output_projection_weight = weight,
      .output_projection_bias = std::nullopt,
  };
  const auto execution = support::bf16_device_execution();

  // When: both canonical output-head branches forward twice before the
  // output-only checks, leaving all four retained authorities live until
  // backward consumes them afterward.
  auto &executor = support::device_executor();
  auto [first_biased, second_biased] = support::execute_twice(
      [&] { return executor.staged_graph_forward(biased, execution); });
  auto [first_bias_free, second_bias_free] = support::execute_twice(
      [&] { return executor.staged_graph_forward(bias_free, execution); });
  const auto output_only_biased =
      executor.graph_output(biased, std::nullopt, execution);
  const auto output_only_bias_free =
      executor.graph_output(bias_free, std::nullopt, execution);
  support::require_bitwise_repeat(output_only_biased.output.values(),
                                  first_biased.output().values(),
                                  "output-only biased graph");
  support::require_bitwise_repeat(output_only_bias_free.output.values(),
                                  first_bias_free.output().values(),
                                  "output-only bias-free graph");
  if (output_only_biased.loss.has_value() ||
      output_only_bias_free.loss.has_value()) {
    throw std::runtime_error("output-only graph invented a loss");
  }
  const auto first_biased_backward =
      executor.staged_graph_backward(first_biased, result_gradient, execution);
  const auto second_biased_backward =
      executor.staged_graph_backward(second_biased, result_gradient, execution);
  const auto first_bias_free_backward = executor.staged_graph_backward(
      first_bias_free, result_gradient, execution);
  const auto second_bias_free_backward = executor.staged_graph_backward(
      second_bias_free, result_gradient, execution);

  // Then: no reverse intermediate crosses the host, both branches publish
  // finite canonical outputs and gradients, and every publication repeats.
  support::require_finite_and_repeats(first_biased.output().values(),
                                      second_biased.output().values(),
                                      "biased output-head result");
  support::require_finite_and_repeats(first_bias_free.output().values(),
                                      second_bias_free.output().values(),
                                      "bias-free output-head result");
  require_repeat(first_biased_backward, second_biased_backward,
                 "biased output graph");
  require_repeat(first_bias_free_backward, second_bias_free_backward,
                 "bias-free output graph", false);
  require_matches_contiguous_output_head(biased, result_gradient, first_biased,
                                         first_biased_backward,
                                         "biased output graph", true);
  require_matches_contiguous_output_head(
      bias_free, result_gradient, first_bias_free, first_bias_free_backward,
      "bias-free output graph", false);
  const configuration::TensorShape expected_output_shape(
      std::array<std::uint64_t, 2U>{2U, output_width});
  require_canonical_tensor(first_biased.output(), expected_output_shape);
  require_canonical_tensor(first_bias_free.output(), expected_output_shape);
  require_output_head_views(first_biased);
  require_output_bias_view(first_biased, true);
  require_output_bias_view(first_bias_free, false);
  require_output_head_route(first_biased.route(), false);
  require_output_head_route(first_bias_free.route(), false);
  support::require_route_policy(first_biased.route(), false);
  require_canonical_complete_gradients(first_biased_backward, strided_graph,
                                       weight, bias);
  require_output_head_route(first_biased_backward.route, true);
  require_output_head_route(first_bias_free_backward.route, true);
  support::require_route_policy(first_biased_backward.route, false);
}

TEST_CASE("Should execute the selected graph loss when each frozen identity "
          "runs forward and backward") {
  // Given: one biased BF16 device graph with contiguous resident parameters,
  // strided raw input, a strided fp32 matrix target, and a separately strided
  // uint32 class-index target.
  const float padding = std::numeric_limits<float>::quiet_NaN();
  constexpr std::uint64_t model_width =
      backend::backward_test_support::block_model_width;
  std::array<float, 2U * model_width> weight_storage{};
  weight_storage[0U] = 1.0F;
  weight_storage[model_width] = 1.0F;
  const std::array<float, 2U> bias_storage{1, 0};
  const std::array<float, 9U> mse_target_storage{
      padding, 0.5F, padding, -1.0F, padding, padding, 2.0F, padding, 0.25F,
  };
  const std::array<std::uint32_t, 4U> class_storage{99U, 0U, 99U, 1U};
  const auto weight = support::contiguous(weight_storage, {2U, model_width});
  const auto bias = support::contiguous(bias_storage, {2U});
  const auto mse_target = backend::backward_test_support::offset_matrix_view(
      mse_target_storage, 2U, 2U, 5U, 2U, 1U);
  const auto class_index = backend::backward_test_support::offset_vector_view(
      class_storage, 2U, 2U, 1U);
  const StridedFinalNormalizedGraph strided_graph;
  const ContiguousFinalNormalizedGraphCopy contiguous_parameters(
      strided_graph.request());
  auto graph_prefix = contiguous_parameters.request();
  graph_prefix.graph.input = strided_graph.graph().input();
  const backend::DeviceOutputProjectedResidualGraphForwardRequest output{
      .graph = graph_prefix,
      .output_projection_weight = weight,
      .output_projection_bias = bias,
  };
  const backend::DeviceGraphLossForwardRequest mse_request{
      .graph = output,
      .loss_identity = configuration::LossIdentity::mean_squared_error,
      .target = backend::DeviceGraphLossTarget(mse_target),
  };
  const backend::DeviceGraphLossForwardRequest softmax_request{
      .graph = output,
      .loss_identity = configuration::LossIdentity::softmax_cross_entropy,
      .target = backend::DeviceGraphLossTarget(class_index),
  };

  // When: each frozen loss dispatches twice before any backward consumes its
  // retained cache without publishing an intermediate graph tensor.
  const auto execution = support::bf16_device_execution();
  auto &executor = support::device_executor();
  const auto loss_forward_pair = [&](const auto &loss_request) {
    return support::execute_twice(
        [&] { return executor.graph_loss_forward(loss_request, execution); });
  };
  auto [first_mse, second_mse] = loss_forward_pair(mse_request);
  auto [first_softmax, second_softmax] = loss_forward_pair(softmax_request);
  const auto first_mse_backward =
      executor.graph_loss_backward(first_mse, execution);
  const auto second_mse_backward =
      executor.graph_loss_backward(second_mse, execution);
  const auto first_softmax_backward =
      executor.graph_loss_backward(first_softmax, execution);
  const auto second_softmax_backward =
      executor.graph_loss_backward(second_softmax, execution);

  // Then: both directions publish finite outputs, repeat bit-for-bit, retain
  // exact route/layout evidence, and prove gfx1151.
  support::require_finite_and_repeats(
      first_mse.loss().values(), second_mse.loss().values(), "graph MSE loss");
  support::require_finite_and_repeats(first_softmax.loss().values(),
                                      second_softmax.loss().values(),
                                      "graph softmax loss");
  CHECK(first_mse.loss().shape().rank() == 0U);
  CHECK(first_softmax.loss().shape().rank() == 0U);
  CHECK(first_mse.loss().view().descriptor().storage_identity() !=
        mse_target.descriptor().storage_identity());
  CHECK(first_softmax.loss().view().descriptor().storage_identity() !=
        class_index.descriptor().storage_identity());
  CHECK(first_mse.loss_identity() ==
        configuration::LossIdentity::mean_squared_error);
  CHECK(first_softmax.loss_identity() ==
        configuration::LossIdentity::softmax_cross_entropy);
  CHECK(first_mse.input_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  CHECK(first_mse.input_projection_weight_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(first_mse.final_normalization_scale_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(first_mse.output_projection_weight_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  REQUIRE(first_mse.output_projection_bias_view_class().has_value());
  CHECK(first_mse.output_projection_bias_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(first_mse.target_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  CHECK(first_softmax.target_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  support::require_route_evidence(
      first_mse.route(),
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_graph_mean_squared_"
      "error_forward",
      "actual_per_product_vendor_matrix_reduction_ascending_graph_projections_"
      "fixed_binary_tree_256_rms_norm_output_projection_then_full_element_mean_"
      "no_floating_atomics");
  support::require_route_evidence(
      first_softmax.route(),
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_graph_softmax_"
      "cross_entropy_forward",
      "actual_per_product_vendor_matrix_reduction_ascending_graph_projections_"
      "fixed_binary_tree_256_rms_norm_output_projection_then_output_width_max_"
      "exp_probability_and_batch_mean_no_floating_atomics");
  require_repeat(first_mse_backward, second_mse_backward, "graph MSE backward");
  require_repeat(first_softmax_backward, second_softmax_backward,
                 "graph softmax backward");
  require_matches_contiguous_graph_loss(mse_request, first_mse,
                                        first_mse_backward, "graph MSE");
  require_matches_contiguous_graph_loss(
      softmax_request, first_softmax, first_softmax_backward, "graph softmax");
  CHECK(first_mse_backward.loss_identity ==
        configuration::LossIdentity::mean_squared_error);
  CHECK(first_softmax_backward.loss_identity ==
        configuration::LossIdentity::softmax_cross_entropy);
  support::require_route_evidence(
      first_mse_backward.route,
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_graph_mean_squared_"
      "error_backward",
      "actual_per_product_vendor_matrix_reduction_direct_full_element_mean_"
      "loss_then_ascending_output_head_final_rms_block_and_input_projection_"
      "gradients_no_floating_atomics");
  support::require_route_evidence(
      first_softmax_backward.route,
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_graph_softmax_"
      "cross_entropy_backward",
      "actual_per_product_vendor_matrix_reduction_direct_probability_minus_one_"
      "hot_batch_mean_then_ascending_output_head_final_rms_block_and_input_"
      "projection_gradients_no_floating_atomics");
  require_canonical_complete_gradients(first_mse_backward, strided_graph,
                                       weight, bias);
}

} // namespace
