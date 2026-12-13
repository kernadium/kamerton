#include "residual_graph_forward_internal.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hip::backend::detail {
namespace {

void require_weight_shape(const dtypes::TensorView<float> &weight,
                          std::uint64_t output_width, std::uint64_t input_width,
                          std::string_view role) {
  kernels::detail::require_rank(weight.descriptor(), 2U, role);
  const auto &shape = weight.descriptor().shape();
  if (shape.dimension(0U) != output_width ||
      shape.dimension(1U) != input_width) {
    throw kernels::KernelError(kernels::KernelErrorCode::dimension_mismatch,
                               std::string(role) + " dimensions differ");
  }
}

[[nodiscard]] ResidualBlockDimensions
validate_block(const DeviceResidualBlockParameters &parameters,
               const ::kamerton::configuration::TensorShape &residual_shape) {
  const std::uint64_t rows = residual_shape.dimension(0U);
  const std::uint64_t model_width = residual_shape.dimension(1U);
  kernels::detail::require_rank(parameters.normalization_scale.descriptor(), 1U,
                                "block normalization scale");
  if (parameters.normalization_scale.descriptor().shape().dimension(0U) !=
      model_width) {
    throw kernels::KernelError(kernels::KernelErrorCode::dimension_mismatch,
                               "block normalization scale width differs");
  }
  kernels::detail::require_rank(parameters.up_projection_weight.descriptor(),
                                2U, "block up-projection weight");
  const std::uint64_t intermediate_width =
      parameters.up_projection_weight.descriptor().shape().dimension(0U);
  require_weight_shape(parameters.up_projection_weight, intermediate_width,
                       model_width, "block up-projection weight");
  require_weight_shape(parameters.gate_projection_weight, intermediate_width,
                       model_width, "block gate-projection weight");
  require_weight_shape(parameters.down_projection_weight, model_width,
                       intermediate_width, "block down-projection weight");
  return {
      .rows = checked_grid_dimension(rows, "block row count"),
      .model_width = checked_grid_dimension(model_width, "block model width"),
      .intermediate_width = checked_grid_dimension(intermediate_width,
                                                   "block intermediate width"),
      .residual_shape = residual_shape,
      .intermediate_shape =
          kernels::detail::matrix_shape(rows, intermediate_width),
  };
}

[[nodiscard]] StagedResidualBlockParameters
stage_parameters(const DeviceResidualBlockParameters &parameters) {
  return {
      .normalization_scale =
          stage_physical_storage(parameters.normalization_scale),
      .up_projection_weight =
          stage_physical_storage(parameters.up_projection_weight),
      .gate_projection_weight =
          stage_physical_storage(parameters.gate_projection_weight),
      .down_projection_weight =
          stage_physical_storage(parameters.down_projection_weight),
      .normalization_scale_descriptor =
          parameters.normalization_scale.descriptor(),
      .up_weight_descriptor = parameters.up_projection_weight.descriptor(),
      .gate_weight_descriptor = parameters.gate_projection_weight.descriptor(),
      .down_weight_descriptor = parameters.down_projection_weight.descriptor(),
  };
}

[[nodiscard]] PreparedResidualGraphBlocks
prepare_blocks(std::span<const DeviceResidualBlockParameters> blocks,
               const ::kamerton::configuration::TensorShape &residual_shape,
               double rms_epsilon) {
  if (blocks.empty()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "residual graph requires at least one block");
  }
  const float compute_epsilon = require_compute_epsilon(rms_epsilon);
  std::vector<ResidualBlockDimensions> dimensions;
  dimensions.reserve(blocks.size());
  for (const DeviceResidualBlockParameters &parameters : blocks) {
    dimensions.push_back(validate_block(parameters, residual_shape));
  }

  std::vector<StagedResidualBlockParameters> staged_parameters;
  staged_parameters.reserve(blocks.size());
  for (const DeviceResidualBlockParameters &parameters : blocks) {
    staged_parameters.push_back(stage_parameters(parameters));
  }
  return {
      .parameters = std::move(staged_parameters),
      .dimensions = std::move(dimensions),
      .compute_epsilon = compute_epsilon,
  };
}

} // namespace

inline namespace graph_forward_internal {

[[nodiscard]] PreparedResidualGraph
prepare_graph(const DeviceResidualGraphForwardRequest &request) {
  kernels::detail::require_rank(request.residual_stream.descriptor(), 2U,
                                "graph residual stream");
  const auto &residual_shape = request.residual_stream.descriptor().shape();
  PreparedResidualGraphBlocks graph =
      prepare_blocks(request.blocks, residual_shape, request.rms_epsilon);
  return {
      .inputs =
          StagedResidualGraphInputs{
              .residual_stream =
                  stage_physical_storage(request.residual_stream),
              .residual_descriptor = request.residual_stream.descriptor(),
              .block_parameters = std::move(graph.parameters),
          },
      .dimensions = std::move(graph.dimensions),
      .compute_epsilon = graph.compute_epsilon,
  };
}

[[nodiscard]] PreparedInputProjectedResidualGraph prepare_input_projected_graph(
    const DeviceInputProjectedResidualGraphForwardRequest &request) {
  kernels::detail::require_rank(request.input.descriptor(), 2U,
                                "input-projected graph input");
  kernels::detail::require_rank(request.input_projection_weight.descriptor(),
                                2U, "input-projection weight");
  const auto &input_shape = request.input.descriptor().shape();
  const auto &weight_shape =
      request.input_projection_weight.descriptor().shape();
  const std::uint64_t rows = input_shape.dimension(0U);
  const std::uint64_t input_width = input_shape.dimension(1U);
  const std::uint64_t model_width = weight_shape.dimension(0U);
  if (input_width != weight_shape.dimension(1U)) {
    throw kernels::KernelError(
        kernels::KernelErrorCode::dimension_mismatch,
        "graph input and [model,input] projection weight dimensions differ");
  }
  const ::kamerton::configuration::TensorShape projected_residual_shape =
      kernels::detail::matrix_shape(rows, model_width);
  const std::uint32_t grid_rows =
      checked_grid_dimension(rows, "input-projected graph row count");
  const std::uint32_t grid_model_width =
      checked_grid_dimension(model_width, "input-projected graph model width");
  const std::uint32_t grid_input_width =
      checked_grid_dimension(input_width, "input-projected graph input width");
  PreparedResidualGraphBlocks graph = prepare_blocks(
      request.blocks, projected_residual_shape, request.rms_epsilon);
  return {
      .projection =
          StagedInputProjectionInputs{
              .input = stage_physical_storage(request.input),
              .weight = stage_physical_storage(request.input_projection_weight),
              .input_descriptor = request.input.descriptor(),
              .weight_descriptor = request.input_projection_weight.descriptor(),
              .projected_residual_shape = projected_residual_shape,
              .rows = grid_rows,
              .input_width = grid_input_width,
              .model_width = grid_model_width,
          },
      .graph = std::move(graph),
  };
}

[[nodiscard]] PreparedFinalNormalizedResidualGraph
prepare_final_normalized_graph(
    const DeviceFinalNormalizedResidualGraphForwardRequest &request) {
  PreparedInputProjectedResidualGraph graph =
      prepare_input_projected_graph(request.graph);
  kernels::detail::require_rank(request.final_normalization_scale.descriptor(),
                                1U, "final normalization scale");
  if (request.final_normalization_scale.descriptor().shape().dimension(0U) !=
      graph.projection.model_width) {
    throw kernels::KernelError(kernels::KernelErrorCode::dimension_mismatch,
                               "final normalization scale width differs");
  }
  return {
      .graph = std::move(graph),
      .final_normalization =
          StagedFinalNormalizationInput{
              .scale =
                  stage_physical_storage(request.final_normalization_scale),
              .descriptor = request.final_normalization_scale.descriptor(),
          },
  };
}

[[nodiscard]] PreparedOutputProjectedResidualGraph
prepare_output_projected_graph(
    const DeviceOutputProjectedResidualGraphForwardRequest &request) {
  PreparedFinalNormalizedResidualGraph graph =
      prepare_final_normalized_graph(request.graph);
  kernels::detail::require_rank(request.output_projection_weight.descriptor(),
                                2U, "output-projection weight");
  const auto &weight_shape =
      request.output_projection_weight.descriptor().shape();
  const std::uint64_t output_width = weight_shape.dimension(0U);
  if (weight_shape.dimension(1U) != graph.graph.projection.model_width) {
    throw kernels::KernelError(
        kernels::KernelErrorCode::dimension_mismatch,
        "output-projection [output,model] weight dimensions differ");
  }
  const std::uint32_t grid_output_width =
      checked_grid_dimension(output_width, "graph output width");
  std::optional<contracts::TensorViewDescriptor> bias_descriptor;
  if (request.output_projection_bias.has_value()) {
    const dtypes::TensorView<float> &output_bias =
        request.output_projection_bias.value();
    kernels::detail::require_rank(output_bias.descriptor(), 1U,
                                  "output-projection bias");
    if (output_bias.descriptor().shape().dimension(0U) != output_width) {
      throw kernels::KernelError(kernels::KernelErrorCode::dimension_mismatch,
                                 "output-projection bias width differs");
    }
    bias_descriptor.emplace(output_bias.descriptor());
  }
  std::vector<float> weight =
      stage_physical_storage(request.output_projection_weight);
  std::optional<std::vector<float>> bias;
  if (request.output_projection_bias.has_value()) {
    bias.emplace(
        stage_physical_storage(request.output_projection_bias.value()));
  }
  const std::uint32_t rows = graph.graph.projection.rows;
  const std::uint32_t model_width = graph.graph.projection.model_width;
  return {
      .graph = std::move(graph),
      .output_projection =
          StagedOutputProjectionInputs{
              .weight = std::move(weight),
              .bias = std::move(bias),
              .weight_descriptor =
                  request.output_projection_weight.descriptor(),
              .bias_descriptor = bias_descriptor,
              .rows = rows,
              .model_width = model_width,
              .output_width = grid_output_width,
          },
  };
}

void require_graph_loss_target_kind_and_rank(
    const DeviceGraphLossForwardRequest &request) {
  static_cast<void>(configuration::identifier(request.loss_identity));
  if (request.loss_identity ==
      configuration::LossIdentity::mean_squared_error) {
    if (!std::holds_alternative<dtypes::TensorView<float>>(request.target)) {
      throw kernels::KernelError(
          kernels::KernelErrorCode::unsupported_source_dtype,
          "graph MSE target must use fp32 storage");
    }
    kernels::detail::require_rank(
        std::get<dtypes::TensorView<float>>(request.target).descriptor(), 2U,
        "graph MSE target");
    return;
  }
  if (!std::holds_alternative<dtypes::TensorView<std::uint32_t>>(
          request.target)) {
    throw kernels::KernelError(
        kernels::KernelErrorCode::unsupported_source_dtype,
        "graph softmax-cross-entropy target must use uint32 storage");
  }
  kernels::detail::require_rank(
      std::get<dtypes::TensorView<std::uint32_t>>(request.target).descriptor(),
      1U, "graph softmax-cross-entropy target");
}

} // namespace graph_forward_internal

inline namespace graph_forward_internal {

[[nodiscard]] PreparedGraphLoss
prepare_graph_loss(const DeviceGraphLossForwardRequest &request) {
  PreparedOutputProjectedResidualGraph graph =
      prepare_output_projected_graph(request.graph);
  const ::kamerton::configuration::TensorShape output_shape =
      kernels::detail::matrix_shape(graph.output_projection.rows,
                                    graph.output_projection.output_width);
  if (request.loss_identity ==
      configuration::LossIdentity::mean_squared_error) {
    const dtypes::TensorView<float> &target =
        std::get<dtypes::TensorView<float>>(request.target);
    if (!kernels::detail::same_shape(output_shape,
                                     target.descriptor().shape())) {
      throw kernels::KernelError(
          kernels::KernelErrorCode::shape_mismatch,
          "graph MSE target shape differs from graph output");
    }
    return {
        .graph = std::move(graph),
        .target =
            StagedMeanSquaredErrorGraphTarget{
                .values = stage_physical_storage(target),
                .descriptor = target.descriptor(),
            },
    };
  }
  const dtypes::TensorView<std::uint32_t> &target =
      std::get<dtypes::TensorView<std::uint32_t>>(request.target);
  if (target.descriptor().shape().dimension(0U) !=
      graph.output_projection.rows) {
    throw kernels::KernelError(
        kernels::KernelErrorCode::dimension_mismatch,
        "graph class-index length differs from graph batch size");
  }
  validate_class_indices(target, graph.output_projection.output_width,
                         "graph class index must be less than output width");
  return {
      .graph = std::move(graph),
      .target =
          StagedSoftmaxCrossEntropyGraphTarget{
              .values = stage_physical_storage(target),
              .descriptor = target.descriptor(),
          },
  };
}

} // namespace graph_forward_internal

} // namespace kamerton::hip::backend::detail
