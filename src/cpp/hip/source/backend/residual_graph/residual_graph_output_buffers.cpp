#include "residual_graph_forward_internal.hpp"
#include "residual_graph_inference.hpp"

namespace kamerton::hip::backend::detail::inline graph_forward_internal {

void release_output_only_staging(PreparedOutputProjectedResidualGraph &graph) {
  const auto release = [](std::vector<float> &values) {
    std::vector<float>{}.swap(values);
  };
  auto &projection = graph.graph.graph.projection;
  release(projection.input);
  release(projection.weight);
  for (auto &block : graph.graph.graph.graph.parameters) {
    release(block.normalization_scale);
    release(block.up_projection_weight);
    release(block.gate_projection_weight);
    release(block.down_projection_weight);
  }
  release(graph.graph.final_normalization.scale);
  release(graph.output_projection.weight);
  if (graph.output_projection.bias.has_value()) {
    release(*graph.output_projection.bias);
  }
}

OutputOnlyBlockBuffers::OutputOnlyBlockBuffers(
    const ResidualBlockDimensions &dimensions, ComputeStorage storage)
    : normalized(native_element_count(dimensions.residual_shape,
                                      "forward normalization"),
                 storage),
      up(native_element_count(dimensions.intermediate_shape,
                              "forward up projection"),
         storage),
      gate(native_element_count(dimensions.intermediate_shape,
                                "forward gate projection"),
           storage),
      activation(
          native_element_count(dimensions.intermediate_shape, "forward SwiGLU"),
          storage),
      next(native_element_count(dimensions.residual_shape, "forward residual"),
           storage) {}

void project_output_only_into(DeviceMatrixView input, DeviceMatrixView weight,
                              ProjectionDimensions dimensions,
                              DeviceComputeBuffer &output,
                              const OutputOnlyContext &work) {
  const auto elements =
      kernels::detail::matrix_shape(dimensions.rows, dimensions.output_width)
          .checked_element_count();
  if (output.size() != elements ||
      output.storage() !=
          dimensions.storage.value_or(work.device->compute_storage())) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "output-only projection scratch differs");
  }
  launch_device_matrix_multiplication(
      input, transpose_device_matrix_view(weight), output.data(),
      dimensions.rows, dimensions.output_width, dimensions.input_width,
      work.status, *work.device);
  DeviceContext::require_successful_launch("output-only projection launch");
  if (work.launched_projections != nullptr) {
    ++*work.launched_projections;
  }
}

void normalize_output_only_into(DeviceMatrixView residual,
                                DeviceVectorView scale,
                                const ResidualBlockDimensions &dimensions,
                                DeviceComputeBuffer &normalized,
                                const OutputOnlyContext &work) {
  if (normalized.size() != dimensions.residual_shape.checked_element_count() ||
      normalized.storage() != work.device->compute_storage()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "output-only normalization scratch differs");
  }
  // Output-only RMSNorm never stores statistics for backward.
  launch_device_rms_norm_forward(
      {
          .residual = residual,
          .scale = scale,
          .normalized = normalized.data(),
          .mean_square = nullptr,
          .inverse_root_mean_square = nullptr,
      },
      {
          .rows = dimensions.rows,
          .width = dimensions.model_width,
          .epsilon = work.epsilon,
      },
      work.status, work.device->stream());
  DeviceContext::require_successful_launch("output-only RMSNorm launch");
}

void block_output_only_into(DeviceMatrixView residual,
                            const DeviceResidualBlockParameterViews &parameters,
                            const ResidualBlockDimensions &dimensions,
                            OutputOnlyBlockBuffers &buffers,
                            const OutputOnlyContext &work) {
  normalize_output_only_into(residual, parameters.normalization_scale,
                             dimensions, buffers.normalized, work);
  const auto normalized =
      contiguous_matrix(buffers.normalized, dimensions.model_width);
  const ProjectionDimensions expansion{
      .rows = dimensions.rows,
      .input_width = dimensions.model_width,
      .output_width = dimensions.intermediate_width,
  };
  project_output_only_into(normalized, parameters.up_projection_weight,
                           expansion, buffers.up, work);
  project_output_only_into(normalized, parameters.gate_projection_weight,
                           expansion, buffers.gate, work);
  launch_device_swiglu_forward(buffers.up.data(), buffers.gate.data(),
                               buffers.activation.data(), dimensions.rows,
                               dimensions.intermediate_width, work.status,
                               work.device->stream());
  DeviceContext::require_successful_launch(
      "output-only compound SwiGLU launch");
  work.device->synchronize();
  project_output_only_into(
      contiguous_matrix(buffers.activation, dimensions.intermediate_width),
      parameters.down_projection_weight,
      {
          .rows = dimensions.rows,
          .input_width = dimensions.intermediate_width,
          .output_width = dimensions.model_width,
      },
      buffers.next, work);
  launch_device_residual_forward(residual.values, residual.offset,
                                 residual.row_stride, residual.column_stride,
                                 buffers.next.data(), buffers.next.data(),
                                 dimensions.rows, dimensions.model_width,
                                 work.status, work.device->stream());
  DeviceContext::require_successful_launch("output-only residual launch");
  work.device->synchronize();
}

void output_head_only_into(const DeviceComputeBuffer &normalized,
                           DeviceMatrixView weight,
                           const std::optional<DeviceVectorView> &bias,
                           ProjectionDimensions dimensions,
                           DeviceComputeBuffer &projected,
                           DeviceComputeBuffer *biased,
                           const OutputOnlyContext &work) {
  if (bias.has_value() != (biased != nullptr)) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "output-only bias scratch differs");
  }
  dimensions.storage = bias.has_value() ? ComputeStorage::binary32
                                        : work.device->compute_storage();
  project_output_only_into(
      contiguous_matrix(normalized, dimensions.input_width), weight, dimensions,
      projected, work);
  if (bias.has_value()) {
    launch_device_dense_bias_forward(projected.data(), *bias, biased->data(),
                                     dimensions.rows, dimensions.output_width,
                                     work.status, work.device->stream());
    DeviceContext::require_successful_launch("output-only affine bias launch");
    work.device->synchronize();
  }
  work.device->synchronize();
}

} // namespace kamerton::hip::backend::detail::inline graph_forward_internal

namespace kamerton::hip::backend::detail {

void require_inference_projection_count(std::uint64_t launched,
                                        std::uint64_t blocks) {
  if (launched != 2U + (3U * blocks)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::runtime_failure,
        "resident inference did not execute every graph projection");
  }
}

} // namespace kamerton::hip::backend::detail
