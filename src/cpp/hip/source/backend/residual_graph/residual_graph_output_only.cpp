#include "residual_graph_forward_internal.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace kamerton::hip::backend::detail {
inline namespace graph_forward_internal {

[[nodiscard]] DeviceTensorView
contiguous_matrix_tensor_view(DeviceComputeReadPointer values,
                              MatrixDimensions dimensions) noexcept {
  DeviceTensorView result{
      .values = values,
      .offset = 0U,
      .dimensions = {},
      .strides = {},
      .rank = 2U,
  };
  result.dimensions[0U] = dimensions.rows;
  result.dimensions[1U] = dimensions.columns;
  result.strides[0U] = dimensions.columns;
  result.strides[1U] = 1U;
  return result;
}

} // namespace graph_forward_internal

inline namespace graph_forward_internal {

[[nodiscard]] DeviceMatrixView
contiguous_matrix(const DeviceComputeBuffer &values, std::uint32_t width) {
  return contiguous_device_matrix_view(values.data(), width);
}

[[nodiscard]] DeviceComputeBuffer
project_output_only(DeviceMatrixView input, DeviceMatrixView weight,
                    ProjectionDimensions dimensions,
                    const OutputOnlyContext &work) {
  DeviceComputeBuffer output(
      native_extent(kernels::detail::matrix_shape(dimensions.rows,
                                                  dimensions.output_width)
                        .checked_element_count(),
                    "output-only projection"),
      dimensions.storage.value_or(work.device->compute_storage()));
  project_output_only_into(input, weight, dimensions, output, work);
  return output;
}

[[nodiscard]] DeviceComputeBuffer
normalize_output_only(DeviceMatrixView residual, DeviceVectorView scale,
                      const ResidualBlockDimensions &dimensions,
                      const OutputOnlyContext &work) {
  DeviceComputeBuffer normalized(
      native_extent(dimensions.residual_shape.checked_element_count(),
                    "output-only normalization"),
      work.device->compute_storage());
  normalize_output_only_into(residual, scale, dimensions, normalized, work);
  return normalized;
}

[[nodiscard]] DeviceComputeBuffer
block_output_only(DeviceMatrixView residual,
                  const DeviceResidualBlockParameterViews &parameters,
                  const ResidualBlockDimensions &dimensions,
                  const OutputOnlyContext &work) {
  OutputOnlyBlockBuffers buffers(dimensions, work.device->compute_storage());
  block_output_only_into(residual, parameters, dimensions, buffers, work);
  return std::move(buffers.next);
}

} // namespace graph_forward_internal

namespace {

[[nodiscard]] DeviceComputeBuffer block_output_only(
    DeviceMatrixView residual, const StagedResidualBlockParameters &staged,
    const ResidualBlockDimensions &dimensions, const OutputOnlyContext &work) {
  DeviceResidualBlockParameterStorage storage(staged, *work.device);
  storage.upload(staged, *work.device);
  return graph_forward_internal::block_output_only(residual, storage.views(),
                                                   dimensions, work);
}

[[nodiscard]] DeviceComputeBuffer
graph_output_only(const PreparedOutputProjectedResidualGraph &prepared,
                  const OutputOnlyContext &work) {
  const auto &projection = prepared.graph.graph.projection;
  auto residual = [&] {
    DeviceComputeBuffer input(projection.input.size(),
                              work.device->compute_storage());
    DeviceComputeBuffer weight(projection.weight.size(),
                               work.device->compute_storage());
    input.upload(projection.input, work.device->stream());
    weight.upload(projection.weight, work.device->stream());
    auto result = project_output_only(
        project_device_matrix_view(input.data(), projection.input_descriptor),
        project_device_matrix_view(weight.data(), projection.weight_descriptor),
        {
            .rows = projection.rows,
            .input_width = projection.input_width,
            .output_width = projection.model_width,
        },
        work);
    work.device->synchronize();
    return result;
  }();
  const auto &blocks = prepared.graph.graph.graph;
  for (std::size_t index = 0U; index < blocks.dimensions.size(); ++index) {
    residual = block_output_only(
        contiguous_matrix(residual, projection.model_width),
        blocks.parameters[index], blocks.dimensions[index], work);
  }
  const auto &final = prepared.graph.final_normalization;
  DeviceComputeBuffer scale(final.scale.size(), work.device->compute_storage());
  scale.upload(final.scale, work.device->stream());
  const auto normalized = normalize_output_only(
      contiguous_matrix(residual, projection.model_width),
      make_device_vector_view(scale.data(), final.descriptor),
      blocks.dimensions.front(), work);
  const auto &head = prepared.output_projection;
  DeviceComputeBuffer weight(head.weight.size(),
                             work.device->compute_storage());
  weight.upload(head.weight, work.device->stream());
  std::optional<DeviceComputeBuffer> bias;
  std::optional<DeviceVectorView> bias_view;
  if (head.bias.has_value() && head.bias_descriptor.has_value()) {
    bias.emplace(head.bias->size(), work.device->compute_storage());
    bias->upload(*head.bias, work.device->stream());
    bias_view.emplace(
        make_device_vector_view(bias->data(), *head.bias_descriptor));
  }
  return output_head_only(
      normalized,
      project_device_matrix_view(weight.data(), head.weight_descriptor),
      bias_view,
      {
          .rows = head.rows,
          .input_width = head.model_width,
          .output_width = head.output_width,
      },
      work);
}

[[nodiscard]] dtypes::OwnedTensor<float> loss_output_only(
    const DeviceComputeBuffer &output, const StagedGraphLossTarget &target,
    const StagedOutputProjectionInputs &head, const OutputOnlyContext &work) {
  DeviceBuffer<float> loss(1U);
  std::visit(
      [&](const auto &source) {
        using Element =
            std::remove_cvref_t<decltype(source.values)>::value_type;
        auto values = [&] {
          if constexpr (std::is_same_v<Element, float>) {
            return DeviceComputeBuffer(source.values.size(),
                                       work.device->compute_storage());
          } else {
            return DeviceBuffer<Element>(source.values.size());
          }
        }();
        values.upload(source.values, work.device->stream());
        if constexpr (std::is_same_v<Element, float>) {
          launch_device_mean_squared_error_forward(
              contiguous_matrix_tensor_view(
                  output.data(),
                  {.rows = head.rows, .columns = head.output_width}),
              make_device_tensor_view(values.data(), source.descriptor),
              output.size(), loss.data(), work.status, work.device->stream());
          detail::DeviceContext::require_successful_launch(
              "output-only MSE launch");
          work.device->synchronize();
        } else {
          launch_device_softmax_cross_entropy_forward(
              contiguous_matrix(output, head.output_width),
              make_device_uint32_vector_view(values.data(), source.descriptor),
              nullptr, loss.data(), head.rows, head.output_width, work.status,
              work.device->stream());
          detail::DeviceContext::require_successful_launch(
              "output-only cross-entropy launch");
          work.device->synchronize();
        }
      },
      target);
  std::vector<float> host_loss(1U);
  loss.download(host_loss, work.device->stream());
  work.device->synchronize();
  return dtypes::OwnedTensor<float>(
      std::move(host_loss),
      ::kamerton::configuration::TensorShape(std::array<std::uint64_t, 0U>{}));
}

} // namespace

inline namespace graph_forward_internal {

DeviceComputeBuffer
output_head_only(const DeviceComputeBuffer &normalized, DeviceMatrixView weight,
                 const std::optional<DeviceVectorView> &bias,
                 ProjectionDimensions dimensions,
                 const OutputOnlyContext &work) {
  const auto count = native_extent(
      kernels::detail::matrix_shape(dimensions.rows, dimensions.output_width)
          .checked_element_count(),
      "output-only head");
  DeviceComputeBuffer projected(count, bias.has_value()
                                           ? ComputeStorage::binary32
                                           : work.device->compute_storage());
  std::optional<DeviceComputeBuffer> biased;
  if (bias.has_value()) {
    biased.emplace(count, work.device->compute_storage());
  }
  output_head_only_into(normalized, weight, bias, dimensions, projected,
                        biased ? &*biased : nullptr, work);
  return biased ? std::move(*biased) : std::move(projected);
}

DeviceGraphOutputResult
publish_output_only(const DeviceComputeBuffer &output,
                    std::optional<dtypes::OwnedTensor<float>> loss,
                    MatrixDimensions dimensions, const OutputOnlyContext &work,
                    std::span<std::uint16_t> publication_codes) {
  std::vector<float> host_output(output.size());
  std::array<std::uint32_t, 1U> host_status{};
  if (publication_codes.empty()) {
    output.download(host_output, work.device->stream());
  } else {
    output.download(host_output, publication_codes, work.device->stream());
  }
  require_hip(hipMemcpyAsync(host_status.data(), work.status,
                             sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                             work.device->stream()),
              "output-only status publication");
  record_graph_transfer(DeviceTransferKind::diagnostic_download,
                        sizeof(std::uint32_t));
  work.device->synchronize(StreamWaitKind::prediction_readback);
  require_clean_nonfinite_device_status(host_status.front());
  require_finite(host_output);
  if (loss.has_value()) {
    require_finite(loss->values());
  }
  return {
      .output = dtypes::OwnedTensor<float>(
          std::move(host_output),
          kernels::detail::matrix_shape(dimensions.rows, dimensions.columns)),
      .loss = std::move(loss),
  };
}

DeviceGraphOutputResult execute_graph_output_only(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    const std::optional<DeviceGraphOutputLoss> &loss, DeviceContext &context) {
  std::optional<StagedGraphLossTarget> target;
  const auto prepared = [&] {
    if (loss.has_value()) {
      const DeviceGraphLossForwardRequest loss_request{
          .graph = request,
          .loss_identity = loss->identity,
          .target = loss->target,
      };
      require_graph_loss_target_kind_and_rank(loss_request);
      auto graph_loss = prepare_graph_loss(loss_request);
      target.emplace(std::move(graph_loss.target));
      return std::move(graph_loss.graph);
    }
    return prepare_output_projected_graph(request);
  }();
  DeviceBuffer<std::uint32_t> status(1U);
  status.zero(context.stream(), "hipMemsetAsync output-only status");
  const OutputOnlyContext work{
      .device = &context,
      .status = status.data(),
      .epsilon = prepared.graph.graph.graph.compute_epsilon,
  };
  const auto output = graph_output_only(prepared, work);
  std::optional<dtypes::OwnedTensor<float>> host_loss;
  if (target.has_value()) {
    host_loss.emplace(
        loss_output_only(output, *target, prepared.output_projection, work));
  }
  return publish_output_only(
      output, std::move(host_loss),
      {
          .rows = prepared.output_projection.rows,
          .columns = prepared.output_projection.output_width,
      },
      work);
}

} // namespace graph_forward_internal

} // namespace kamerton::hip::backend::detail

namespace kamerton::hip::backend {

DeviceGraphOutputResult HipDeviceExecutor::graph_output(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    const std::optional<DeviceGraphOutputLoss> &loss,
    const configuration::ExecutionConfiguration &execution_configuration) {
  admit_graph_execution(execution_configuration);
  return detail::execute_graph_output_only(request, loss, context());
}

} // namespace kamerton::hip::backend
