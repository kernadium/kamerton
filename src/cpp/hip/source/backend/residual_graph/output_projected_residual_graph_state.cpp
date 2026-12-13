#include "output_projected_residual_graph_state.hpp"

#include "../optimizer_device/optimizer_device_port.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "residual_graph_forward_internal.hpp"

namespace kamerton::hip::backend::detail {

DeviceOutputProjectedResidualGraphForwardState::
    DeviceOutputProjectedResidualGraphForwardState(
        std::unique_ptr<DeviceFinalNormalizedResidualGraphForwardState> graph,
        const StagedOutputProjectionInputs &output_projection)
    : graph_(std::move(graph)),
      weight_descriptor_(output_projection.weight_descriptor),
      bias_descriptor_(output_projection.bias_descriptor),
      rows_(output_projection.rows),
      model_width_(output_projection.model_width),
      output_width_(output_projection.output_width),
      weight_(output_projection.weight.size(), graph_->normalized().storage()),
      matrix_result_(
          native_extent(static_cast<std::uint64_t>(rows_) * output_width_,
                        "output-projection matrix result"),
          output_projection.bias.has_value() ? ComputeStorage::binary32
                                             : graph_->normalized().storage()),
      nonfinite_status_({
          .reset_label = "hipMemsetAsync ordinary output-projection status",
          .extent_error_message =
              "output-projection status extent differs from one",
      }) {
  if (output_projection.bias.has_value()) {
    bias_.emplace(output_projection.bias->size(),
                  graph_->normalized().storage());
    biased_result_.emplace(
        native_extent(static_cast<std::uint64_t>(rows_) * output_width_,
                      "biased output-projection result"),
        graph_->normalized().storage());
  }
}

void DeviceOutputProjectedResidualGraphForwardState::upload_inputs(
    const StagedInputProjectionInputs &projection,
    std::span<const StagedResidualBlockParameters> block_parameters,
    const StagedFinalNormalizationInput &final_normalization,
    const StagedOutputProjectionInputs &output_projection,
    DeviceContext &context) {
  graph_->upload_inputs(projection, block_parameters, final_normalization,
                        context);
  weight_.upload(output_projection.weight, context.stream());
  if (bias_.has_value()) {
    if (!output_projection.bias.has_value()) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::invalid_extent,
          "retained output head is missing its bias input");
    }
    bias_->upload(*output_projection.bias, context.stream());
  }
}

void DeviceOutputProjectedResidualGraphForwardState::execute_forward(
    float compute_epsilon, DeviceContext &context) {
  graph_->execute_forward(compute_epsilon, context);
  reset_nonfinite_status(context);
  launch_device_matrix_multiplication(
      contiguous_device_matrix_view(graph_->normalized(), model_width_),
      transpose_device_matrix_view(weight()), matrix_result_.data(), rows_,
      output_width_, model_width_, nonfinite_status(), context);
  detail::DeviceContext::require_successful_launch(
      "ordinary output-projection matrix launch");
  if (bias_.has_value()) {
    if (!bias_descriptor_.has_value() || !biased_result_.has_value()) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::invalid_extent,
          "retained output head has incomplete bias storage");
    }
    launch_device_dense_bias_forward(
        matrix_result_.data(),
        make_device_vector_view(bias_->data(), *bias_descriptor_),
        biased_result_->data(), rows_, output_width_, nonfinite_status(),
        context.stream());
    detail::DeviceContext::require_successful_launch(
        "ordinary output-projection bias launch");
  }
}

void DeviceOutputProjectedResidualGraphForwardState::upload_inputs(
    const StagedInputProjectionInputs &projection,
    const DeviceResidentGraphViews &parameters, HipOptimizerDevicePort &port,
    DeviceContext &context) {
  if (bias_.has_value() != parameters.output_projection_bias.has_value()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "resident output bias presence differs");
  }
  graph_->upload_inputs(projection, parameters, port, context);
  weight_.copy_master(parameters.output_projection_weight, port,
                      context.stream());
  if (bias_.has_value()) {
    bias_->copy_master(parameters.output_projection_bias.value(), port,
                       context.stream());
  }
}

void DeviceOutputProjectedResidualGraphForwardState::download_forward(
    std::span<float> output, const StatusDestinations &status,
    DeviceContext &context) const {
  download_output(output, context);
  download_status_chain(status, context);
}

void DeviceOutputProjectedResidualGraphForwardState::download_status_chain(
    const StatusDestinations &status, DeviceContext &context) const {
  graph_->graph().download_status_chain(
      {
          .projection_status = status.projection_status,
          .block_status = status.block_status,
      },
      context);
  graph_->download_nonfinite_status(status.final_status, context);
  download_nonfinite_status(status.output_status, context);
}

bool DeviceOutputProjectedResidualGraphForwardState::belongs_to(
    const DeviceContext &context) const noexcept {
  return graph_->belongs_to(context);
}

DeviceFinalNormalizedResidualGraphForwardState &
DeviceOutputProjectedResidualGraphForwardState::graph() noexcept {
  return *graph_;
}

DeviceMatrixView
DeviceOutputProjectedResidualGraphForwardState::weight() const noexcept {
  return project_device_matrix_view(weight_.data(), weight_descriptor_);
}

DeviceComputeReadPointer
DeviceOutputProjectedResidualGraphForwardState::output() const noexcept {
  return output_buffer().data();
}

std::uint32_t
DeviceOutputProjectedResidualGraphForwardState::rows() const noexcept {
  return rows_;
}

std::uint32_t
DeviceOutputProjectedResidualGraphForwardState::model_width() const noexcept {
  return model_width_;
}

std::uint32_t
DeviceOutputProjectedResidualGraphForwardState::output_width() const noexcept {
  return output_width_;
}

bool DeviceOutputProjectedResidualGraphForwardState::uses_bias()
    const noexcept {
  return bias_.has_value();
}

std::optional<DeviceVectorView>
DeviceOutputProjectedResidualGraphForwardState::bias() const noexcept {
  if (!bias_.has_value() || !bias_descriptor_.has_value()) {
    return std::nullopt;
  }
  return make_device_vector_view(bias_->data(), *bias_descriptor_);
}

} // namespace kamerton::hip::backend::detail
