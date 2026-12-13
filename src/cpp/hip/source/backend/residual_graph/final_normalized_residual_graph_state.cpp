#include "final_normalized_residual_graph_state.hpp"

#include "../optimizer_device/optimizer_device_port.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "residual_graph_forward_internal.hpp"

namespace kamerton::hip::backend::detail {

DeviceFinalNormalizedResidualGraphForwardState::
    DeviceFinalNormalizedResidualGraphForwardState(
        std::unique_ptr<DeviceInputProjectedResidualGraphForwardState> graph,
        const StagedFinalNormalizationInput &final_normalization)
    : graph_(std::move(graph)),
      normalization_scale_descriptor_(final_normalization.descriptor),
      rows_(graph_->rows()), width_(graph_->model_width()),
      normalization_scale_(final_normalization.scale.size(),
                           graph_->input().values.storage()),
      normalized_(native_extent(static_cast<std::uint64_t>(rows_) * width_,
                                "final normalized result"),
                  graph_->input().values.storage()),
      mean_square_(rows_), inverse_root_mean_square_(rows_),
      nonfinite_status_({
          .reset_label = "hipMemsetAsync execution final-normalization status",
          .extent_error_message =
              "final-normalization status extent differs from one",
      }) {}

void DeviceFinalNormalizedResidualGraphForwardState::upload_inputs(
    const StagedInputProjectionInputs &projection,
    std::span<const StagedResidualBlockParameters> block_parameters,
    const StagedFinalNormalizationInput &final_normalization,
    DeviceContext &context) {
  graph_->upload_inputs(projection, block_parameters, context);
  normalization_scale_.upload(final_normalization.scale, context.stream());
}

void DeviceFinalNormalizedResidualGraphForwardState::execute_forward(
    float compute_epsilon, DeviceContext &context) {
  graph_->execute_forward(compute_epsilon, context);
  reset_nonfinite_status(context);
  const DeviceMatrixView residual = final_residual_stream();
  const DeviceVectorView scale = normalization_scale();
  launch_device_rms_norm_forward(
      {
          .residual = residual,
          .scale = scale,
          .normalized = normalized_.data(),
          .mean_square = mean_square_.data(),
          .inverse_root_mean_square = inverse_root_mean_square_.data(),
      },
      {
          .rows = rows_,
          .width = width_,
          .epsilon = compute_epsilon,
      },
      nonfinite_status(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "execution final-normalization RMSNorm launch");
}

void DeviceFinalNormalizedResidualGraphForwardState::upload_inputs(
    const StagedInputProjectionInputs &projection,
    const DeviceResidentGraphViews &parameters, HipOptimizerDevicePort &port,
    DeviceContext &context) {
  graph_->upload_inputs(projection, parameters, port, context);
  normalization_scale_.copy_master(parameters.final_normalization_scale, port,
                                   context.stream());
}

void DeviceFinalNormalizedResidualGraphForwardState::download_forward(
    std::span<float> normalized, const StatusDestinations &status,
    DeviceContext &context) const {
  if (status.final_status.size() != 1U) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::invalid_extent,
        "final-normalization status extent differs from one");
  }
  normalized_.download(normalized, context.stream());
  graph_->download_status_chain(
      {
          .projection_status = status.projection_status,
          .block_status = status.block_status,
      },
      context);
  nonfinite_status_.download_unchecked(status.final_status, context);
}

bool DeviceFinalNormalizedResidualGraphForwardState::belongs_to(
    const DeviceContext &context) const noexcept {
  return graph_->belongs_to(context);
}

DeviceInputProjectedResidualGraphForwardState &
DeviceFinalNormalizedResidualGraphForwardState::graph() noexcept {
  return *graph_;
}

const DeviceInputProjectedResidualGraphForwardState &
DeviceFinalNormalizedResidualGraphForwardState::graph() const noexcept {
  return *graph_;
}

DeviceMatrixView
DeviceFinalNormalizedResidualGraphForwardState::final_residual_stream()
    const noexcept {
  const DeviceResidualGraphForwardState &residual_graph = graph_->graph();
  const DeviceResidualBlockActivationCache &last =
      residual_graph.activation_cache(residual_graph.block_count() - 1U);
  return contiguous_device_matrix_view(last.next_residual_stream(), width_);
}

DeviceVectorView
DeviceFinalNormalizedResidualGraphForwardState::normalization_scale()
    const noexcept {
  return make_device_vector_view(normalization_scale_.data(),
                                 normalization_scale_descriptor_);
}

DeviceComputeReadPointer
DeviceFinalNormalizedResidualGraphForwardState::normalized() const noexcept {
  return normalized_.data();
}

const float *
DeviceFinalNormalizedResidualGraphForwardState::inverse_root_mean_square()
    const noexcept {
  return inverse_root_mean_square_.data();
}

std::uint32_t
DeviceFinalNormalizedResidualGraphForwardState::rows() const noexcept {
  return rows_;
}

std::uint32_t
DeviceFinalNormalizedResidualGraphForwardState::width() const noexcept {
  return width_;
}

} // namespace kamerton::hip::backend::detail
