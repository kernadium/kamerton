#include "input_projected_residual_graph_state.hpp"

#include "../optimizer_device/optimizer_device_port.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "residual_graph_forward_internal.hpp"

namespace kamerton::hip::backend::detail {

DeviceInputProjectedResidualGraphForwardState::
    DeviceInputProjectedResidualGraphForwardState(
        const StagedInputProjectionInputs &projection,
        std::span<const StagedResidualBlockParameters> block_parameters,
        std::span<const ResidualBlockDimensions> block_dimensions,
        DeviceContext &owner_context)
    : input_descriptor_(projection.input_descriptor),
      weight_descriptor_(projection.weight_descriptor), rows_(projection.rows),
      input_width_(projection.input_width),
      model_width_(projection.model_width),
      input_(projection.input.size(), owner_context.compute_storage()),
      weight_(projection.weight.size(), owner_context.compute_storage()),
      projected_residual_(
          native_extent(
              projection.projected_residual_shape.checked_element_count(),
              "input-projected residual"),
          owner_context.compute_storage()),
      graph_(std::make_unique<DeviceResidualGraphForwardState>(
          block_parameters, block_dimensions,
          contiguous_device_matrix_view(projected_residual_.data(),
                                        model_width_),
          owner_context)),
      nonfinite_status_({
          .reset_label = "hipMemsetAsync execution input-projection status",
          .extent_error_message =
              "input-projection status extent differs from one",
      }) {}

void DeviceInputProjectedResidualGraphForwardState::upload_inputs(
    const StagedInputProjectionInputs &projection,
    std::span<const StagedResidualBlockParameters> block_parameters,
    DeviceContext &context) {
  input_.upload(projection.input, context.stream());
  weight_.upload(projection.weight, context.stream());
  graph_->upload_parameters(block_parameters, context);
}

void DeviceInputProjectedResidualGraphForwardState::upload_inputs(
    const StagedInputProjectionInputs &projection,
    const DeviceResidentGraphViews &parameters, HipOptimizerDevicePort &port,
    DeviceContext &context) {
  input_.upload(projection.input, context.stream());
  weight_.copy_master(parameters.input_projection_weight, port,
                      context.stream());
  graph_->upload_parameters(parameters.blocks, port);
}

void DeviceInputProjectedResidualGraphForwardState::execute_forward(
    float compute_epsilon, DeviceContext &context) {
  reset_nonfinite_status(context);
  launch_device_matrix_multiplication(
      input(), transpose_device_matrix_view(weight()),
      projected_residual_.data(), rows_, model_width_, input_width_,
      nonfinite_status(), context);
  detail::DeviceContext::require_successful_launch(
      "execution input-projected graph projection launch");
  graph_->execute(compute_epsilon, context);
}

void DeviceInputProjectedResidualGraphForwardState::download_next_residual(
    std::span<float> result, const StatusDestinations &status,
    DeviceContext &context) const {
  graph_->download_next_residual(result, status.block_status, context);
  download_nonfinite_status(status.projection_status, context);
}

void DeviceInputProjectedResidualGraphForwardState::download_status_chain(
    const StatusDestinations &status, DeviceContext &context) const {
  download_nonfinite_status(status.projection_status, context);
  graph_->download_nonfinite_status(status.block_status, context);
}

bool DeviceInputProjectedResidualGraphForwardState::belongs_to(
    const DeviceContext &context) const noexcept {
  return graph_->belongs_to(context);
}

DeviceMatrixView
DeviceInputProjectedResidualGraphForwardState::input() const noexcept {
  return project_device_matrix_view(input_.data(), input_descriptor_);
}

DeviceMatrixView
DeviceInputProjectedResidualGraphForwardState::weight() const noexcept {
  return project_device_matrix_view(weight_.data(), weight_descriptor_);
}

std::uint32_t
DeviceInputProjectedResidualGraphForwardState::rows() const noexcept {
  return rows_;
}

std::uint32_t
DeviceInputProjectedResidualGraphForwardState::input_width() const noexcept {
  return input_width_;
}

std::uint32_t
DeviceInputProjectedResidualGraphForwardState::model_width() const noexcept {
  return model_width_;
}

const ::kamerton::configuration::TensorShape &
DeviceInputProjectedResidualGraphForwardState::input_shape() const noexcept {
  return input_descriptor_.shape();
}

const ::kamerton::configuration::TensorShape &
DeviceInputProjectedResidualGraphForwardState::weight_shape() const noexcept {
  return weight_descriptor_.shape();
}

DeviceResidualGraphForwardState &
DeviceInputProjectedResidualGraphForwardState::graph() noexcept {
  return *graph_;
}

const DeviceResidualGraphForwardState &
DeviceInputProjectedResidualGraphForwardState::graph() const noexcept {
  return *graph_;
}

} // namespace kamerton::hip::backend::detail
