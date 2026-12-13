#include "residual_block_state.hpp"

#include "../optimizer_device/optimizer_device_port.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include "../hip_device/hip_device_validation.hpp"
#include "../matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../rms_norm/rms_norm_forward_kernel.hpp"
#include "residual_block_forward_kernel.hpp"

namespace kamerton::hip::backend::detail {
namespace {

template <typename Parameters, typename Transfer>
void upload_block_parameters(
    std::span<const std::unique_ptr<DeviceResidualBlockParameterStorage>>
        storage,
    std::span<const Parameters> parameters, Transfer &transfer,
    std::string_view extent_error) {
  if (parameters.size() != storage.size()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             extent_error);
  }
  for (std::size_t block = 0U; block < storage.size(); ++block) {
    storage[block]->upload(parameters[block], transfer);
  }
}

void require_graph_storage_consistency(
    std::size_t block_parameter_count,
    std::span<const ResidualBlockDimensions> dimensions) {
  if (dimensions.empty() || block_parameter_count != dimensions.size()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "residual graph block inventory is invalid");
  }
  for (const ResidualBlockDimensions &block : dimensions.subspan(1U)) {
    if (block.rows != dimensions.front().rows ||
        block.model_width != dimensions.front().model_width) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::invalid_extent,
          "residual graph blocks disagree on residual dimensions");
    }
  }
}

} // namespace

DeviceResidualBlockParameterStorage::DeviceResidualBlockParameterStorage(
    const StagedResidualBlockParameters &parameters, DeviceContext &context)
    : normalization_scale_(parameters.normalization_scale.size(),
                           context.compute_storage()),
      up_projection_weight_(parameters.up_projection_weight.size(),
                            context.compute_storage()),
      gate_projection_weight_(parameters.gate_projection_weight.size(),
                              context.compute_storage()),
      down_projection_weight_(parameters.down_projection_weight.size(),
                              context.compute_storage()),
      views_{
          .normalization_scale = make_device_vector_view(
              normalization_scale_.data(),
              parameters.normalization_scale_descriptor),
          .up_projection_weight = project_device_matrix_view(
              up_projection_weight_.data(), parameters.up_weight_descriptor),
          .gate_projection_weight =
              project_device_matrix_view(gate_projection_weight_.data(),
                                         parameters.gate_weight_descriptor),
          .down_projection_weight =
              project_device_matrix_view(down_projection_weight_.data(),
                                         parameters.down_weight_descriptor),
      },
      stream_(context.stream()) {}

void DeviceResidualBlockParameterStorage::upload(
    const StagedResidualBlockParameters &parameters, DeviceContext &context) {
  normalization_scale_.upload(parameters.normalization_scale, context.stream());
  up_projection_weight_.upload(parameters.up_projection_weight,
                               context.stream());
  gate_projection_weight_.upload(parameters.gate_projection_weight,
                                 context.stream());
  down_projection_weight_.upload(parameters.down_projection_weight,
                                 context.stream());
}

const DeviceResidualBlockParameterViews &
DeviceResidualBlockParameterStorage::views() const noexcept {
  return views_;
}

void DeviceResidualBlockParameterStorage::upload(
    const DeviceResidentBlockViews &parameters, HipOptimizerDevicePort &port) {
  normalization_scale_.copy_master(parameters.normalization_scale, port,
                                   stream_);
  up_projection_weight_.copy_master(parameters.up_projection_weight, port,
                                    stream_);
  gate_projection_weight_.copy_master(parameters.gate_projection_weight, port,
                                      stream_);
  down_projection_weight_.copy_master(parameters.down_projection_weight, port,
                                      stream_);
}

DeviceResidualBlockActivationCache::DeviceResidualBlockActivationCache(
    ResidualBlockDimensions dimensions, DeviceMatrixView residual_stream,
    DeviceResidualBlockParameterViews parameters, DeviceContext &owner_context)
    : dimensions_(dimensions), residual_stream_(residual_stream),
      parameters_(parameters), owner_context_(&owner_context),
      normalized_(native_element_count(dimensions_.residual_shape,
                                       "block normalized result"),
                  owner_context.compute_storage()),
      mean_square_(dimensions_.rows),
      inverse_root_mean_square_(dimensions_.rows),
      up_projection_(native_element_count(dimensions_.intermediate_shape,
                                          "block up-projection result"),
                     owner_context.compute_storage()),
      gate_projection_(native_element_count(dimensions_.intermediate_shape,
                                            "block gate-projection result"),
                       owner_context.compute_storage()),
      gated_activation_(native_element_count(dimensions_.intermediate_shape,
                                             "block SwiGLU result"),
                        owner_context.compute_storage()),
      next_residual_stream_(native_element_count(dimensions_.residual_shape,
                                                 "block residual result"),
                            owner_context.compute_storage()),
      nonfinite_status_(1U) {
  dimensions_.compute_storage = owner_context.compute_storage();
}

void DeviceResidualBlockActivationCache::reset_nonfinite_status(
    DeviceContext &context) {
  nonfinite_status_.zero(context.stream(),
                         "hipMemsetAsync ordinary residual-block status");
}

void DeviceResidualBlockActivationCache::execute_normalization(
    float compute_epsilon, DeviceContext &context) {
  launch_device_rms_norm_forward(
      {
          .residual = residual_stream_,
          .scale = parameters_.normalization_scale,
          .normalized = normalized_.data(),
          .mean_square = mean_square_.data(),
          .inverse_root_mean_square = inverse_root_mean_square_.data(),
      },
      {
          .rows = dimensions_.rows,
          .width = dimensions_.model_width,
          .epsilon = compute_epsilon,
      },
      nonfinite_status_.data(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block RMSNorm launch");
}

void DeviceResidualBlockActivationCache::execute_expansion(
    DeviceContext &context) {
  const DeviceMatrixView normalized{
      .values = normalized_.data(),
      .offset = 0U,
      .row_stride = dimensions_.model_width,
      .column_stride = 1U,
  };
  const auto launch_projection = [&](DeviceMatrixView weight,
                                     DeviceComputeWritePointer output,
                                     std::string_view launch_role) {
    launch_device_matrix_multiplication(
        normalized, transpose_device_matrix_view(weight), output,
        dimensions_.rows, dimensions_.intermediate_width,
        dimensions_.model_width, nonfinite_status_.data(), context);
    detail::DeviceContext::require_successful_launch(launch_role);
  };
  launch_projection(parameters_.up_projection_weight, up_projection_.data(),
                    "ordinary residual-block up-projection launch");
  launch_projection(parameters_.gate_projection_weight, gate_projection_.data(),
                    "ordinary residual-block gate-projection launch");
  launch_device_swiglu_forward(up_projection_.data(), gate_projection_.data(),
                               gated_activation_.data(), dimensions_.rows,
                               dimensions_.intermediate_width,
                               nonfinite_status_.data(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block SwiGLU launch");
}

void DeviceResidualBlockActivationCache::execute_contraction(
    DeviceContext &context) {
  const DeviceMatrixView gated_activation{
      .values = gated_activation_.data(),
      .offset = 0U,
      .row_stride = dimensions_.intermediate_width,
      .column_stride = 1U,
  };
  launch_device_matrix_multiplication(
      gated_activation,
      transpose_device_matrix_view(parameters_.down_projection_weight),
      next_residual_stream_.data(), dimensions_.rows, dimensions_.model_width,
      dimensions_.intermediate_width, nonfinite_status_.data(), context);
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block down-projection launch");
  launch_device_residual_forward(
      residual_stream_.values, residual_stream_.offset,
      residual_stream_.row_stride, residual_stream_.column_stride,
      next_residual_stream_.data(), next_residual_stream_.data(),
      dimensions_.rows, dimensions_.model_width, nonfinite_status_.data(),
      context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block residual-add launch");
}

void DeviceResidualBlockActivationCache::execute(float compute_epsilon,
                                                 DeviceContext &context) {
  execute_normalization(compute_epsilon, context);
  execute_expansion(context);
  execute_contraction(context);
}

bool DeviceResidualBlockActivationCache::belongs_to(
    const DeviceContext &context) const noexcept {
  return owner_context_ == &context &&
         dimensions_.compute_storage == context.compute_storage();
}

const ResidualBlockDimensions &
DeviceResidualBlockActivationCache::dimensions() const noexcept {
  return dimensions_;
}

const DeviceMatrixView &
DeviceResidualBlockActivationCache::residual_stream() const noexcept {
  return residual_stream_;
}

const DeviceResidualBlockParameterViews &
DeviceResidualBlockActivationCache::parameters() const noexcept {
  return parameters_;
}

DeviceComputeReadPointer
DeviceResidualBlockActivationCache::normalized() const noexcept {
  return normalized_.data();
}

const float *
DeviceResidualBlockActivationCache::inverse_root_mean_square() const noexcept {
  return inverse_root_mean_square_.data();
}

DeviceComputeReadPointer
DeviceResidualBlockActivationCache::up_projection() const noexcept {
  return up_projection_.data();
}

DeviceComputeReadPointer
DeviceResidualBlockActivationCache::gate_projection() const noexcept {
  return gate_projection_.data();
}

DeviceComputeReadPointer
DeviceResidualBlockActivationCache::gated_activation() const noexcept {
  return gated_activation_.data();
}

DeviceComputeReadPointer
DeviceResidualBlockActivationCache::next_residual_stream() const noexcept {
  return next_residual_stream_.data();
}

std::uint32_t *DeviceResidualBlockActivationCache::nonfinite_status() noexcept {
  return nonfinite_status_.data();
}

DeviceResidualGraphForwardState::DeviceResidualGraphForwardState(
    const StagedResidualGraphInputs &inputs,
    std::span<const ResidualBlockDimensions> dimensions,
    DeviceContext &owner_context)
    : residual_stream_(std::in_place, inputs.residual_stream.size(),
                       owner_context.compute_storage()),
      owner_context_(&owner_context) {
  initialize(inputs.block_parameters, dimensions,
             project_device_matrix_view(residual_stream_->data(),
                                        inputs.residual_descriptor),
             owner_context);
}

DeviceResidualGraphForwardState::DeviceResidualGraphForwardState(
    std::span<const StagedResidualBlockParameters> block_parameters,
    std::span<const ResidualBlockDimensions> dimensions,
    DeviceMatrixView initial_residual_stream, DeviceContext &owner_context)
    : residual_stream_(std::nullopt), owner_context_(&owner_context) {
  initialize(block_parameters, dimensions, initial_residual_stream,
             owner_context);
}

void DeviceResidualGraphForwardState::initialize(
    std::span<const StagedResidualBlockParameters> block_parameters,
    std::span<const ResidualBlockDimensions> dimensions,
    DeviceMatrixView initial_residual_stream, DeviceContext &owner_context) {
  require_graph_storage_consistency(block_parameters.size(), dimensions);
  parameter_storage_.reserve(dimensions.size());
  activation_caches_.reserve(dimensions.size());
  for (std::size_t block_index = 0U; block_index < dimensions.size();
       ++block_index) {
    auto parameters = std::make_unique<DeviceResidualBlockParameterStorage>(
        block_parameters[block_index], owner_context);
    const DeviceMatrixView residual =
        block_index == 0U
            ? initial_residual_stream
            : contiguous_device_matrix_view(
                  activation_caches_.back()->next_residual_stream(),
                  dimensions[block_index].model_width);
    auto cache = std::make_unique<DeviceResidualBlockActivationCache>(
        dimensions[block_index], residual, parameters->views(), owner_context);
    parameter_storage_.push_back(std::move(parameters));
    activation_caches_.push_back(std::move(cache));
  }
}

void DeviceResidualGraphForwardState::upload_inputs(
    const StagedResidualGraphInputs &inputs, DeviceContext &context) {
  if (!residual_stream_) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::invalid_extent,
        "borrowed residual graph cannot upload an owned residual stream");
  }
  residual_stream_->upload(inputs.residual_stream, context.stream());
  upload_parameters(inputs.block_parameters, context);
}

void DeviceResidualGraphForwardState::upload_parameters(
    std::span<const StagedResidualBlockParameters> block_parameters,
    DeviceContext &context) {
  upload_block_parameters(parameter_storage_, block_parameters, context,
                          "residual graph parameter extent differs");
}

void DeviceResidualGraphForwardState::execute(float compute_epsilon,
                                              DeviceContext &context) {
  for (const auto &cache : activation_caches_) {
    cache->reset_nonfinite_status(context);
    cache->execute(compute_epsilon, context);
  }
}

void DeviceResidualGraphForwardState::upload_parameters(
    std::span<const DeviceResidentBlockViews> parameters,
    HipOptimizerDevicePort &port) {
  upload_block_parameters(parameter_storage_, parameters, port,
                          "resident block inventory differs");
}

void DeviceResidualGraphForwardState::download_next_residual(
    std::span<float> result, std::span<std::uint32_t> nonfinite_status,
    DeviceContext &context) const {
  activation_caches_.back()->download_next_residual(result, context);
  download_nonfinite_status(nonfinite_status, context);
}

void DeviceResidualGraphForwardState::download_nonfinite_status(
    std::span<std::uint32_t> nonfinite_status, DeviceContext &context) const {
  if (nonfinite_status.size() != activation_caches_.size()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "residual graph status extent differs");
  }
  for (std::size_t block_index = 0U; block_index < activation_caches_.size();
       ++block_index) {
    activation_caches_[block_index]->download_nonfinite_status(
        nonfinite_status.subspan(block_index, 1U), context);
  }
}

bool DeviceResidualGraphForwardState::belongs_to(
    const DeviceContext &context) const noexcept {
  return owner_context_ == &context &&
         activation_caches_.front()->belongs_to(context);
}

std::size_t DeviceResidualGraphForwardState::block_count() const noexcept {
  return activation_caches_.size();
}

DeviceResidualBlockActivationCache &
DeviceResidualGraphForwardState::activation_cache(std::size_t block_index) {
  return *activation_caches_.at(block_index);
}

const DeviceResidualBlockActivationCache &
DeviceResidualGraphForwardState::activation_cache(
    std::size_t block_index) const {
  return *activation_caches_.at(block_index);
}

const ::kamerton::configuration::TensorShape &
DeviceResidualGraphForwardState::residual_shape() const noexcept {
  return activation_caches_.front()->dimensions().residual_shape;
}

} // namespace kamerton::hip::backend::detail
