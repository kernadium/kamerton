#include "graph_loss_forward_state.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "../residual_graph/residual_graph_forward_internal.hpp"
#include "../softmax_cross_entropy/softmax_cross_entropy_backward_kernel.hpp"

namespace kamerton::hip::backend::detail {

DeviceGraphLossForwardState::DeviceGraphLossForwardState(
    std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> graph,
    const StagedMeanSquaredErrorGraphTarget &target,
    DeviceContext &owner_context)
    : graph_(std::move(graph)),
      loss_identity_(configuration::LossIdentity::mean_squared_error),
      target_descriptor_(target.descriptor),
      target_(std::in_place_type<DeviceComputeBuffer>, target.values.size(),
              owner_context.compute_storage()),
      owner_context_(&owner_context) {
  const ::kamerton::configuration::TensorShape shape =
      kernels::detail::matrix_shape(graph_->rows(), graph_->output_width());
  mse_cache_ = std::make_unique<DeviceMeanSquaredErrorActivationCache>(
      MeanSquaredErrorDimensions{
          .shape = shape,
          .element_count = shape.checked_element_count(),
      },
      DeviceMeanSquaredErrorActivationCache::Inputs{
          .prediction = contiguous_matrix_tensor_view(
              graph_->output(),
              {.rows = graph_->rows(), .columns = graph_->output_width()}),
          .target = make_device_tensor_view(
              std::get<DeviceComputeBuffer>(target_).data(),
              target_descriptor_),
      },
      owner_context);
}

DeviceGraphLossForwardState::DeviceGraphLossForwardState(
    std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> graph,
    const StagedSoftmaxCrossEntropyGraphTarget &target,
    DeviceContext &owner_context)
    : graph_(std::move(graph)),
      loss_identity_(configuration::LossIdentity::softmax_cross_entropy),
      target_descriptor_(target.descriptor),
      target_(std::in_place_type<DeviceBuffer<std::uint32_t>>,
              target.values.size()),
      softmax_cache_(std::make_unique<DeviceSoftmaxCrossEntropyActivationCache>(
          kernels::detail::matrix_shape(graph_->rows(), graph_->output_width()),
          native_extent(static_cast<std::uint64_t>(graph_->rows()) *
                            graph_->output_width(),
                        "graph softmax probability"),
          owner_context)),
      softmax_loss_(std::make_unique<DeviceBuffer<float>>(1U)),
      softmax_status_(std::make_unique<DeviceBuffer<std::uint32_t>>(1U)),
      owner_context_(&owner_context) {}

void DeviceGraphLossForwardState::upload_target(
    const StagedGraphLossTarget &target, DeviceContext &context) {
  if (loss_identity_ == configuration::LossIdentity::mean_squared_error) {
    const auto *mse = std::get_if<StagedMeanSquaredErrorGraphTarget>(&target);
    if (mse == nullptr) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "graph MSE target staging differs from loss");
    }
    std::get<DeviceComputeBuffer>(target_).upload(mse->values,
                                                  context.stream());
    return;
  }
  const auto *softmax =
      std::get_if<StagedSoftmaxCrossEntropyGraphTarget>(&target);
  if (softmax == nullptr) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "graph softmax target staging differs from loss");
  }
  std::get<DeviceBuffer<std::uint32_t>>(target_).upload(softmax->values,
                                                        context.stream());
}

void DeviceGraphLossForwardState::execute_forward(DeviceContext &context) {
  if (loss_identity_ == configuration::LossIdentity::mean_squared_error) {
    mse_cache_->execute_forward(context);
    return;
  }
  softmax_status_->zero(context.stream(),
                        "hipMemsetAsync ordinary graph softmax status");
  launch_device_softmax_cross_entropy_forward(
      contiguous_device_matrix_view(graph_->output(), graph_->output_width()),
      make_device_uint32_vector_view(
          std::get<DeviceBuffer<std::uint32_t>>(target_).data(),
          target_descriptor_),
      softmax_cache_->probability_data(), softmax_loss_->data(), graph_->rows(),
      graph_->output_width(), softmax_status_->data(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary graph softmax forward launch");
}

void DeviceGraphLossForwardState::download_forward(
    std::span<float> loss, std::span<std::uint32_t> nonfinite_status,
    DeviceContext &context) const {
  download_loss(loss, context);
  download_forward_status(nonfinite_status, context);
}

void DeviceGraphLossForwardState::download_forward_status(
    std::span<std::uint32_t> nonfinite_status, DeviceContext &context) const {
  if (nonfinite_status.size() != 1U) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "graph loss status extent differs from one");
  }
  if (loss_identity_ == configuration::LossIdentity::mean_squared_error) {
    mse_cache_->download_nonfinite_status(nonfinite_status, context);
    return;
  }
  softmax_status_->download(nonfinite_status, context.stream());
}

void DeviceGraphLossForwardState::download_loss(std::span<float> loss,
                                                DeviceContext &context) const {
  if (loss.size() != 1U) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "graph loss extent differs from one");
  }
  if (loss_identity_ == configuration::LossIdentity::mean_squared_error) {
    mse_cache_->download_loss(loss, context);
    return;
  }
  softmax_loss_->download(loss, context.stream());
}

DeviceOutputProjectedResidualGraphForwardState &
DeviceGraphLossForwardState::graph() noexcept {
  return *graph_;
}

bool DeviceGraphLossForwardState::belongs_to(
    const DeviceContext &context) const noexcept {
  const bool loss_belongs =
      loss_identity_ == configuration::LossIdentity::mean_squared_error
          ? mse_cache_->belongs_to(context)
          : softmax_cache_->belongs_to(context);
  return owner_context_ == &context && graph_->belongs_to(context) &&
         loss_belongs;
}

configuration::LossIdentity
DeviceGraphLossForwardState::loss_identity() const noexcept {
  return loss_identity_;
}

void DeviceGraphLossForwardState::execute_backward(
    const float *loss_gradient, DeviceComputeWritePointer output_gradient,
    DeviceContext &context) {
  const DeviceTensorView loss_gradient_view{
      .values = loss_gradient,
      .offset = 0U,
      .dimensions = {},
      .strides = {},
      .rank = 0U,
  };
  if (loss_identity_ == configuration::LossIdentity::mean_squared_error) {
    mse_cache_->execute_backward(loss_gradient_view, output_gradient, context);
    return;
  }
  softmax_status_->zero(
      context.stream(),
      "hipMemsetAsync ordinary graph softmax backward status");
  const auto &target = std::get<DeviceBuffer<std::uint32_t>>(target_);
  launch_device_softmax_cross_entropy_backward(
      softmax_cache_->probability_data(),
      make_device_uint32_vector_view(target.data(), target_descriptor_),
      loss_gradient_view, output_gradient, graph_->rows(),
      graph_->output_width(), softmax_status_->data(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary graph softmax-cross-entropy backward launch");
}

void DeviceGraphLossForwardState::download_backward_status(
    std::span<std::uint32_t> nonfinite_status, DeviceContext &context) const {
  if (loss_identity_ == configuration::LossIdentity::mean_squared_error) {
    if (nonfinite_status.size() != 1U) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "graph loss status extent differs from one");
    }
    mse_cache_->download_nonfinite_status(nonfinite_status, context);
    return;
  }
  softmax_status_->download_scalar(nonfinite_status, context.stream(),
                                   "graph loss status extent differs from one");
}

} // namespace kamerton::hip::backend::detail
