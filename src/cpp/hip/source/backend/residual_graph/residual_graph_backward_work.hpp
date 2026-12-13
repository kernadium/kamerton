#pragma once

#include "residual_graph_backward_internal.hpp"

// The staged terminal gradient and the block, input-projected and
// final-normalized reverse work of the residual-graph backward route. Every
// member is defined in-class, as before the split.

namespace kamerton::hip::backend::detail::inline graph_backward_internal {

/** Owns a physical-layout copy of the terminal graph gradient. */
class StagedResultGradient final {
public:
  ~StagedResultGradient() = default;

  explicit StagedResultGradient(
      const dtypes::TensorView<float> &result_gradient, ComputeStorage storage)
      : values_(stage_physical_storage(result_gradient)),
        descriptor_(result_gradient.descriptor()),
        device_(values_.size(), storage) {}

  StagedResultGradient(const StagedResultGradient &) = delete;
  StagedResultGradient &operator=(const StagedResultGradient &) = delete;
  StagedResultGradient(StagedResultGradient &&) = delete;
  StagedResultGradient &operator=(StagedResultGradient &&) = delete;

  void upload(DeviceContext &context) {
    device_.upload(values_, context.stream());
  }

  [[nodiscard]] DeviceMatrixView view() const noexcept {
    return project_device_matrix_view(device_.data(), descriptor_);
  }

private:
  std::vector<float> values_;
  contracts::TensorViewDescriptor descriptor_;
  DeviceComputeBuffer device_;
};

/** Reusable device-only N-block reverse plus its final host publications. */
class ResidualGraphBackwardWork final {
public:
  ~ResidualGraphBackwardWork() = default;

  explicit ResidualGraphBackwardWork(DeviceResidualGraphForwardState &state)
      : residual_shape_(state.residual_shape()),
        nonfinite_status_(state.block_count()) {
    const std::size_t block_count = state.block_count();
    host_gradients_.reserve(block_count);
    backward_work_.reserve(block_count);
    published_blocks_.reserve(block_count);
    for (std::size_t block_index = 0U; block_index < block_count;
         ++block_index) {
      const auto &dimensions = state.activation_cache(block_index).dimensions();
      host_gradients_.push_back(allocate_host_gradients(dimensions));
      backward_work_.push_back(
          std::make_unique<DeviceResidualBlockBackwardWork>(dimensions));
    }
  }

  ResidualGraphBackwardWork(const ResidualGraphBackwardWork &) = delete;
  ResidualGraphBackwardWork &
  operator=(const ResidualGraphBackwardWork &) = delete;
  ResidualGraphBackwardWork(ResidualGraphBackwardWork &&) = delete;
  ResidualGraphBackwardWork &operator=(ResidualGraphBackwardWork &&) = delete;

  void execute(DeviceResidualGraphForwardState &state,
               DeviceMatrixView result_gradient, DeviceContext &context) {
    for (std::size_t remaining = backward_work_.size(); remaining > 0U;
         --remaining) {
      const std::size_t block_index = remaining - 1U;
      const DeviceMatrixView upstream =
          block_index + 1U == backward_work_.size()
              ? result_gradient
              : backward_work_[block_index + 1U]->residual_stream_gradient();
      backward_work_[block_index]->execute(state.activation_cache(block_index),
                                           upstream, context);
    }
  }

  void download_residual_stream_gradient(std::span<float> result,
                                         DeviceContext &context) const {
    backward_work_.front()->download_residual_stream_gradient(result, context);
  }

  void download_parameter_gradients(DeviceResidualGraphForwardState &state,
                                    DeviceContext &context) {
    for (std::size_t block_index = 0U; block_index < backward_work_.size();
         ++block_index) {
      HostBlockGradients &gradients = host_gradients_[block_index];
      backward_work_[block_index]->download_parameter_gradients(
          {
              .normalization_scale = gradients.normalization_scale,
              .up_projection_weight = gradients.up_projection_weight,
              .gate_projection_weight = gradients.gate_projection_weight,
              .down_projection_weight = gradients.down_projection_weight,
          },
          context);
      state.activation_cache(block_index)
          .download_nonfinite_status(std::span<std::uint32_t>(nonfinite_status_)
                                         .subspan(block_index, 1U),
                                     context);
    }
  }

  void require_clean_status() const {
    require_clean_nonfinite_statuses(nonfinite_status_);
  }

  /** Execution statuses only: the parameter gradients stay on the device. */
  void download_status(DeviceResidualGraphForwardState &state,
                       DeviceContext &context) {
    for (std::size_t block_index = 0U; block_index < backward_work_.size();
         ++block_index) {
      state.activation_cache(block_index)
          .download_nonfinite_status(std::span<std::uint32_t>(nonfinite_status_)
                                         .subspan(block_index, 1U),
                                     context);
    }
  }

  [[nodiscard]] DeviceResidualBlockBackwardWork::ParameterGradientStorage
  block_gradients(std::size_t block_index) const {
    return backward_work_.at(block_index)->parameter_gradient_storage();
  }

  [[nodiscard]] DeviceMatrixView residual_stream_gradient() const noexcept {
    return backward_work_.front()->residual_stream_gradient();
  }

  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  residual_shape() const noexcept {
    return residual_shape_;
  }

  [[nodiscard]] std::vector<DeviceResidualBlockGradients> publish_blocks() {
    for (HostBlockGradients &gradients : host_gradients_) {
      require_finite_block_gradients(gradients);
      published_blocks_.push_back(publish_gradients(std::move(gradients)));
    }
    return std::move(published_blocks_);
  }

private:
  ::kamerton::configuration::TensorShape residual_shape_;
  std::vector<HostBlockGradients> host_gradients_;
  std::vector<std::unique_ptr<DeviceResidualBlockBackwardWork>> backward_work_;
  std::vector<DeviceResidualBlockGradients> published_blocks_;
  std::vector<std::uint32_t> nonfinite_status_;
};

struct InputProjectedResidualGraphBackwardPublication final {
  dtypes::OwnedTensor<float> input_gradient;
  dtypes::OwnedTensor<float> input_projection_weight_gradient;
  std::vector<DeviceResidualBlockGradients> blocks;
};

/** Reusable device-only input-projection plus N-block reverse. */
class InputProjectedResidualGraphBackwardWork final {
public:
  ~InputProjectedResidualGraphBackwardWork() = default;

  explicit InputProjectedResidualGraphBackwardWork(
      DeviceInputProjectedResidualGraphForwardState &state)
      : graph_work_(state.graph()), input_shape_(state.input_shape()),
        weight_shape_(state.weight_shape()),
        input_gradient_(
            element_count(input_shape_, "input-projection input gradient")),
        weight_gradient_(
            element_count(weight_shape_, "input-projection weight gradient")),
        input_gradient_device_(input_gradient_.size(),
                               state.input().values.storage()),
        weight_gradient_device_(weight_gradient_.size()) {}

  InputProjectedResidualGraphBackwardWork(
      const InputProjectedResidualGraphBackwardWork &) = delete;
  InputProjectedResidualGraphBackwardWork &
  operator=(const InputProjectedResidualGraphBackwardWork &) = delete;
  InputProjectedResidualGraphBackwardWork(
      InputProjectedResidualGraphBackwardWork &&) = delete;
  InputProjectedResidualGraphBackwardWork &
  operator=(InputProjectedResidualGraphBackwardWork &&) = delete;

  void execute(DeviceInputProjectedResidualGraphForwardState &state,
               DeviceMatrixView result_gradient, DeviceContext &context) {
    graph_work_.execute(state.graph(), result_gradient, context);
    state.reset_nonfinite_status(context);
    const DeviceMatrixView projected_residual_gradient =
        graph_work_.residual_stream_gradient();
    launch_device_matrix_multiplication(
        projected_residual_gradient, state.weight(),
        input_gradient_device_.data(), state.rows(), state.input_width(),
        state.model_width(), state.nonfinite_status(), context);
    detail::DeviceContext::require_successful_launch(
        "execution input-projection input-gradient launch");
    launch_device_matrix_multiplication(
        transpose_device_matrix_view(projected_residual_gradient),
        state.input(), weight_gradient_device_.data(), state.model_width(),
        state.input_width(), state.rows(), state.nonfinite_status(), context);
    detail::DeviceContext::require_successful_launch(
        "execution input-projection weight-gradient launch");
  }

  void download(DeviceInputProjectedResidualGraphForwardState &state,
                DeviceContext &context) {
    graph_work_.download_parameter_gradients(state.graph(), context);
    input_gradient_device_.download(input_gradient_, context.stream());
    weight_gradient_device_.download(weight_gradient_, context.stream());
    state.download_nonfinite_status(projection_status_, context);
  }

  void require_clean_status() const {
    graph_work_.require_clean_status();
    require_clean_nonfinite_device_status(projection_status_.front());
  }

  /** Statuses and the published input gradient; parameter gradients stay on
   * the device. */
  void download_resident(DeviceInputProjectedResidualGraphForwardState &state,
                         DeviceContext &context, bool publish_input = true) {
    graph_work_.download_status(state.graph(), context);
    if (publish_input) {
      input_gradient_device_.download(input_gradient_, context.stream());
    }
    state.download_nonfinite_status(projection_status_, context);
  }

  [[nodiscard]] const ResidualGraphBackwardWork &graph_work() const noexcept {
    return graph_work_;
  }
  [[nodiscard]] const float *weight_gradient() const noexcept {
    return weight_gradient_device_.data();
  }
  [[nodiscard]] dtypes::OwnedTensor<float> publish_input_gradient() {
    require_finite(input_gradient_);
    return {std::move(input_gradient_), input_shape_};
  }

  [[nodiscard]] InputProjectedResidualGraphBackwardPublication publish() {
    require_finite(input_gradient_);
    require_finite(weight_gradient_);
    return {
        .input_gradient = dtypes::OwnedTensor<float>(std::move(input_gradient_),
                                                     input_shape_),
        .input_projection_weight_gradient = dtypes::OwnedTensor<float>(
            std::move(weight_gradient_), weight_shape_),
        .blocks = graph_work_.publish_blocks(),
    };
  }

private:
  ResidualGraphBackwardWork graph_work_;
  ::kamerton::configuration::TensorShape input_shape_;
  ::kamerton::configuration::TensorShape weight_shape_;
  std::vector<float> input_gradient_;
  std::vector<float> weight_gradient_;
  DeviceComputeBuffer input_gradient_device_;
  DeviceBuffer<float> weight_gradient_device_;
  std::array<std::uint32_t, 1U> projection_status_{};
};

struct FinalNormalizedResidualGraphBackwardPublication final {
  InputProjectedResidualGraphBackwardPublication graph;
  dtypes::OwnedTensor<float> final_normalization_scale_gradient;
};

/** Device-only final RMSNorm reverse followed by the shared graph reverse. */
class FinalNormalizedResidualGraphBackwardWork final {
public:
  ~FinalNormalizedResidualGraphBackwardWork() = default;

  explicit FinalNormalizedResidualGraphBackwardWork(
      DeviceFinalNormalizedResidualGraphForwardState &state)
      : graph_work_(state.graph()),
        final_scale_shape_(std::array<std::uint64_t, 1U>{state.width()}),
        final_scale_gradient_(state.width()), rms_projection_(state.rows()),
        final_residual_gradient_(
            native_extent(static_cast<std::uint64_t>(state.rows()) *
                              state.width(),
                          "final-normalization residual gradient"),
            state.normalized().storage()),
        final_scale_gradient_device_(state.width()),
        final_scale_gradient_partials_(native_extent(
            static_cast<std::uint64_t>(
                device_rms_scale_gradient_split_count(state.rows())) *
                state.width(),
            "final-normalization RMS scale-gradient partials")) {}

  FinalNormalizedResidualGraphBackwardWork(
      const FinalNormalizedResidualGraphBackwardWork &) = delete;
  FinalNormalizedResidualGraphBackwardWork &
  operator=(const FinalNormalizedResidualGraphBackwardWork &) = delete;
  FinalNormalizedResidualGraphBackwardWork(
      FinalNormalizedResidualGraphBackwardWork &&) = delete;
  FinalNormalizedResidualGraphBackwardWork &
  operator=(FinalNormalizedResidualGraphBackwardWork &&) = delete;

  void execute(DeviceFinalNormalizedResidualGraphForwardState &state,
               DeviceMatrixView result_gradient, DeviceContext &context) {
    state.reset_nonfinite_status(context);
    launch_device_rms_projection(
        state.final_residual_stream(), state.normalization_scale(),
        result_gradient, rms_projection_.data(), state.rows(), state.width(),
        state.nonfinite_status(), context.stream());
    detail::DeviceContext::require_successful_launch(
        "execution final-normalization RMS projection launch");
    launch_device_rms_input_gradient(
        state.final_residual_stream(), state.normalization_scale(),
        result_gradient, state.inverse_root_mean_square(),
        rms_projection_.data(), final_residual_gradient_.data(), state.rows(),
        state.width(), state.nonfinite_status(), context.stream());
    detail::DeviceContext::require_successful_launch(
        "execution final-normalization RMS input-gradient launch");
    launch_device_rms_scale_gradient(
        state.final_residual_stream(), result_gradient,
        state.inverse_root_mean_square(),
        {
            .scale_gradient = final_scale_gradient_device_.data(),
            .partials = final_scale_gradient_partials_.data(),
        },
        state.rows(), state.width(), state.nonfinite_status(),
        context.stream());
    detail::DeviceContext::require_successful_launch(
        "execution final-normalization RMS scale-gradient launch");
    graph_work_.execute(state.graph(),
                        contiguous_device_matrix_view(
                            final_residual_gradient_.data(), state.width()),
                        context);
  }

  void download(DeviceFinalNormalizedResidualGraphForwardState &state,
                DeviceContext &context) {
    graph_work_.download(state.graph(), context);
    final_scale_gradient_device_.download(final_scale_gradient_,
                                          context.stream());
    state.download_nonfinite_status(final_status_, context);
  }

  void require_clean_status() const {
    require_clean_nonfinite_device_status(final_status_.front());
    graph_work_.require_clean_status();
  }

  void download_resident(DeviceFinalNormalizedResidualGraphForwardState &state,
                         DeviceContext &context, bool publish_input = true) {
    graph_work_.download_resident(state.graph(), context, publish_input);
    state.download_nonfinite_status(final_status_, context);
  }

  [[nodiscard]] InputProjectedResidualGraphBackwardWork &graph_work() noexcept {
    return graph_work_;
  }
  [[nodiscard]] const float *final_scale_gradient() const noexcept {
    return final_scale_gradient_device_.data();
  }

  [[nodiscard]] FinalNormalizedResidualGraphBackwardPublication publish() {
    require_finite(final_scale_gradient_);
    return {
        .graph = graph_work_.publish(),
        .final_normalization_scale_gradient = dtypes::OwnedTensor<float>(
            std::move(final_scale_gradient_), final_scale_shape_),
    };
  }

private:
  InputProjectedResidualGraphBackwardWork graph_work_;
  ::kamerton::configuration::TensorShape final_scale_shape_;
  std::vector<float> final_scale_gradient_;
  DeviceBuffer<float> rms_projection_;
  DeviceComputeBuffer final_residual_gradient_;
  DeviceBuffer<float> final_scale_gradient_device_;
  DeviceBuffer<float> final_scale_gradient_partials_;
  std::array<std::uint32_t, 1U> final_status_{};
};

} // namespace kamerton::hip::backend::detail::inline graph_backward_internal
