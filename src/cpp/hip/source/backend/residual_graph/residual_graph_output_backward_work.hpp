#pragma once

#include "residual_graph_backward_work.hpp"
#include "residual_graph_forward_internal.hpp"

// The output-head and output-projected reverse work of the residual-graph
// backward route. Every member is defined in-class, as before the split.

namespace kamerton::hip::backend::detail::inline graph_backward_internal {

struct OutputHeadBackwardPublication final {
  dtypes::OwnedTensor<float> output_projection_weight_gradient;
  std::optional<dtypes::OwnedTensor<float>> output_projection_bias_gradient;
};

/** Device-only conditional output-head reverse at the final-normalized seam. */
class OutputHeadBackwardWork final {
public:
  ~OutputHeadBackwardWork() = default;

  explicit OutputHeadBackwardWork(
      DeviceOutputProjectedResidualGraphForwardState &state)
      : model_width_(state.model_width()),
        weight_shape_(
            std::array<std::uint64_t, 2U>{state.output_width(), model_width_}),
        bias_shape_(std::array<std::uint64_t, 1U>{state.output_width()}),
        weight_gradient_(
            element_count(weight_shape_, "output-head weight gradient")),
        final_normalized_gradient_device_(
            native_extent(static_cast<std::uint64_t>(state.rows()) *
                              model_width_,
                          "output-head final-normalized gradient"),
            state.output().storage()),
        weight_gradient_device_(weight_gradient_.size()) {
    if (state.uses_bias()) {
      bias_gradient_.emplace(
          element_count(bias_shape_, "output-head bias gradient"));
      bias_gradient_device_.emplace(bias_gradient_->size());
    }
  }

  OutputHeadBackwardWork(const OutputHeadBackwardWork &) = delete;
  OutputHeadBackwardWork &operator=(const OutputHeadBackwardWork &) = delete;
  OutputHeadBackwardWork(OutputHeadBackwardWork &&) = delete;
  OutputHeadBackwardWork &operator=(OutputHeadBackwardWork &&) = delete;

  void execute(DeviceOutputProjectedResidualGraphForwardState &state,
               DeviceMatrixView result_gradient, DeviceContext &context) {
    state.reset_nonfinite_status(context);
    const DeviceMatrixView final_normalized = contiguous_device_matrix_view(
        state.graph().normalized(), state.model_width());
    float *bias_gradient = nullptr;
    if (state.uses_bias()) {
      if (!bias_gradient_device_.has_value()) {
        throw DeviceBackendError(
            DeviceBackendErrorCode::invalid_extent,
            "output-head bias gradient storage is missing");
      }
      bias_gradient = bias_gradient_device_->data();
    }
    launch_device_matrix_multiplication(
        result_gradient, state.weight(),
        final_normalized_gradient_device_.data(), state.rows(),
        state.model_width(), state.output_width(), state.nonfinite_status(),
        context);
    detail::DeviceContext::require_successful_launch(
        "ordinary output-head final-normalized-gradient matrix launch");
    launch_device_matrix_multiplication(
        transpose_device_matrix_view(result_gradient), final_normalized,
        weight_gradient_device_.data(), state.output_width(),
        state.model_width(), state.rows(), state.nonfinite_status(), context);
    detail::DeviceContext::require_successful_launch(
        "ordinary output-head weight-gradient matrix launch");
    if (bias_gradient != nullptr) {
      launch_device_dense_bias_gradient(
          result_gradient, bias_gradient, state.rows(), state.output_width(),
          state.nonfinite_status(), context.stream());
      detail::DeviceContext::require_successful_launch(
          "ordinary output-head bias-gradient launch");
    }
  }

  void download(DeviceOutputProjectedResidualGraphForwardState &state,
                DeviceContext &context) {
    weight_gradient_device_.download(weight_gradient_, context.stream());
    if (bias_gradient_.has_value()) {
      if (!bias_gradient_device_.has_value()) {
        throw DeviceBackendError(
            DeviceBackendErrorCode::invalid_extent,
            "output-head bias gradient storage is missing");
      }
      bias_gradient_device_->download(*bias_gradient_, context.stream());
    }
    state.download_nonfinite_status(output_status_, context);
  }

  void require_clean_status() const {
    require_clean_nonfinite_device_status(output_status_.front());
  }

  void download_status(DeviceOutputProjectedResidualGraphForwardState &state,
                       DeviceContext &context) {
    state.download_nonfinite_status(output_status_, context);
  }

  [[nodiscard]] const float *weight_gradient() const noexcept {
    return weight_gradient_device_.data();
  }
  [[nodiscard]] const float *bias_gradient() const noexcept {
    return bias_gradient_device_.has_value() ? bias_gradient_device_->data()
                                             : nullptr;
  }

  [[nodiscard]] DeviceMatrixView final_normalized_gradient() const noexcept {
    return contiguous_device_matrix_view(
        final_normalized_gradient_device_.data(), model_width_);
  }

  [[nodiscard]] OutputHeadBackwardPublication publish() {
    require_finite(weight_gradient_);
    std::optional<dtypes::OwnedTensor<float>> bias_gradient;
    if (bias_gradient_.has_value()) {
      require_finite(*bias_gradient_);
      bias_gradient.emplace(std::move(*bias_gradient_), bias_shape_);
    }
    return {
        .output_projection_weight_gradient = dtypes::OwnedTensor<float>(
            std::move(weight_gradient_), weight_shape_),
        .output_projection_bias_gradient = std::move(bias_gradient),
    };
  }

private:
  std::uint32_t model_width_;
  ::kamerton::configuration::TensorShape weight_shape_;
  ::kamerton::configuration::TensorShape bias_shape_;
  std::vector<float> weight_gradient_;
  std::optional<std::vector<float>> bias_gradient_;
  DeviceComputeBuffer final_normalized_gradient_device_;
  DeviceBuffer<float> weight_gradient_device_;
  std::optional<DeviceBuffer<float>> bias_gradient_device_;
  std::array<std::uint32_t, 1U> output_status_{};
};

struct OutputProjectedResidualGraphBackwardPublication final {
  FinalNormalizedResidualGraphBackwardPublication graph;
  OutputHeadBackwardPublication output_head;
};

/** Complete device-only output head through raw-input reverse composition. */
class OutputProjectedResidualGraphBackwardWork final {
public:
  ~OutputProjectedResidualGraphBackwardWork() = default;

  explicit OutputProjectedResidualGraphBackwardWork(
      DeviceOutputProjectedResidualGraphForwardState &state)
      : output_head_work_(state), graph_work_(state.graph()) {}

  OutputProjectedResidualGraphBackwardWork(
      const OutputProjectedResidualGraphBackwardWork &) = delete;
  OutputProjectedResidualGraphBackwardWork &
  operator=(const OutputProjectedResidualGraphBackwardWork &) = delete;
  OutputProjectedResidualGraphBackwardWork(
      OutputProjectedResidualGraphBackwardWork &&) = delete;
  OutputProjectedResidualGraphBackwardWork &
  operator=(OutputProjectedResidualGraphBackwardWork &&) = delete;

  void execute(DeviceOutputProjectedResidualGraphForwardState &state,
               DeviceMatrixView result_gradient, DeviceContext &context) {
    output_head_work_.execute(state, result_gradient, context);
    graph_work_.execute(state.graph(),
                        output_head_work_.final_normalized_gradient(), context);
  }

  void download(DeviceOutputProjectedResidualGraphForwardState &state,
                DeviceContext &context) {
    graph_work_.download(state.graph(), context);
    output_head_work_.download(state, context);
  }

  void require_clean_status() const {
    output_head_work_.require_clean_status();
    graph_work_.require_clean_status();
  }

  void download_resident(DeviceOutputProjectedResidualGraphForwardState &state,
                         DeviceContext &context, bool publish_input = true) {
    graph_work_.download_resident(state.graph(), context, publish_input);
    output_head_work_.download_status(state, context);
  }

  [[nodiscard]] FinalNormalizedResidualGraphBackwardWork &
  graph_work() noexcept {
    return graph_work_;
  }
  [[nodiscard]] const OutputHeadBackwardWork &output_head() const noexcept {
    return output_head_work_;
  }

  [[nodiscard]] OutputProjectedResidualGraphBackwardPublication publish() {
    return {
        .graph = graph_work_.publish(),
        .output_head = output_head_work_.publish(),
    };
  }

private:
  OutputHeadBackwardWork output_head_work_;
  FinalNormalizedResidualGraphBackwardWork graph_work_;
};

} // namespace kamerton::hip::backend::detail::inline graph_backward_internal

namespace kamerton::hip::backend::detail {

/** Owns the unit seed and output gradient through completion of the reverse.
 * Allocate before taking the forward state, then enqueue on the caller's
 * stream after any prediction snapshot. */
class GraphLossOutputGradient final {
public:
  explicit GraphLossOutputGradient(DeviceGraphLossForwardState &state)
      : output_shape_(std::array<std::uint64_t, 2U>{
            state.graph().rows(),
            state.graph().output_width(),
        }),
        output_gradient_device_(
            element_count(output_shape_, "graph loss output gradient"),
            state.graph().output().storage()) {}

  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  output_shape() const noexcept {
    return output_shape_;
  }

  void reverse(DeviceGraphLossForwardState &state,
               OutputProjectedResidualGraphBackwardWork &work,
               DeviceContext &context) {
    unit_loss_gradient_device_.upload(unit_loss_gradient, context.stream());
    state.execute_backward(unit_loss_gradient_device_.data(),
                           output_gradient_device_.data(), context);
    work.execute(state.graph(),
                 contiguous_device_matrix_view(output_gradient_device_.data(),
                                               state.graph().output_width()),
                 context);
  }

private:
  ::kamerton::configuration::TensorShape output_shape_;
  static constexpr std::array<float, 1U> unit_loss_gradient{1.0F};
  DeviceBuffer<float> unit_loss_gradient_device_{1U};
  DeviceComputeBuffer output_gradient_device_;
};

/** Shared lifetime of borrowed parameters/gradients. A private sequence may
 * reuse this work only once all borrows have completed and been released. */
struct ResidentGraphLossOwner final {
  std::unique_ptr<DeviceGraphLossForwardState> forward;
  std::unique_ptr<OutputProjectedResidualGraphBackwardWork> backward;
  std::optional<PreparedGraphLoss> prepared;
};

} // namespace kamerton::hip::backend::detail
