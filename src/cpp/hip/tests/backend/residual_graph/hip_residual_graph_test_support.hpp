#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "../residual_block/hip_residual_block_backward_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace kamerton::hip::backend::graph_test_support {

class PositiveStrideGraph final {
public:
  PositiveStrideGraph()
      : blocks_{first_block_.parameters(), second_block_.parameters()} {}

  [[nodiscard]] DeviceResidualGraphForwardRequest request() const {
    return {
        .residual_stream = first_block_.request().residual_stream,
        .blocks = std::span<const DeviceResidualBlockParameters>(blocks_),
        .rms_epsilon = first_block_.request().rms_epsilon,
    };
  }

  [[nodiscard]] dtypes::TensorView<float> result_gradient() const {
    return first_block_.result_gradient();
  }

private:
  backward_test_support::PositiveStrideBlock first_block_;
  backward_test_support::PositiveStrideBlock second_block_;
  std::array<DeviceResidualBlockParameters, 2U> blocks_;
};

inline constexpr std::uint64_t graph_input_width = 32U;

/** Strided raw input whose projection feeds PositiveStrideGraph's residual. */
class InputProjectedPositiveStrideGraph final {
public:
  InputProjectedPositiveStrideGraph() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::uint64_t row = 0U; row < backward_test_support::block_batch_rows;
         ++row) {
      input_storage_[row * (graph_input_width + 2U)] = nan;
      input_storage_[(row * (graph_input_width + 2U)) + graph_input_width +
                     1U] = nan;
      for (std::uint64_t col = 0U; col < graph_input_width; ++col) {
        input_storage_[(row * (graph_input_width + 2U)) + 1U + col] =
            static_cast<float>(static_cast<int>((row + col) % 5U) - 2) * 0.25F;
      }
    }
    for (std::uint64_t col = 0U; col < graph_input_width; ++col) {
      for (std::uint64_t row = 0U;
           row < backward_test_support::block_model_width; ++row) {
        weight_storage_[(col * backward_test_support::block_model_width) +
                        row] =
            col == row ? 1.0F : (col % 4U == 0U ? 0.125F : 0.0F);
      }
    }
  }

  [[nodiscard]] dtypes::TensorView<float> input() const {
    return backward_test_support::offset_matrix_view(
        input_storage_, backward_test_support::block_batch_rows,
        graph_input_width, graph_input_width + 2U, 1U, 1U);
  }

  [[nodiscard]] dtypes::TensorView<float> weight() const {
    return backward_test_support::transposed_matrix_view(
        weight_storage_, backward_test_support::block_model_width,
        graph_input_width, backward_test_support::block_model_width, 0U);
  }

  [[nodiscard]] dtypes::TensorView<float> transposed_weight() const {
    return backward_test_support::offset_matrix_view(
        weight_storage_, graph_input_width,
        backward_test_support::block_model_width,
        backward_test_support::block_model_width, 1U, 0U);
  }

  [[nodiscard]] DeviceInputProjectedResidualGraphForwardRequest
  request() const {
    const DeviceResidualGraphForwardRequest residual = graph_.request();
    return {
        .input = input(),
        .input_projection_weight = weight(),
        .blocks = residual.blocks,
        .rms_epsilon = residual.rms_epsilon,
    };
  }

  [[nodiscard]] dtypes::TensorView<float> result_gradient() const {
    return graph_.result_gradient();
  }

private:
  std::array<float,
             backward_test_support::block_batch_rows *(graph_input_width + 2U)>
      input_storage_{};
  std::array<float,
             backward_test_support::block_model_width * graph_input_width>
      weight_storage_{};
  PositiveStrideGraph graph_;
};

/** The gradients a staged backward preflight refuses before consuming its
 * cache: one of the wrong shape and one holding a non-finite value. */
struct RefusedBackwardGradients final {
  dtypes::TensorView<float> wrong_shape;
  dtypes::TensorView<float> nonfinite;
};

/** The refused gradients of a staged backward whose result gradient is
 * [batch, model_width]: a [1,1] gradient and one holding an infinity. */
class RefusedResidualGradients final {
public:
  RefusedResidualGradients() {
    nonfinite_storage_.fill(1.0F);
    nonfinite_storage_[1U] = std::numeric_limits<float>::infinity();
  }

  [[nodiscard]] RefusedBackwardGradients gradients() const {
    return {
        .wrong_shape = test_support::contiguous(
            scalar_storage_, std::array<std::uint64_t, 2U>{1U, 1U}),
        .nonfinite = test_support::contiguous(
            nonfinite_storage_,
            std::array<std::uint64_t, 2U>{
                backward_test_support::block_batch_rows,
                backward_test_support::block_model_width}),
    };
  }

private:
  std::array<float, 1U> scalar_storage_{1};
  std::array<float, backward_test_support::block_batch_rows *
                        backward_test_support::block_model_width>
      nonfinite_storage_{};
};

/** Requires one operation on a foreign-device route to be refused by the
 * device binding (its error code and message), not by the route identity. */
template <typename Operation>
void require_device_binding_refusal(const Operation &operation) {
  try {
    operation();
  } catch (const DeviceBackendError &error) {
    if (error.code() ==
            DeviceBackendErrorCode::unsupported_execution_configuration &&
        std::string_view(error.what()) ==
            "HIP exemplar target or device identity differs from the runtime") {
      return;
    }
  }
  throw std::runtime_error("foreign device was not refused by its binding");
}

/** Runs one staged forward on a fresh owner, then requires a foreign-device
 * route, a foreign executor and both refused gradients to be refused while
 * the retained cache stays usable. The valid gradient then consumes the cache
 * exactly once, so a further backward finds it stale. Returns that one
 * backward. */
template <StagedResidualGraphRequest StageRequest>
[[nodiscard]] typename StagedResidualGraph<StageRequest>::BackwardResult
require_preflight_preserves_cache(
    const StageRequest &request,
    const dtypes::TensorView<float> &result_gradient,
    const RefusedBackwardGradients &refused) {
  const auto execution = test_support::bf16_device_execution();
  const auto wrong_device = test_support::wrong_gpu_device_execution();
  HipDeviceExecutor owner;
  HipDeviceExecutor foreign_executor;
  auto forward = owner.staged_graph_forward(request, execution);
  require_device_binding_refusal([&] {
    static_cast<void>(
        owner.staged_graph_backward(forward, result_gradient, wrong_device));
  });
  test_support::require_backend_error(
      [&] {
        static_cast<void>(foreign_executor.staged_graph_backward(
            forward, result_gradient, execution));
      },
      DeviceBackendErrorCode::stale_or_missing_activation_cache);
  test_support::require_kernel_error(
      [&] {
        static_cast<void>(owner.staged_graph_backward(
            forward, refused.wrong_shape, execution));
      },
      kernels::KernelErrorCode::dimension_mismatch);
  test_support::require_nonfinite_error([&] {
    static_cast<void>(
        owner.staged_graph_backward(forward, refused.nonfinite, execution));
  });
  auto result =
      owner.staged_graph_backward(forward, result_gradient, execution);
  test_support::require_backend_error(
      [&] {
        static_cast<void>(
            owner.staged_graph_backward(forward, result_gradient, execution));
      },
      DeviceBackendErrorCode::stale_or_missing_activation_cache);
  return result;
}

/** One valid two-block input-projected residual graph paired with a default
 * [3,model_width] biased output head for preflight and refusal fixtures. */
class PositiveStrideOutputHeadFixture final {
public:
  PositiveStrideOutputHeadFixture() {
    scale_storage_.fill(1.0F);
    weight_storage_.fill(0.0F);
    weight_storage_[0U] = 1.0F;
    weight_storage_[backward_test_support::block_model_width + 1U] = 1.0F;
    weight_storage_[2U * backward_test_support::block_model_width] = 0.5F;
    weight_storage_[(2U * backward_test_support::block_model_width) + 1U] =
        -0.5F;
  }

  [[nodiscard]] dtypes::TensorView<float> scale() const {
    return test_support::contiguous(scale_storage_,
                                    {backward_test_support::block_model_width});
  }

  [[nodiscard]] dtypes::TensorView<float> weight() const {
    return test_support::contiguous(
        weight_storage_, {3U, backward_test_support::block_model_width});
  }

  [[nodiscard]] dtypes::TensorView<float> bias() const {
    return test_support::contiguous(bias_storage_, {3U});
  }

  [[nodiscard]] backend::DeviceFinalNormalizedResidualGraphForwardRequest
  final_normalized_request(const dtypes::TensorView<float> &final_scale) const {
    return {
        .graph = graph_.request(),
        .final_normalization_scale = final_scale,
    };
  }

  [[nodiscard]] backend::DeviceOutputProjectedResidualGraphForwardRequest
  output_projected_request(
      const dtypes::TensorView<float> &output_weight,
      std::optional<dtypes::TensorView<float>> output_bias) const {
    return {
        .graph = final_normalized_request(scale()),
        .output_projection_weight = output_weight,
        .output_projection_bias = output_bias,
    };
  }

  [[nodiscard]] backend::DeviceOutputProjectedResidualGraphForwardRequest
  output_projected_request() const {
    return output_projected_request(weight(), bias());
  }

private:
  InputProjectedPositiveStrideGraph graph_;
  std::array<float, backward_test_support::block_model_width> scale_storage_{};
  std::array<float, 3U * backward_test_support::block_model_width>
      weight_storage_{};
  std::array<float, 3U> bias_storage_{0.25F, -0.5F, 0.75F};
};

/** One-element zero-block residual graph components for overflow refusal
 * fixtures. */
class ScalarResidualGraphFixture final {
public:
  ScalarResidualGraphFixture()
      : zero_blocks_{test_support::uniform_residual_block(
            scalar_block_.one_scale(), scalar_block_.zero_matrix())} {}

  [[nodiscard]] const test_support::OverflowScalarBlockFixture &scalar() const {
    return scalar_block_;
  }

  [[nodiscard]] backend::DeviceInputProjectedResidualGraphForwardRequest
  zero_graph(const dtypes::TensorView<float> &input,
             const dtypes::TensorView<float> &input_weight) const {
    return {
        .input = input,
        .input_projection_weight = input_weight,
        .blocks = std::span<const backend::DeviceResidualBlockParameters>(
            zero_blocks_),
        .rms_epsilon = 1.0,
    };
  }

  [[nodiscard]] backend::DeviceOutputProjectedResidualGraphForwardRequest
  output_head_request(
      const backend::DeviceInputProjectedResidualGraphForwardRequest &prefix,
      const dtypes::TensorView<float> &final_scale,
      const dtypes::TensorView<float> &output_weight,
      std::optional<dtypes::TensorView<float>> output_bias) const {
    return {
        .graph = {.graph = prefix, .final_normalization_scale = final_scale},
        .output_projection_weight = output_weight,
        .output_projection_bias = output_bias,
    };
  }

private:
  test_support::OverflowScalarBlockFixture scalar_block_;
  std::array<backend::DeviceResidualBlockParameters, 1U> zero_blocks_;
};

/** Requires one staged forward-backward cache pair to overflow on the device,
 * refuse publication, and leave the cache consumed. */
template <StagedResidualGraphRequest StageRequest>
void require_overflow_consumes_cache(
    const StageRequest &request,
    const dtypes::TensorView<float> &overflowing_gradient) {
  test_support::require_overflow_consumes_cache(
      [&](auto &executor, const auto &execution) {
        return executor.staged_graph_forward(request, execution);
      },
      [&](auto &executor, auto &forward, const auto &execution) {
        return executor.staged_graph_backward(forward, overflowing_gradient,
                                              execution);
      });
}

/** Requires one staged forward to refuse its request through its non-finite
 * device status before publishing anything. */
template <StagedResidualGraphRequest StageRequest>
void require_nonfinite_forward(const StageRequest &request) {
  const auto execution = test_support::bf16_device_execution();
  test_support::require_nonfinite_error([&] {
    static_cast<void>(test_support::device_executor().staged_graph_forward(
        request, execution));
  });
}

} // namespace kamerton::hip::backend::graph_test_support
