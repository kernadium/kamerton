#include "residual_block_backward_state.hpp"

#include <cstddef>
#include <cstdint>

#include "../hip_device/hip_device_validation.hpp"
#include "residual_block_backward_kernel.hpp"

namespace kamerton::hip::backend::detail {
namespace {

[[nodiscard]] std::size_t matrix_element_count(std::uint32_t rows,
                                               std::uint32_t columns,
                                               std::string_view role) {
  return native_extent(static_cast<std::uint64_t>(rows) * columns, role);
}

struct ProjectionBackwardOutputs final {
  DeviceComputeWritePointer input_gradient;
  float *weight_gradient;
  std::string_view input_launch_role;
  std::string_view weight_launch_role;
};
void execute_projection(DeviceComputeReadPointer input, DeviceMatrixView weight,
                        DeviceComputeReadPointer result_gradient,
                        const ProjectionBackwardOutputs &outputs,
                        ProjectionBackwardDimensions dimensions,
                        std::uint32_t *nonfinite_status,
                        DeviceContext const &context) {
  launch_device_projection_input_gradient(weight, result_gradient,
                                          outputs.input_gradient, dimensions,
                                          nonfinite_status, context);
  detail::DeviceContext::require_successful_launch(outputs.input_launch_role);
  launch_device_projection_weight_gradient(input, result_gradient,
                                           outputs.weight_gradient, dimensions,
                                           nonfinite_status, context);
  detail::DeviceContext::require_successful_launch(outputs.weight_launch_role);
}

} // namespace

DeviceResidualBlockBackwardWork::DeviceResidualBlockBackwardWork(
    const ResidualBlockDimensions &dimensions)
    : model_width_(dimensions.model_width),
      residual_bypass_(native_element_count(dimensions.residual_shape,
                                            "block residual bypass gradient"),
                       dimensions.compute_storage),
      down_result_gradient_(native_element_count(dimensions.residual_shape,
                                                 "block down result gradient"),
                            dimensions.compute_storage),
      gated_gradient_(native_element_count(dimensions.intermediate_shape,
                                           "block gated gradient"),
                      dimensions.compute_storage),
      down_weight_gradient_(matrix_element_count(dimensions.model_width,
                                                 dimensions.intermediate_width,
                                                 "block down weight gradient")),
      up_gradient_(native_element_count(dimensions.intermediate_shape,
                                        "block up gradient"),
                   dimensions.compute_storage),
      gate_gradient_(native_element_count(dimensions.intermediate_shape,
                                          "block gate gradient"),
                     dimensions.compute_storage),
      up_normalized_gradient_(
          native_element_count(dimensions.residual_shape,
                               "block up normalized gradient"),
          dimensions.compute_storage),
      up_weight_gradient_(matrix_element_count(dimensions.intermediate_width,
                                               dimensions.model_width,
                                               "block up weight gradient")),
      gate_normalized_gradient_(
          native_element_count(dimensions.residual_shape,
                               "block gate normalized gradient"),
          dimensions.compute_storage),
      gate_weight_gradient_(matrix_element_count(dimensions.intermediate_width,
                                                 dimensions.model_width,
                                                 "block gate weight gradient")),
      normalized_gradient_(native_element_count(dimensions.residual_shape,
                                                "block normalized gradient"),
                           dimensions.compute_storage),
      rms_projection_(dimensions.rows),
      rms_input_gradient_(native_element_count(dimensions.residual_shape,
                                               "block RMS input gradient"),
                          dimensions.compute_storage),
      scale_gradient_(dimensions.model_width),
      scale_gradient_partials_(matrix_element_count(
          device_rms_scale_gradient_split_count(dimensions.rows),
          dimensions.model_width, "block RMS scale-gradient partials")),
      residual_stream_gradient_(
          native_element_count(dimensions.residual_shape,
                               "block residual-stream gradient"),
          dimensions.compute_storage) {}

void DeviceResidualBlockBackwardWork::execute(
    DeviceResidualBlockActivationCache &state, DeviceMatrixView result_gradient,
    DeviceContext &context) {
  state.reset_nonfinite_status(context);
  execute_residual(state, result_gradient, context);
  execute_down_projection(state, context);
  execute_gate(state, context);
  execute_up_and_gate_projections(state, context);
  execute_normalization(state, context);
  execute_final_residual(state, context);
}

void DeviceResidualBlockBackwardWork::download_residual_stream_gradient(
    std::span<float> result, DeviceContext &context) const {
  residual_stream_gradient_.download(result, context.stream());
}

void DeviceResidualBlockBackwardWork::download_parameter_gradients(
    const ParameterGradientDestinations &destinations,
    DeviceContext &context) const {
  scale_gradient_.download(destinations.normalization_scale, context.stream());
  up_weight_gradient_.download(destinations.up_projection_weight,
                               context.stream());
  gate_weight_gradient_.download(destinations.gate_projection_weight,
                                 context.stream());
  down_weight_gradient_.download(destinations.down_projection_weight,
                                 context.stream());
}

DeviceResidualBlockBackwardWork::ParameterGradientStorage
DeviceResidualBlockBackwardWork::parameter_gradient_storage() const noexcept {
  return {
      .normalization_scale = scale_gradient_.data(),
      .up_projection_weight = up_weight_gradient_.data(),
      .gate_projection_weight = gate_weight_gradient_.data(),
      .down_projection_weight = down_weight_gradient_.data(),
  };
}

DeviceMatrixView
DeviceResidualBlockBackwardWork::residual_stream_gradient() const noexcept {
  return contiguous_device_matrix_view(residual_stream_gradient_.data(),
                                       model_width_);
}

void DeviceResidualBlockBackwardWork::execute_residual(
    DeviceResidualBlockActivationCache &state, DeviceMatrixView result_gradient,
    DeviceContext &context) {
  const auto &dimensions = state.dimensions();
  launch_device_residual_backward(result_gradient, residual_bypass_.data(),
                                  down_result_gradient_.data(), dimensions.rows,
                                  dimensions.model_width,
                                  state.nonfinite_status(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block residual-backward launch");
}

void DeviceResidualBlockBackwardWork::execute_down_projection(
    DeviceResidualBlockActivationCache &state, DeviceContext &context) {
  const auto &dimensions = state.dimensions();
  const auto &parameters = state.parameters();
  execute_projection(
      state.gated_activation(), parameters.down_projection_weight,
      down_result_gradient_.data(),
      {
          .input_gradient = gated_gradient_.data(),
          .weight_gradient = down_weight_gradient_.data(),
          .input_launch_role =
              "ordinary residual-block down-projection input-gradient launch",
          .weight_launch_role =
              "ordinary residual-block down-projection weight-gradient launch",
      },
      {
          .rows = dimensions.rows,
          .input_width = dimensions.intermediate_width,
          .output_width = dimensions.model_width,
      },
      state.nonfinite_status(), context);
}

void DeviceResidualBlockBackwardWork::execute_gate(
    DeviceResidualBlockActivationCache &state, DeviceContext &context) {
  const auto &dimensions = state.dimensions();
  launch_device_swiglu_backward(state.up_projection(), state.gate_projection(),
                                gated_gradient_.data(), up_gradient_.data(),
                                gate_gradient_.data(), dimensions.rows,
                                dimensions.intermediate_width,
                                state.nonfinite_status(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block SwiGLU-backward launch");
}

void DeviceResidualBlockBackwardWork::execute_up_and_gate_projections(
    DeviceResidualBlockActivationCache &state, DeviceContext &context) {
  const auto &dimensions = state.dimensions();
  const auto &parameters = state.parameters();
  const auto reverse_expansion = [&](DeviceMatrixView weight,
                                     DeviceComputeReadPointer result_gradient,
                                     const ProjectionBackwardOutputs &outputs) {
    execute_projection(state.normalized(), weight, result_gradient, outputs,
                       {
                           .rows = dimensions.rows,
                           .input_width = dimensions.model_width,
                           .output_width = dimensions.intermediate_width,
                       },
                       state.nonfinite_status(), context);
  };
  reverse_expansion(
      parameters.up_projection_weight, up_gradient_.data(),
      {
          .input_gradient = up_normalized_gradient_.data(),
          .weight_gradient = up_weight_gradient_.data(),
          .input_launch_role =
              "ordinary residual-block up-projection input-gradient launch",
          .weight_launch_role =
              "ordinary residual-block up-projection weight-gradient launch",
      });
  reverse_expansion(
      parameters.gate_projection_weight, gate_gradient_.data(),
      {
          .input_gradient = gate_normalized_gradient_.data(),
          .weight_gradient = gate_weight_gradient_.data(),
          .input_launch_role =
              "ordinary residual-block gate-projection input-gradient launch",
          .weight_launch_role =
              "ordinary residual-block gate-projection weight-gradient launch",
      });
  launch_device_gradient_add(
      up_normalized_gradient_.data(), gate_normalized_gradient_.data(),
      normalized_gradient_.data(), dimensions.rows, dimensions.model_width,
      status_mask(NonFiniteDeviceStatusBit::normalized_gradient_nonfinite),
      state.nonfinite_status(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block normalized-gradient add launch");
}

void DeviceResidualBlockBackwardWork::execute_normalization(
    DeviceResidualBlockActivationCache &state, DeviceContext &context) {
  const auto &dimensions = state.dimensions();
  const auto residual = state.residual_stream();
  const auto scale = state.parameters().normalization_scale;
  const DeviceMatrixView normalized_gradient{
      .values = normalized_gradient_.data(),
      .offset = 0U,
      .row_stride = dimensions.model_width,
      .column_stride = 1U,
  };
  launch_device_rms_projection(residual, scale, normalized_gradient,
                               rms_projection_.data(), dimensions.rows,
                               dimensions.model_width, state.nonfinite_status(),
                               context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block RMS projection launch");
  launch_device_rms_input_gradient(
      residual, scale, normalized_gradient, state.inverse_root_mean_square(),
      rms_projection_.data(), rms_input_gradient_.data(), dimensions.rows,
      dimensions.model_width, state.nonfinite_status(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block RMS input-gradient launch");
  launch_device_rms_scale_gradient(
      residual, normalized_gradient, state.inverse_root_mean_square(),
      {
          .scale_gradient = scale_gradient_.data(),
          .partials = scale_gradient_partials_.data(),
      },
      dimensions.rows, dimensions.model_width, state.nonfinite_status(),
      context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block RMS scale-gradient launch");
}

void DeviceResidualBlockBackwardWork::execute_final_residual(
    DeviceResidualBlockActivationCache &state, DeviceContext &context) {
  const auto &dimensions = state.dimensions();
  launch_device_gradient_add(
      residual_bypass_.data(), rms_input_gradient_.data(),
      residual_stream_gradient_.data(), dimensions.rows, dimensions.model_width,
      status_mask(NonFiniteDeviceStatusBit::final_residual_gradient_nonfinite),
      state.nonfinite_status(), context.stream());
  detail::DeviceContext::require_successful_launch(
      "ordinary residual-block final residual-gradient launch");
}

} // namespace kamerton::hip::backend::detail
