#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "../device_storage/device_compute_buffer.hpp"
#include "../device_storage/device_tensor_views.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "residual_block_state.hpp"

namespace kamerton::hip::backend::detail {

/** Device-only scratch and final gradients for one residual-block reverse. */
class DeviceResidualBlockBackwardWork final {
public:
  struct ParameterGradientDestinations final {
    std::span<float> normalization_scale;
    std::span<float> up_projection_weight;
    std::span<float> gate_projection_weight;
    std::span<float> down_projection_weight;
  };

  ~DeviceResidualBlockBackwardWork() = default;

  explicit DeviceResidualBlockBackwardWork(
      const ResidualBlockDimensions &dimensions);

  DeviceResidualBlockBackwardWork(const DeviceResidualBlockBackwardWork &) =
      delete;
  DeviceResidualBlockBackwardWork &
  operator=(const DeviceResidualBlockBackwardWork &) = delete;
  DeviceResidualBlockBackwardWork(DeviceResidualBlockBackwardWork &&) = delete;
  DeviceResidualBlockBackwardWork &
  operator=(DeviceResidualBlockBackwardWork &&) = delete;

  void execute(DeviceResidualBlockActivationCache &state,
               DeviceMatrixView result_gradient, DeviceContext &context);
  void download_residual_stream_gradient(std::span<float> result,
                                         DeviceContext &context) const;
  void download_parameter_gradients(
      const ParameterGradientDestinations &destinations,
      DeviceContext &context) const;

  [[nodiscard]] DeviceMatrixView residual_stream_gradient() const noexcept;

  /** Device parameter gradients in logical row-major order, retained for
   * a device-resident consumer. */
  struct ParameterGradientStorage final {
    const float *normalization_scale;
    const float *up_projection_weight;
    const float *gate_projection_weight;
    const float *down_projection_weight;
  };
  [[nodiscard]] ParameterGradientStorage
  parameter_gradient_storage() const noexcept;

private:
  void execute_residual(DeviceResidualBlockActivationCache &state,
                        DeviceMatrixView result_gradient,
                        DeviceContext &context);
  void execute_down_projection(DeviceResidualBlockActivationCache &state,
                               DeviceContext &context);
  void execute_gate(DeviceResidualBlockActivationCache &state,
                    DeviceContext &context);
  void
  execute_up_and_gate_projections(DeviceResidualBlockActivationCache &state,
                                  DeviceContext &context);
  void execute_normalization(DeviceResidualBlockActivationCache &state,
                             DeviceContext &context);
  void execute_final_residual(DeviceResidualBlockActivationCache &state,
                              DeviceContext &context);

  std::uint32_t model_width_;
  DeviceComputeBuffer residual_bypass_;
  DeviceComputeBuffer down_result_gradient_;
  DeviceComputeBuffer gated_gradient_;
  DeviceBuffer<float> down_weight_gradient_;
  DeviceComputeBuffer up_gradient_;
  DeviceComputeBuffer gate_gradient_;
  DeviceComputeBuffer up_normalized_gradient_;
  DeviceBuffer<float> up_weight_gradient_;
  DeviceComputeBuffer gate_normalized_gradient_;
  DeviceBuffer<float> gate_weight_gradient_;
  DeviceComputeBuffer normalized_gradient_;
  DeviceBuffer<float> rms_projection_;
  DeviceComputeBuffer rms_input_gradient_;
  DeviceBuffer<float> scale_gradient_;
  DeviceBuffer<float> scale_gradient_partials_;
  DeviceComputeBuffer residual_stream_gradient_;
};

} // namespace kamerton::hip::backend::detail
