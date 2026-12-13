#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {
class DeviceContext;

void launch_device_residual_backward(
    DeviceMatrixView result_gradient,
    DeviceComputeWritePointer residual_gradient,
    DeviceComputeWritePointer down_gradient, std::uint32_t rows,
    std::uint32_t width, std::uint32_t *nonfinite_status, hipStream_t stream);

struct ProjectionBackwardDimensions final {
  std::uint32_t rows;
  std::uint32_t input_width;
  std::uint32_t output_width;
};

void launch_device_projection_input_gradient(
    DeviceMatrixView weight, DeviceComputeReadPointer result_gradient,
    DeviceComputeWritePointer input_gradient,
    ProjectionBackwardDimensions dimensions, std::uint32_t *nonfinite_status,
    const DeviceContext &context);

void launch_device_projection_weight_gradient(
    DeviceComputeReadPointer input, DeviceComputeReadPointer result_gradient,
    float *weight_gradient, ProjectionBackwardDimensions dimensions,
    std::uint32_t *nonfinite_status, const DeviceContext &context);

void launch_device_swiglu_backward(DeviceComputeReadPointer up_projection,
                                   DeviceComputeReadPointer gate_projection,
                                   DeviceComputeReadPointer result_gradient,
                                   DeviceComputeWritePointer up_gradient,
                                   DeviceComputeWritePointer gate_gradient,
                                   std::uint32_t rows, std::uint32_t width,
                                   std::uint32_t *nonfinite_status,
                                   hipStream_t stream);

void launch_device_silu_backward(DeviceComputeReadPointer gate_projection,
                                 DeviceComputeReadPointer result_gradient,
                                 DeviceComputeWritePointer gate_gradient,
                                 std::uint32_t rows, std::uint32_t width,
                                 std::uint32_t *nonfinite_status,
                                 hipStream_t stream);

void launch_device_gradient_add(DeviceComputeReadPointer left,
                                DeviceComputeReadPointer right,
                                DeviceComputeWritePointer result,
                                std::uint32_t rows, std::uint32_t width,
                                std::uint32_t status_mask,
                                std::uint32_t *nonfinite_status,
                                hipStream_t stream);

// contract: fixed-topology RMSNorm backward reductions determined solely from
// (rows, width) without floating-point atomics or device-tuned block sizes:
// - Projection folds each row into 256 ascending-stride lanes and reduces them
//   through one fixed 256-lane binary tree (matching RMSNorm forward).
// - Scale gradient partitions each column into contiguous 256-row tiles summed
//   in ascending row order, then reduces tile partials in ascending tile order.
inline constexpr std::uint32_t device_rms_backward_projection_lanes = 256U;
inline constexpr std::uint32_t device_rms_backward_scale_row_tile = 256U;
inline constexpr std::uint32_t device_rms_backward_scale_workgroup_size = 256U;

[[nodiscard]] constexpr std::uint32_t
device_rms_scale_gradient_split_count(std::uint32_t rows) noexcept {
  return rows == 0U ? 0U
                    : ((rows - 1U) / device_rms_backward_scale_row_tile) + 1U;
}

struct RmsScaleGradientOutputs final {
  float *scale_gradient = nullptr;
  float *partials = nullptr;
};

void launch_device_rms_projection(
    DeviceMatrixView residual_stream, DeviceVectorView normalization_scale,
    DeviceMatrixView result_gradient, float *projection, std::uint32_t rows,
    std::uint32_t width, std::uint32_t *nonfinite_status, hipStream_t stream);

void launch_device_rms_input_gradient(
    DeviceMatrixView residual_stream, DeviceVectorView normalization_scale,
    DeviceMatrixView result_gradient, const float *inverse_root_mean_square,
    const float *projection, DeviceComputeWritePointer input_gradient,
    std::uint32_t rows, std::uint32_t width, std::uint32_t *nonfinite_status,
    hipStream_t stream);

void launch_device_rms_scale_gradient(DeviceMatrixView residual_stream,
                                      DeviceMatrixView result_gradient,
                                      const float *inverse_root_mean_square,
                                      RmsScaleGradientOutputs outputs,
                                      std::uint32_t rows, std::uint32_t width,
                                      std::uint32_t *nonfinite_status,
                                      hipStream_t stream);

} // namespace kamerton::hip::backend::detail
