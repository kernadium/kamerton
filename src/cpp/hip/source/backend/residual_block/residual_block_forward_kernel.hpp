#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

void launch_device_silu_forward(DeviceComputeReadPointer gate_projection,
                                DeviceComputeWritePointer silu_gate,
                                std::uint32_t rows, std::uint32_t columns,
                                std::uint32_t *nonfinite_status,
                                hipStream_t stream);

void launch_device_swiglu_forward(DeviceComputeReadPointer up_projection,
                                  DeviceComputeReadPointer gate_projection,
                                  DeviceComputeWritePointer gated_activation,
                                  std::uint32_t rows, std::uint32_t columns,
                                  std::uint32_t *nonfinite_status,
                                  hipStream_t stream);

void launch_device_residual_forward(
    DeviceComputeReadPointer residual_stream, std::uint64_t residual_offset,
    std::uint64_t residual_row_stride, std::uint64_t residual_column_stride,
    DeviceComputeReadPointer down_projection,
    DeviceComputeWritePointer next_residual_stream, std::uint32_t rows,
    std::uint32_t width, std::uint32_t *nonfinite_status, hipStream_t stream);

} // namespace kamerton::hip::backend::detail
