#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

void launch_device_mean_squared_error_forward(DeviceTensorView prediction,
                                              DeviceTensorView target,
                                              std::uint64_t element_count,
                                              float *loss,
                                              std::uint32_t *nonfinite_status,
                                              hipStream_t stream);

void launch_device_mean_squared_error_backward(
    DeviceTensorView prediction, DeviceTensorView target,
    DeviceTensorView loss_gradient, std::uint64_t element_count,
    DeviceComputeWritePointer prediction_gradient,
    std::uint32_t *nonfinite_status, hipStream_t stream);

} // namespace kamerton::hip::backend::detail
