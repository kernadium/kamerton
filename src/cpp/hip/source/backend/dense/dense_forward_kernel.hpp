#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

void launch_device_dense_bias_forward(DeviceComputeReadPointer matrix_result,
                                      DeviceVectorView bias,
                                      DeviceComputeWritePointer result,
                                      std::uint32_t batch_size,
                                      std::uint32_t output_width,
                                      std::uint32_t *nonfinite_status,
                                      hipStream_t stream);

} // namespace kamerton::hip::backend::detail
