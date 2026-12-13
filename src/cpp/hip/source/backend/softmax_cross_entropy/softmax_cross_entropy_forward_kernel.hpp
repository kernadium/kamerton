#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

void launch_device_softmax_cross_entropy_forward(
    DeviceMatrixView logits, DeviceUInt32VectorView class_index,
    float *softmax_probability, float *loss, std::uint64_t batch_size,
    std::uint64_t output_width, std::uint32_t *nonfinite_status,
    hipStream_t stream);

} // namespace kamerton::hip::backend::detail
