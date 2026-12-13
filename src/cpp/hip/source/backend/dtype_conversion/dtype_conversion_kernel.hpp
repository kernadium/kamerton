#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "../device_storage/device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

void launch_device_dtype_conversion(DeviceTensorView source,
                                    std::uint64_t element_count, float *result,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream);

/** fp32 source to one bf16 round-to-nearest-even store per element. */
void launch_device_bf16_dtype_conversion(DeviceTensorView source,
                                         std::uint64_t element_count,
                                         std::uint16_t *result,
                                         std::uint32_t *nonfinite_status,
                                         hipStream_t stream);

/** bf16 source to the identical bf16 code (the bf16 route's same-dtype
 * conversion), with the same execution nonfinite status. */
void launch_device_bf16_dtype_copy(DeviceBf16TensorView source,
                                   std::uint64_t element_count,
                                   std::uint16_t *result,
                                   std::uint32_t *nonfinite_status,
                                   hipStream_t stream);

/** Read-only finite scan over contiguous bf16 codes using alignment-guarded
 * 128-bit vector loads with scalar tail and unaligned fallback. */
void launch_device_bf16_finite_scan(const std::uint16_t *codes,
                                    std::uint64_t element_count,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream);

/** Read-only finite scan over contiguous fp32 values using alignment-guarded
 * 128-bit vector loads with scalar tail and unaligned fallback. */
void launch_device_fp32_finite_scan(const float *values,
                                    std::uint64_t element_count,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream);

} // namespace kamerton::hip::backend::detail
