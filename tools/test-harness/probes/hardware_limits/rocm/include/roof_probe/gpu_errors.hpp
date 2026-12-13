#pragma once

// HIP's ordinary C++ headers define __noinline__, which otherwise corrupts
// GCC 16 standard-library attributes in headers included after this boundary.
#pragma push_macro("__noinline__")
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#pragma pop_macro("__noinline__")

#include <cstdint>
#include <string_view>

namespace kamerton::roof_probe {

void check_hip(hipError_t status, std::string_view operation);
void check_hip_device_discovery(hipError_t status, std::string_view operation);
[[nodiscard]] std::uint64_t require_device_l2_bytes(int queried_bytes);
void check_rocblas(rocblas_status status, std::string_view operation);

} // namespace kamerton::roof_probe
