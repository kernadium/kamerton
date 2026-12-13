#include "roof_probe/errors.hpp"

#include <sstream>
#include <string>

#include "roof_probe/gpu_errors.hpp"

namespace kamerton::roof_probe {

void check_hip(const hipError_t status, const std::string_view operation) {
  if (status == hipSuccess) {
    return;
  }
  std::ostringstream message;
  message << operation << " failed: " << hipGetErrorName(status) << " ("
          << hipGetErrorString(status) << ')';
  throw ProbeError(message.str());
}

void check_hip_device_discovery(const hipError_t status,
                                const std::string_view operation) {
  if (status == hipErrorNoDevice || status == hipErrorInvalidDevice) {
    throw CapabilityRefusal(
        "gpu_device_unavailable",
        std::string(operation) +
            ": requested device unavailable during discovery");
  }
  check_hip(status, operation);
}

std::uint64_t require_device_l2_bytes(const int queried_bytes) {
  // provenance: runtime_query; no constant cache extent substitutes for HIP.
  if (queried_bytes <= 0) {
    throw CapabilityRefusal("gpu_l2_cache_unavailable",
                            "HIP reported no positive L2 cache extent");
  }
  return static_cast<std::uint64_t>(queried_bytes);
}

void check_rocblas(const rocblas_status status,
                   const std::string_view operation) {
  if (status == rocblas_status_success) {
    return;
  }
  std::ostringstream message;
  message << operation << " failed with rocBLAS status "
          << static_cast<int>(status);
  throw ProbeError(message.str());
}

} // namespace kamerton::roof_probe
