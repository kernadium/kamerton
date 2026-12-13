#pragma once

#include <cmath>
#include <limits>

#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace kamerton::hip::kernels::detail {

[[nodiscard]] inline float require_compute_epsilon(double epsilon) {
  if (!std::isfinite(epsilon) || epsilon <= 0.0 ||
      epsilon > static_cast<double>(std::numeric_limits<float>::max())) {
    throw KernelError(
        KernelErrorCode::invalid_epsilon,
        "RMSNorm epsilon must be finite, positive, and representable in fp32");
  }
  const float compute_epsilon = static_cast<float>(epsilon);
  if (!std::isfinite(compute_epsilon) || compute_epsilon <= 0.0F) {
    throw KernelError(
        KernelErrorCode::invalid_epsilon,
        "RMSNorm epsilon must be finite, positive, and representable in fp32");
  }
  return compute_epsilon;
}

} // namespace kamerton::hip::kernels::detail
