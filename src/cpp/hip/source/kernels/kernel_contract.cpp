#include "kamerton/hip/kernels/kernel_contract.hpp"

#include <stdexcept>
#include <string>

namespace kamerton::hip::kernels {

KernelError::KernelError(KernelErrorCode code, std::string_view message)
    : std::runtime_error(std::string(message)), code_(code) {
  static_cast<void>(identifier(code));
}

std::string_view identifier(KernelErrorCode code) {
  switch (code) {
  case KernelErrorCode::empty_shape:
    return "empty_shape";
  case KernelErrorCode::rank_mismatch:
    return "rank_mismatch";
  case KernelErrorCode::shape_mismatch:
    return "shape_mismatch";
  case KernelErrorCode::shared_dimension_mismatch:
    return "shared_dimension_mismatch";
  case KernelErrorCode::dimension_mismatch:
    return "dimension_mismatch";
  case KernelErrorCode::invalid_epsilon:
    return "invalid_epsilon";
  case KernelErrorCode::class_index_out_of_range:
    return "class_index_out_of_range";
  case KernelErrorCode::element_count_overflow:
    return "element_count_overflow";
  case KernelErrorCode::extent_overflow:
    return "extent_overflow";
  case KernelErrorCode::unsupported_source_dtype:
    return "unsupported_source_dtype";
  case KernelErrorCode::unsupported_destination_dtype:
    return "unsupported_destination_dtype";
  case KernelErrorCode::unsupported_view:
    return "unsupported_view";
  case KernelErrorCode::unsupported_view_or_dtype:
    return "unsupported_view_or_dtype";
  }
  throw std::invalid_argument("kernel error code is outside the registry");
}

std::string_view identifier(ExecutionDisposition disposition) {
  if (disposition == ExecutionDisposition::direct_execution) {
    return "direct_execution";
  }
  throw std::invalid_argument("execution disposition is outside the registry");
}

} // namespace kamerton::hip::kernels
