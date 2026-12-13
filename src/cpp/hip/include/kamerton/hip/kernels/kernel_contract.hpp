#pragma once

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace kamerton::hip::kernels {

enum class KernelErrorCode : std::uint8_t {
  empty_shape,
  rank_mismatch,
  shape_mismatch,
  shared_dimension_mismatch,
  dimension_mismatch,
  invalid_epsilon,
  class_index_out_of_range,
  element_count_overflow,
  extent_overflow,
  unsupported_source_dtype,
  unsupported_destination_dtype,
  unsupported_view,
  unsupported_view_or_dtype,
};

class KernelError final : public std::runtime_error {
public:
  KernelError(KernelErrorCode code, std::string_view message);

  [[nodiscard]] KernelErrorCode code() const noexcept { return code_; }

private:
  KernelErrorCode code_;
};

[[nodiscard]] std::string_view identifier(KernelErrorCode code);

enum class ExecutionDisposition : std::uint8_t {
  direct_execution,
};

[[nodiscard]] std::string_view identifier(ExecutionDisposition disposition);

} // namespace kamerton::hip::kernels
