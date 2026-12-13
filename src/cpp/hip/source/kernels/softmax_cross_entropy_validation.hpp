#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace kamerton::hip::kernels::detail {

/** Refuses any class index at or above `output_width`. */
inline void validate_class_indices(
    const dtypes::TensorView<std::uint32_t> &class_index,
    std::uint64_t output_width,
    std::string_view message = "class index must be less than output width") {
  const std::uint64_t row_count =
      class_index.descriptor().shape().dimension(0U);
  for (std::uint64_t row = 0U; row < row_count; ++row) {
    const std::array<std::uint64_t, 1U> index{row};
    if (static_cast<std::uint64_t>(class_index.value_at(index)) >=
        output_width) {
      throw KernelError(KernelErrorCode::class_index_out_of_range, message);
    }
  }
}

} // namespace kamerton::hip::kernels::detail
