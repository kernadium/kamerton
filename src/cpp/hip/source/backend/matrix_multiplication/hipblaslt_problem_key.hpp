#pragma once

#include <cstdint>
#include <limits>

#include "hipblaslt_matrix_route.hpp"

namespace kamerton::hip::backend::detail {

[[nodiscard]] inline std::int64_t
checked_provider_leading_dimension(std::uint64_t value) {
  if (value >
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "result leading dimension exceeds hipBLASLt");
  }
  return static_cast<std::int64_t>(value);
}

/** Provider descriptors describe physical storage, not operand contents. The
 * device/stream and BF16-input/FP32-compute policy belong to their owning
 * prepared-product collection. Bias is different: its address is retained
 * inside the vendor descriptor, so changing it requires another preparation.
 */
struct HipBlasLtOperandLayout final {
  ProviderOperation operation;
  std::uint64_t stored_rows;
  std::uint64_t stored_columns;
  std::int64_t leading_dimension;
  bool operator==(const HipBlasLtOperandLayout &) const = default;
};

struct HipBlasLtProblemKey final {
  HipBlasLtOperandLayout left;
  HipBlasLtOperandLayout right;
  std::uint64_t output_rows;
  std::uint64_t output_columns;
  std::uint64_t shared_dimension;
  ProviderResultType result_type;
  const std::uint16_t *bias;
  bool operator==(const HipBlasLtProblemKey &) const = default;
};

[[nodiscard]] constexpr HipBlasLtOperandLayout
operand_layout(const HipBlasLtOperand &operand) noexcept {
  return {
      .operation = operand.operation,
      .stored_rows = operand.stored_rows,
      .stored_columns = operand.stored_columns,
      .leading_dimension = operand.leading_dimension,
  };
}

[[nodiscard]] constexpr HipBlasLtProblemKey
matrix_problem_key(const HipBlasLtMatrixProduct &original) noexcept {
  const auto product = scalar_equivalent_provider_product(original);
  return {
      .left = operand_layout(product.left),
      .right = operand_layout(product.right),
      .output_rows = product.output_rows,
      .output_columns = product.output_columns,
      .shared_dimension = product.shared_dimension,
      .result_type = product.result_type,
      .bias = product.bias,
  };
}

} // namespace kamerton::hip::backend::detail
