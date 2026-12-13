#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace kamerton::hip::kernels {

struct DenseForwardOperands final {
  std::reference_wrapper<const contracts::TensorViewDescriptor> input;
  std::reference_wrapper<const contracts::TensorViewDescriptor> weight;
  std::reference_wrapper<const contracts::TensorViewDescriptor> bias;
};

void require_dense_forward_shapes(const DenseForwardOperands &operands);

} // namespace kamerton::hip::kernels

namespace kamerton::hip::kernels::detail {

template <typename Element> struct NumericStorage;

template <> struct NumericStorage<float> final {
  [[nodiscard]] static float load(float value) {
    dtypes::validate_finite(std::bit_cast<std::uint32_t>(value),
                            dtypes::Binary32Bits{});
    return value;
  }

  [[nodiscard]] static float store(float value) {
    dtypes::validate_finite(std::bit_cast<std::uint32_t>(value),
                            dtypes::Binary32Bits{});
    return value;
  }

  [[nodiscard]] static constexpr configuration::NumericDataType data_type() {
    return configuration::NumericDataType::fp32;
  }
};

template <> struct NumericStorage<dtypes::BFloat16> final {
  [[nodiscard]] static float load(dtypes::BFloat16 value) {
    dtypes::validate_finite(value.bits(), dtypes::BFloat16Bits{});
    return std::bit_cast<float>(static_cast<std::uint32_t>(value.bits())
                                << 16U);
  }

  [[nodiscard]] static dtypes::BFloat16 store(float value) {
    dtypes::validate_finite(std::bit_cast<std::uint32_t>(value),
                            dtypes::Binary32Bits{});
    const double exact_source = static_cast<double>(value);
    const auto source_bits = std::bit_cast<std::uint64_t>(exact_source);
    return dtypes::BFloat16::from_bits(
        dtypes::convert_scalar(source_bits, dtypes::BFloat16Bits{}));
  }

  [[nodiscard]] static constexpr configuration::NumericDataType data_type() {
    return configuration::NumericDataType::bf16;
  }
};

template <typename Element>
void require_execution_profile(
    const configuration::ExecutionConfiguration &execution_configuration) {
  const auto expected = NumericStorage<Element>::data_type();
  if (execution_configuration.data_types().compute != expected ||
      execution_configuration.data_types().storage != expected ||
      execution_configuration.data_types().accumulation !=
          configuration::NumericDataType::fp32) {
    throw KernelError(
        KernelErrorCode::unsupported_view_or_dtype,
        "kernel storage and fp32 accumulation must match the resolved route");
  }
}

inline void require_rank(const contracts::TensorViewDescriptor &descriptor,
                         std::uint8_t expected_rank, std::string_view role) {
  if (descriptor.shape().rank() != expected_rank) {
    throw KernelError(KernelErrorCode::rank_mismatch,
                      std::string(role) + " has the wrong rank");
  }
}

[[nodiscard]] inline std::size_t
native_element_count(const ::kamerton::configuration::TensorShape &shape) {
  if (shape.checked_element_count() >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw KernelError(KernelErrorCode::extent_overflow,
                      "kernel result extent exceeds native size");
  }
  return static_cast<std::size_t>(shape.checked_element_count());
}

[[nodiscard]] inline ::kamerton::configuration::TensorShape
matrix_shape(std::uint64_t rows, std::uint64_t columns) {
  try {
    return ::kamerton::configuration::TensorShape(
        std::array<std::uint64_t, 2U>{rows, columns});
  } catch (const std::overflow_error &) {
    throw KernelError(KernelErrorCode::extent_overflow,
                      "kernel matrix shape overflows u64");
  }
}

struct MatrixProductOperands final {
  std::reference_wrapper<const contracts::TensorViewDescriptor> left;
  std::reference_wrapper<const contracts::TensorViewDescriptor> right;
};

struct ProductExtent final {
  std::uint64_t output_rows = 0U;
  std::uint64_t output_columns = 0U;
  std::uint64_t shared_dimension = 0U;
  ::kamerton::configuration::TensorShape result_shape;
};

/** Logical matrix product geometry, independent of dtype and storage layout. */
[[nodiscard]] inline ProductExtent
require_matrix_product_extent(const MatrixProductOperands &operands) {
  require_rank(operands.left, 2U, "matrix left operand");
  require_rank(operands.right, 2U, "matrix right operand");
  const auto &left = operands.left.get().shape();
  const auto &right = operands.right.get().shape();
  const auto output_rows = left.dimension(0U);
  const auto shared_dimension = left.dimension(1U);
  const auto output_columns = right.dimension(1U);
  if (shared_dimension != right.dimension(0U)) {
    throw KernelError(KernelErrorCode::shared_dimension_mismatch,
                      "matrix shared dimensions differ");
  }
  return {
      .output_rows = output_rows,
      .output_columns = output_columns,
      .shared_dimension = shared_dimension,
      .result_shape = matrix_shape(output_rows, output_columns),
  };
}

template <typename Operation>
void for_each_logical_index(const ::kamerton::configuration::TensorShape &shape,
                            const Operation &operation) {
  dtypes::for_each_logical_index(shape, native_element_count(shape), operation);
}

[[nodiscard]] inline bool
same_shape(const ::kamerton::configuration::TensorShape &left,
           const ::kamerton::configuration::TensorShape &right) {
  return left == right;
}

inline void
require_same_shape(const ::kamerton::configuration::TensorShape &expected,
                   const ::kamerton::configuration::TensorShape &actual,
                   KernelErrorCode error_code, std::string_view error_message) {
  if (!same_shape(expected, actual)) {
    throw KernelError(error_code, error_message);
  }
}

/** Loads one finite rank-two view value into the fp32 evaluation dtype. */
template <typename Element>
[[nodiscard]] float load_matrix_value(const dtypes::TensorView<Element> &matrix,
                                      std::uint64_t row, std::uint64_t column) {
  const std::array<std::uint64_t, 2U> index{row, column};
  return NumericStorage<Element>::load(matrix.value_at(index));
}

/** Loads one finite rank-one view value into the fp32 evaluation dtype. */
template <typename Element>
[[nodiscard]] float load_vector_value(const dtypes::TensorView<Element> &vector,
                                      std::uint64_t position) {
  const std::array<std::uint64_t, 1U> index{position};
  return NumericStorage<Element>::load(vector.value_at(index));
}

/** Loads one finite rank-zero fp32 view value. */
[[nodiscard]] inline float
load_scalar_value(const dtypes::TensorView<float> &scalar) {
  const std::array<std::uint64_t, 0U> index{};
  return NumericStorage<float>::load(scalar.value_at(index));
}

template <typename Element>
[[nodiscard]] std::vector<Element>
allocate(const ::kamerton::configuration::TensorShape &shape,
         std::string_view role) {
  try {
    return std::vector<Element>(native_element_count(shape));
  } catch (const std::bad_alloc &) {
    throw KernelError(KernelErrorCode::extent_overflow,
                      std::string(role) + " cannot be allocated");
  } catch (const std::length_error &) {
    throw KernelError(KernelErrorCode::extent_overflow,
                      std::string(role) + " cannot be represented");
  }
}

/** Evaluates one FP32 value per logical index and stores it once. */
template <typename Element, typename Evaluate>
[[nodiscard]] dtypes::OwnedTensor<Element>
map_tensor_elements(const ::kamerton::configuration::TensorShape &shape,
                    std::string_view role, const Evaluate &evaluate) {
  auto result = allocate<Element>(shape, role);
  for_each_logical_index(shape, [&](std::size_t destination_index,
                                    std::span<const std::uint64_t> indices) {
    result[destination_index] =
        NumericStorage<Element>::store(evaluate(indices));
  });
  return dtypes::OwnedTensor<Element>(std::move(result), shape);
}

/** Loads two matching finite views in argument order, then evaluates one result
 * per logical index. */
template <typename Element> struct BinaryTensorInputs final {
  std::reference_wrapper<const dtypes::TensorView<Element>> left;
  std::reference_wrapper<const dtypes::TensorView<Element>> right;
};

template <typename Element, typename Evaluate>
[[nodiscard]] auto map_tensor_elements_binary(
    const ::kamerton::configuration::TensorShape &shape, std::string_view role,
    const BinaryTensorInputs<Element> &inputs, const Evaluate &evaluate) {
  return map_tensor_elements<Element>(shape, role, [&](auto indices) {
    const float left_value =
        NumericStorage<Element>::load(inputs.left.get().value_at(indices));
    const float right_value =
        NumericStorage<Element>::load(inputs.right.get().value_at(indices));
    return evaluate(left_value, right_value);
  });
}

template <typename Element, typename Evaluate>
[[nodiscard]] auto map_checked_tensor_elements_binary(
    std::string_view role, const BinaryTensorInputs<Element> &inputs,
    const configuration::ExecutionConfiguration &execution_configuration,
    KernelErrorCode shape_error_code, std::string_view shape_error,
    const Evaluate &evaluate) {
  const auto &shape = inputs.left.get().descriptor().shape();
  require_same_shape(shape, inputs.right.get().descriptor().shape(),
                     shape_error_code, shape_error);
  require_execution_profile<Element>(execution_configuration);
  return map_tensor_elements_binary<Element>(shape, role, inputs, evaluate);
}

[[nodiscard]] inline std::size_t index_two_dimensional(std::uint64_t row,
                                                       std::uint64_t column,
                                                       std::uint64_t columns) {
  if (row > (std::numeric_limits<std::uint64_t>::max() - column) / columns) {
    throw KernelError(KernelErrorCode::extent_overflow,
                      "kernel result index overflows u64");
  }
  const std::uint64_t index = (row * columns) + column;
  if (index >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw KernelError(KernelErrorCode::extent_overflow,
                      "kernel result index exceeds native size");
  }
  return static_cast<std::size_t>(index);
}

template <typename Term>
[[nodiscard]] float ascending_sum(std::uint64_t count, const Term &term) {
  float sum = 0.0F;
  for (std::uint64_t index = 0U; index < count; ++index) {
    sum = sum + term(index);
  }
  return sum;
}

template <typename Left, typename Right>
[[nodiscard]] float dot_product(std::uint64_t count, const Left &left,
                                const Right &right) {
  return ascending_sum(
      count, [&](std::uint64_t index) { return left(index) * right(index); });
}

template <typename Element, typename Left, typename Right>
void matrix_product_into(
    std::span<Element> result,
    const ::kamerton::configuration::TensorShape &result_shape,
    std::uint64_t shared_dimension, const Left &left, const Right &right) {
  const std::uint64_t rows = result_shape.dimension(0U);
  const std::uint64_t columns = result_shape.dimension(1U);
  for (std::uint64_t row = 0U; row < rows; ++row) {
    for (std::uint64_t column = 0U; column < columns; ++column) {
      const float sum = dot_product(
          shared_dimension,
          [&](std::uint64_t shared) { return left(row, shared); },
          [&](std::uint64_t shared) { return right(shared, column); });
      result[index_two_dimensional(row, column, columns)] =
          NumericStorage<Element>::store(sum);
    }
  }
}

template <typename Element, typename Left, typename Right>
[[nodiscard]] std::vector<Element>
matrix_product(const ::kamerton::configuration::TensorShape &result_shape,
               std::uint64_t shared_dimension, const Left &left,
               const Right &right) {
  std::vector<Element> result =
      allocate<Element>(result_shape, "matrix product result");
  matrix_product_into<Element>(result, result_shape, shared_dimension, left,
                               right);
  return result;
}

} // namespace kamerton::hip::kernels::detail
