#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../kernels/kernel_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::hip::backend::test_support::bf16 {

using dtypes::BFloat16;

// contract: a quiet-NaN bf16 code placed only in nonlogical padding and offset
// slots; a route that reads it cannot publish a finite result.
inline constexpr std::uint16_t padding_nan_code = 0x7FC1U;

[[nodiscard]] inline configuration::ExecutionConfiguration
provider_execution() {
  return device_execution("hipblaslt", configuration::NumericDataType::bf16);
}

[[nodiscard]] inline std::vector<BFloat16>
values_of(std::span<const std::uint16_t> codes) {
  std::vector<BFloat16> values;
  values.reserve(codes.size());
  for (const std::uint16_t code : codes) {
    values.push_back(BFloat16::from_bits(code));
  }
  return values;
}

[[nodiscard]] inline std::vector<std::uint16_t>
codes_of(std::span<const BFloat16> values) {
  std::vector<std::uint16_t> codes;
  codes.reserve(values.size());
  for (const BFloat16 value : values) {
    codes.push_back(value.bits());
  }
  return codes;
}

inline void require_same_codes(std::span<const BFloat16> actual,
                               std::span<const BFloat16> expected,
                               std::string_view role) {
  if (codes_of(actual) != codes_of(expected)) {
    throw std::runtime_error(std::string(role) +
                             " bf16 codes differ from the expected codes");
  }
}

enum class MatrixLayout : std::uint8_t {
  row_major,
  column_major,
  padded_offset_row_major,
  padded_offset_column_major,
  strided_both_axes,
};

/** Owns physical bf16 storage for one logical row-major matrix placed in one
 * layout class, with padding NaNs in every nonlogical slot. */
class MatrixStorage final {
public:
  MatrixStorage(std::span<const std::uint16_t> logical_codes,
                std::uint64_t rows, std::uint64_t columns, MatrixLayout layout)
      : rows_(rows), columns_(columns), layout_(layout) {
    switch (layout) {
    case MatrixLayout::row_major:
      strides_ = {columns, 1U};
      break;
    case MatrixLayout::column_major:
      strides_ = {1U, rows};
      axes_ = {1U, 0U};
      break;
    case MatrixLayout::padded_offset_row_major:
      strides_ = {columns + 2U, 1U};
      offset_ = 3U;
      break;
    case MatrixLayout::padded_offset_column_major:
      strides_ = {1U, rows + 1U};
      offset_ = 2U;
      axes_ = {1U, 0U};
      break;
    case MatrixLayout::strided_both_axes:
      strides_ = {2U * columns, 2U};
      steps_ = {2U, 2U};
      break;
    }
    const std::uint64_t extent = offset_ + ((rows - 1U) * strides_[0U]) +
                                 ((columns - 1U) * strides_[1U]) + 1U;
    storage_.assign(extent, BFloat16::from_bits(padding_nan_code));
    for (std::uint64_t row = 0U; row < rows; ++row) {
      for (std::uint64_t column = 0U; column < columns; ++column) {
        storage_.at(offset_ + (row * strides_[0U]) + (column * strides_[1U])) =
            BFloat16::from_bits(logical_codes[(row * columns) + column]);
      }
    }
  }

  [[nodiscard]] dtypes::TensorView<BFloat16> view() const {
    const ::kamerton::configuration::TensorShape shape(
        std::array<std::uint64_t, 2U>{rows_, columns_});
    const contracts::NormalizedLayoutTransform transform(axes_, steps_);
    return dtypes::TensorView<BFloat16>::admit(
        storage_, contracts::TensorViewDescriptor(
                      shape, strides_, offset_, storage_.size(),
                      contracts::StorageIdentity::for_owner(storage_), axes_,
                      transform, contracts::ElementDataType::bfloat16));
  }

  [[nodiscard]] MatrixLayout layout() const noexcept { return layout_; }

private:
  std::uint64_t rows_;
  std::uint64_t columns_;
  MatrixLayout layout_;
  std::array<std::uint64_t, 2U> strides_{};
  std::uint64_t offset_ = 0U;
  std::array<std::uint8_t, 2U> axes_{0U, 1U};
  std::array<std::uint64_t, 2U> steps_{1U, 1U};
  std::vector<BFloat16> storage_;
};

} // namespace kamerton::hip::backend::test_support::bf16
