#pragma once

#include <array>
#include <cstdint>

#include "device_compute_pointer.hpp"
#include "kamerton/configuration/tensor_shape.hpp"

namespace kamerton::hip::backend::detail {

/** Non-owning device matrix borrow with a caller-bound lifetime. */
struct DeviceMatrixView final {
  DeviceComputeReadPointer values;
  std::uint64_t offset = 0U;
  std::uint64_t row_stride = 0U;
  std::uint64_t column_stride = 0U;
};

[[nodiscard]] constexpr DeviceMatrixView
transpose_device_matrix_view(DeviceMatrixView view) noexcept {
  return {
      .values = view.values,
      .offset = view.offset,
      .row_stride = view.column_stride,
      .column_stride = view.row_stride,
  };
}

/** Non-owning device vector borrow with a caller-bound lifetime. */
struct DeviceVectorView final {
  DeviceComputeReadPointer values;
  std::uint64_t offset = 0U;
  std::uint64_t stride = 0U;
};

/** Non-owning uint32 device vector borrow with a caller-bound lifetime. */
struct DeviceUInt32VectorView final {
  const std::uint32_t *values;
  std::uint64_t offset;
  std::uint64_t stride;
};

/** Non-owning rank-zero through rank-eight device tensor borrow. */
struct DeviceTensorView final {
  DeviceComputeReadPointer values;
  std::uint64_t offset = 0U;
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      dimensions{};
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      strides{};
  std::uint8_t rank = 0U;
};

/** Non-owning rank-zero through rank-eight device bf16 tensor borrow (raw
 * bf16 codes). */
struct DeviceBf16TensorView final {
  const std::uint16_t *codes;
  std::uint64_t offset;
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      dimensions;
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      strides;
  std::uint8_t rank;
};

} // namespace kamerton::hip::backend::detail
