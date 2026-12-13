#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "device_tensor_views.hpp"

namespace kamerton::hip::backend::detail {

/** Logical rank-two read for an already-admitted positive-stride matrix.
 * DeviceComputeReadPointer preserves the view's FP32/BF16 storage conversion.
 */
[[nodiscard]] __device__ inline float
matrix_value(DeviceMatrixView view, std::uint64_t row, std::uint64_t column) {
  return view.values[view.offset + (row * view.row_stride) +
                     (column * view.column_stride)];
}

/** Storage position of one canonical row-major logical index in a
 * DeviceTensorView or DeviceBf16TensorView. */
template <typename View>
[[nodiscard]] __device__ inline std::uint64_t
logical_storage_index(std::uint64_t logical_index, const View &view) {
  std::uint64_t storage_index = view.offset;
  for (std::uint32_t remaining = view.rank; remaining > 0U; --remaining) {
    const std::uint32_t axis = remaining - 1U;
    const std::uint64_t coordinate = logical_index % view.dimensions[axis];
    logical_index = logical_index / view.dimensions[axis];
    storage_index = storage_index + (coordinate * view.strides[axis]);
  }
  return storage_index;
}

} // namespace kamerton::hip::backend::detail
