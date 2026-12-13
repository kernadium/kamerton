#pragma once

#include <memory>
#include <type_traits>

#include "../graph/graph_tensor_view.hpp"
#include "kamerton/kokkos/backend/dtype_conversion.hpp"

namespace kamerton::kokkos::engine::detail {

/** FP32 source operands are borrowed; BF16 operands receive one real RNE store.
 */
template <backend::DeviceComputeElement Element>
[[nodiscard]] std::unique_ptr<backend::DeviceStorage<Element>>
compute_storage(const backend::DeviceTensorView &source) {
  if constexpr (std::is_same_v<Element, float>) {
    return nullptr;
  } else {
    const auto converted = backend::device_dtype_conversion<Element>(source);
    return std::make_unique<backend::DeviceStorage<Element>>(
        converted.values());
  }
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceTensorView<Element>
compute_view(const backend::DeviceTensorView &source,
             const std::unique_ptr<backend::DeviceStorage<Element>> &storage) {
  if constexpr (std::is_same_v<Element, float>) {
    return source;
  } else {
    return canonical_view(*storage, source.descriptor().shape());
  }
}

} // namespace kamerton::kokkos::engine::detail
