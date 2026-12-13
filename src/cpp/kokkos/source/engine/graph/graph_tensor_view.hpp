#pragma once

#include <cstdint>
#include <type_traits>

#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::engine::detail {

template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceTensorView<Element>
canonical_view(const backend::DeviceStorage<Element> &storage,
               const ::kamerton::configuration::TensorShape &shape) {
  constexpr auto dtype = std::is_same_v<Element, float>
                             ? contracts::ElementDataType::binary32
                             : contracts::ElementDataType::bfloat16;
  return backend::BasicDeviceTensorView<Element>(
      storage, contracts::TensorViewDescriptor::contiguous(
                   shape, static_cast<std::uint64_t>(storage.extent(0)),
                   contracts::StorageIdentity::for_owner(storage), dtype));
}

} // namespace kamerton::kokkos::engine::detail
