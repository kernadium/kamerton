#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/softmax_cross_entropy_forward.hpp"

namespace kamerton::kokkos::backend::test_support {

[[nodiscard]] inline DeviceUInt32Storage
upload_indices(std::span<const std::uint32_t> values, std::string_view label) {
  return upload_raw<std::uint32_t>(values, label);
}

[[nodiscard]] inline std::vector<std::uint32_t>
download_indices(const DeviceUInt32Storage &storage) {
  return download_raw(storage);
}

template <std::size_t Rank>
[[nodiscard]] contracts::TensorViewDescriptor
index_contiguous_descriptor(const DeviceUInt32Storage &storage,
                            const std::array<std::uint64_t, Rank> &dimensions,
                            contracts::ElementDataType data_type =
                                contracts::ElementDataType::unsigned32) {
  return contiguous_descriptor(storage, dimensions, data_type);
}

[[nodiscard]] inline DeviceUInt32TensorView
index_vector_view(const DeviceUInt32Storage &storage, std::uint64_t length) {
  return DeviceUInt32TensorView(
      storage, index_contiguous_descriptor(
                   storage, std::array<std::uint64_t, 1U>{length}));
}

[[nodiscard]] inline UploadedStorageView<DeviceUInt32Storage,
                                         DeviceUInt32TensorView>
uploaded_index_vector(std::span<const std::uint32_t> values,
                      std::uint64_t length, std::string_view label) {
  return {values, label, upload_indices,
          [&](const auto &owner) { return index_vector_view(owner, length); }};
}

/** Three realizable positive-stride uint32 class-index layouts. */
class DeviceClassIndexLayouts final {
public:
  static constexpr std::uint32_t sentinel_class = 99U;

  DeviceClassIndexLayouts(std::span<const std::uint32_t> logical_values,
                          std::string_view label_prefix)
      : length_(static_cast<std::uint64_t>(logical_values.size())),
        contiguous_(upload_indices(logical_values,
                                   std::string(label_prefix) + "_contiguous")),
        offset_(upload_indices(kamerton::test::offset_storage_values(
                                   logical_values, sentinel_class),
                               std::string(label_prefix) + "_offset")),
        strided_(upload_indices(kamerton::test::strided_storage_values(
                                    logical_values, sentinel_class),
                                std::string(label_prefix) + "_strided")) {}

  [[nodiscard]] const DeviceUInt32Storage &
  storage(contracts::TensorViewClass layout_class) const {
    if (layout_class ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major) {
      return contiguous_;
    }
    if (layout_class == contracts::TensorViewClass::offset_contiguous) {
      return offset_;
    }
    if (layout_class == contracts::TensorViewClass::strided_noncontiguous) {
      return strided_;
    }
    throw std::invalid_argument("Unsupported class-index layout class");
  }

  [[nodiscard]] contracts::TensorViewDescriptor
  descriptor(contracts::TensorViewClass layout_class) const {
    const auto &selected = storage(layout_class);
    return kamerton::test::vector_layout_descriptor(
        length_, static_cast<std::uint64_t>(selected.extent(0)),
        contracts::StorageIdentity::for_owner(selected),
        contracts::ElementDataType::unsigned32, layout_class);
  }

  [[nodiscard]] DeviceUInt32TensorView
  view(contracts::TensorViewClass layout_class) const {
    return DeviceUInt32TensorView(storage(layout_class),
                                  descriptor(layout_class));
  }

  void require_unchanged_sentinels() const {
    CHECK(download_indices(offset_).front() == sentinel_class);
    const auto strided_values = download_indices(strided_);
    for (std::size_t index = 1U; index < strided_values.size(); index += 2U) {
      CAPTURE(index);
      CHECK(strided_values[index] == sentinel_class);
    }
  }

private:
  std::uint64_t length_;
  DeviceUInt32Storage contiguous_;
  DeviceUInt32Storage offset_;
  DeviceUInt32Storage strided_;
};

} // namespace kamerton::kokkos::backend::test_support
