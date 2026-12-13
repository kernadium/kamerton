#pragma once

#include <array>
#include <cstdint>

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend::detail {

[[nodiscard]] inline std::array<std::uint8_t, 2U> rank_two_axis_order(
    const std::array<std::uint64_t, 2U> &strides_elements) noexcept {
  if (strides_elements[0U] >= strides_elements[1U]) {
    return {0U, 1U};
  }
  return {1U, 0U};
}

/** Zero-copy logical transpose of a rank-2 device tensor view. */
struct DeviceTensorViewAccess final {
  template <DeviceComputeElement Element>
  [[nodiscard]] static BasicDeviceTensorView<Element>
  transpose_rank_two(const BasicDeviceTensorView<Element> &source) {
    const auto &descriptor = source.descriptor_;
    const std::array<std::uint64_t, 2U> dimensions{
        descriptor.shape().dimension(1U),
        descriptor.shape().dimension(0U),
    };
    const std::array<std::uint64_t, 2U> strides_elements{
        descriptor.strides_elements()[1U],
        descriptor.strides_elements()[0U],
    };
    const auto axis_order = rank_two_axis_order(strides_elements);
    const std::array<std::uint8_t, 2U> source_axes{
        descriptor.transform().source_axes()[1U],
        descriptor.transform().source_axes()[0U],
    };
    const std::array<std::uint64_t, 2U> step_elements{
        descriptor.transform().step_elements()[1U],
        descriptor.transform().step_elements()[0U],
    };

    BasicDeviceTensorView<Element> transposed(source);
    transposed.descriptor_ = contracts::TensorViewDescriptor(
        ::kamerton::configuration::TensorShape(dimensions), strides_elements,
        descriptor.storage_offset_elements(),
        descriptor.storage_extent_elements(), descriptor.storage_identity(),
        axis_order,
        contracts::NormalizedLayoutTransform(source_axes, step_elements),
        descriptor.element_data_type());
    return transposed;
  }
};

} // namespace kamerton::kokkos::backend::detail
