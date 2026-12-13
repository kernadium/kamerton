#pragma once

#include <cstdint>

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/backward_cache_authority.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

using DeviceUInt32Storage = Kokkos::View<std::uint32_t *, DeviceMemorySpace>;
using ConstDeviceUInt32Storage =
    Kokkos::View<const std::uint32_t *, DeviceMemorySpace>;

/** A borrowed uint32 device allocation bound to one validated descriptor. */
class DeviceUInt32TensorView final {
public:
  DeviceUInt32TensorView(const DeviceUInt32Storage &storage,
                         contracts::TensorViewDescriptor descriptor);

  [[nodiscard]] const ConstDeviceUInt32Storage &storage() const noexcept {
    return storage_;
  }
  [[nodiscard]] const contracts::TensorViewDescriptor &
  descriptor() const noexcept {
    return descriptor_;
  }

private:
  ConstDeviceUInt32Storage storage_;
  contracts::TensorViewDescriptor descriptor_;
};

template <DeviceComputeElement Element>
struct BasicDeviceSoftmaxCrossEntropyForwardOutputs final {
  DeviceFloatStorage loss;
  DeviceFloatStorage softmax_probability;
  ::kamerton::configuration::TensorShape loss_shape;
  ::kamerton::configuration::TensorShape softmax_probability_shape;
  contracts::TensorViewClass logits_view_class{};
  contracts::TensorViewClass class_index_view_class{};
};

/** Move-only ownership of fresh softmax-loss outputs and probability authority.
 */
template <DeviceComputeElement Element>
using BasicDeviceSoftmaxCrossEntropyForwardResult =
    detail::ForwardResultWithBackwardCache<
        BasicDeviceSoftmaxCrossEntropyForwardOutputs<Element>,
        DeviceFloatStorage>;

using DeviceSoftmaxCrossEntropyForwardResult =
    BasicDeviceSoftmaxCrossEntropyForwardResult<float>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceSoftmaxCrossEntropyForwardResult<Element>
device_softmax_cross_entropy_forward(
    const BasicDeviceTensorView<Element> &logits,
    const DeviceUInt32TensorView &class_index);

} // namespace kamerton::kokkos::backend
