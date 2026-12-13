#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/kokkos/backend/backward_cache_authority.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element>
struct BasicDeviceSwiGluForwardOutputs final {
  DeviceStorage<Element> gated_activation;
  ::kamerton::configuration::TensorShape gated_activation_shape;
};

template <DeviceComputeElement Element> struct SwiGluBackwardCache final {
  BasicDeviceTensorView<Element> up_projection;
  BasicDeviceTensorView<Element> gate_projection;
};

/** Move-only ownership of a fresh SwiGLU activation and both exact caches. */
template <DeviceComputeElement Element>
using BasicDeviceSwiGluForwardResult = detail::ForwardResultWithBackwardCache<
    BasicDeviceSwiGluForwardOutputs<Element>, SwiGluBackwardCache<Element>>;

using DeviceSwiGluForwardResult = BasicDeviceSwiGluForwardResult<float>;
using DeviceBFloat16SwiGluForwardResult =
    BasicDeviceSwiGluForwardResult<DeviceBFloat16>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceSwiGluForwardResult<Element>
device_swiglu_forward(const BasicDeviceTensorView<Element> &up_projection,
                      const BasicDeviceTensorView<Element> &gate_projection);

} // namespace kamerton::kokkos::backend
