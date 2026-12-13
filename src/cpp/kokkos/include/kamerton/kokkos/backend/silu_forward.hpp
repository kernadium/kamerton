#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/kokkos/backend/backward_cache_authority.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element>
struct BasicDeviceSiluForwardOutputs final {
  DeviceStorage<Element> silu_gate;
  ::kamerton::configuration::TensorShape silu_gate_shape;
};

/** Move-only ownership of a fresh SiLU gate and its exact backward cache. */
template <DeviceComputeElement Element>
using BasicDeviceSiluForwardResult = detail::ForwardResultWithBackwardCache<
    BasicDeviceSiluForwardOutputs<Element>, BasicDeviceTensorView<Element>>;

using DeviceSiluForwardResult = BasicDeviceSiluForwardResult<float>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceSiluForwardResult<Element>
device_silu_forward(const BasicDeviceTensorView<Element> &gate_projection);

} // namespace kamerton::kokkos::backend
