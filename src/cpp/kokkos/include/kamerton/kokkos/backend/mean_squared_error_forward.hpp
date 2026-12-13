#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/kokkos/backend/backward_cache_authority.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {

struct DeviceMeanSquaredErrorForwardOutputs final {
  DeviceFloatStorage loss;
  ::kamerton::configuration::TensorShape loss_shape;
};

template <DeviceComputeElement Element>
struct MeanSquaredErrorBackwardCache final {
  BasicDeviceTensorView<Element> prediction;
  BasicDeviceTensorView<Element> target;
};

/** Move-only ownership of a fresh scalar MSE loss and its exact reverse cache.
 */
template <DeviceComputeElement Element>
using BasicDeviceMeanSquaredErrorForwardResult =
    detail::ForwardResultWithBackwardCache<
        DeviceMeanSquaredErrorForwardOutputs,
        MeanSquaredErrorBackwardCache<Element>>;

template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceMeanSquaredErrorForwardResult<Element>
device_mean_squared_error_forward(
    const BasicDeviceTensorView<Element> &prediction,
    const BasicDeviceTensorView<Element> &target);

using DeviceMeanSquaredErrorForwardResult =
    BasicDeviceMeanSquaredErrorForwardResult<float>;
using DeviceBFloat16MeanSquaredErrorForwardResult =
    BasicDeviceMeanSquaredErrorForwardResult<DeviceBFloat16>;

} // namespace kamerton::kokkos::backend
