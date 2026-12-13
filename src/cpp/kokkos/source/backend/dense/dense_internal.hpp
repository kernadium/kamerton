#pragma once

#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/kokkos/backend/dense_backward.hpp"
#include "kamerton/kokkos/backend/dense_forward.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend::detail {

/** Execute dense forward (widened GEMM plus bias in FP32, stored once in
 * Element) reusing the session's product workspace. */
template <DeviceComputeElement Element>
[[nodiscard]] BasicDeviceDenseForwardResult<Element>
dense_forward_with_workspace(const BasicDeviceTensorView<Element> &input,
                             const BasicDeviceTensorView<Element> &weight,
                             const BasicDeviceTensorView<Element> &bias,
                             DeviceProductWorkspace &workspace);

template <DeviceComputeElement Element> struct DenseBackwardGradients final {
  DeviceStorage<Element> input_gradient;
  DeviceFloatStorage weight_gradient;
  DeviceFloatStorage bias_gradient;
  ::kamerton::configuration::TensorShape input_gradient_shape;
  ::kamerton::configuration::TensorShape weight_gradient_shape;
  ::kamerton::configuration::TensorShape bias_gradient_shape;
  DeviceRouteEvidence route;
};

/** Execute dense backward (two widened GEMMs plus ascending batch bias sum)
 * reusing the session's product workspace. */
template <DeviceComputeElement Element>
[[nodiscard]] DenseBackwardGradients<Element> dense_backward_with_workspace(
    const BasicDeviceTensorView<Element> &input,
    const BasicDeviceTensorView<Element> &weight,
    const BasicDeviceTensorView<Element> &result_gradient,
    DeviceProductWorkspace &workspace);

} // namespace kamerton::kokkos::backend::detail
