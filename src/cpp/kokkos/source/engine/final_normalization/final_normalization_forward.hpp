#pragma once

#include "kamerton/kokkos/backend/rms_norm_forward.hpp"

namespace kamerton::kokkos::engine::detail {

/** Execute the private graph's final gain-only RMSNorm. */
template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceRmsNormForwardResult<Element>
final_normalization_forward(
    const backend::BasicDeviceTensorView<Element> &residual_stream,
    const backend::BasicDeviceTensorView<Element> &normalization_scale,
    double rms_epsilon);

} // namespace kamerton::kokkos::engine::detail
