#include "final_normalization_forward.hpp"

namespace kamerton::kokkos::engine::detail {

template <backend::DeviceComputeElement Element>
backend::BasicDeviceRmsNormForwardResult<Element> final_normalization_forward(
    const backend::BasicDeviceTensorView<Element> &residual_stream,
    const backend::BasicDeviceTensorView<Element> &normalization_scale,
    double rms_epsilon) {
  // GRAPH-001 places one gain-only RMSNorm after the final residual block.
  return backend::device_rms_norm_forward(residual_stream, normalization_scale,
                                          rms_epsilon);
}

template backend::BasicDeviceRmsNormForwardResult<float>
final_normalization_forward(const backend::DeviceTensorView &,
                            const backend::DeviceTensorView &, double);
template backend::BasicDeviceRmsNormForwardResult<backend::DeviceBFloat16>
final_normalization_forward(const backend::DeviceBFloat16TensorView &,
                            const backend::DeviceBFloat16TensorView &, double);

} // namespace kamerton::kokkos::engine::detail
