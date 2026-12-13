#include "residual_swiglu_block_forward.hpp"

#include <memory>
#include <utility>

#include "../../backend/activation_cache_access.hpp"
#include "../activation_cache/activation_cache_internal.hpp"
#include "../graph/graph_tensor_view.hpp"
#include "../input_projection/input_projection_forward.hpp"

namespace kamerton::kokkos::engine::detail {
template <backend::DeviceComputeElement Element>
BasicResidualSwiGluBlockForwardResult<Element>::OperationResults::
    // Rule: bugprone-easily-swappable-parameters
    // Reason: Constructor arguments follow the declared residual,
    // normalization, up and gate fields.
    // Owner: CPP Kokkos
    // NOLINTBEGIN(bugprone-easily-swappable-parameters)
    OperationResults(
        const backend::BasicDeviceTensorView<Element> &residual_stream,
        const backend::BasicDeviceTensorView<Element> &normalization_scale,
        const backend::BasicDeviceTensorView<Element> &up_projection_weight,
        const backend::BasicDeviceTensorView<Element> &gate_projection_weight,
        const backend::BasicDeviceTensorView<Element> &down_projection_weight,
        double rms_epsilon, backend::DeviceProductWorkspace &workspace)
    : normalization(backend::device_rms_norm_forward(
          // NOLINTEND(bugprone-easily-swappable-parameters)
          residual_stream, normalization_scale, rms_epsilon)),
      up_projection(bias_free_projection_forward(
          canonical_view(normalization.normalized(),
                         normalization.normalized_shape()),
          up_projection_weight, workspace)),
      gate_projection(bias_free_projection_forward(
          canonical_view(normalization.normalized(),
                         normalization.normalized_shape()),
          gate_projection_weight, workspace)),
      gated_activation(backend::device_swiglu_forward(
          canonical_view(up_projection.result(), up_projection.shape()),
          canonical_view(gate_projection.result(), gate_projection.shape()))),
      down_projection(bias_free_projection_forward(
          canonical_view(gated_activation.outputs().gated_activation,
                         gated_activation.outputs().gated_activation_shape),
          down_projection_weight, workspace)),
      residual(backend::device_residual_forward(
          residual_stream,
          canonical_view(down_projection.result(), down_projection.shape()))) {}

template <backend::DeviceComputeElement Element>
BasicResidualSwiGluBlockForwardResult<Element>::
    BasicResidualSwiGluBlockForwardResult(
        std::unique_ptr<OperationResults> operation_results)
    : operation_results_(std::move(operation_results)) {}

template <backend::DeviceComputeElement Element>
BasicResidualSwiGluBlockForwardResult<Element>::OperationResults::
    // Rule: bugprone-easily-swappable-parameters
    // Reason: Constructor arguments follow the declared residual,
    // normalization, up and gate fields.
    // Owner: CPP Kokkos
    // NOLINTBEGIN(bugprone-easily-swappable-parameters)
    OperationResults(
        backend::BasicDeviceRmsNormForwardResult<Element> normalization_value,
        backend::BasicDeviceMatrixMultiplicationResult<Element> up_value,
        backend::BasicDeviceMatrixMultiplicationResult<Element> gate_value,
        backend::DeviceStorage<Element> gated_value,
        backend::BasicDeviceMatrixMultiplicationResult<Element> down_value,
        backend::BasicDeviceResidualForwardResult<Element> residual_value,
        const backend::DeviceRouteEvidence &route)
    : normalization(std::move(normalization_value)),
      // NOLINTEND(bugprone-easily-swappable-parameters)
      up_projection(std::move(up_value)),
      gate_projection(std::move(gate_value)),
      gated_activation(backend::detail::ActivationCacheAccess::swiglu(
          std::move(gated_value), up_projection.shape(),
          canonical_view(up_projection.result(), up_projection.shape()),
          canonical_view(gate_projection.result(), gate_projection.shape()),
          route)),
      down_projection(std::move(down_value)),
      residual(std::move(residual_value)) {}

template <backend::DeviceComputeElement Element>
BasicResidualSwiGluBlockForwardResult<Element> ActivationCacheBuilder::block(
    backend::BasicDeviceRmsNormForwardResult<Element> normalization,
    backend::BasicDeviceMatrixMultiplicationResult<Element> up,
    backend::BasicDeviceMatrixMultiplicationResult<Element> gate,
    backend::DeviceStorage<Element> gated,
    backend::BasicDeviceMatrixMultiplicationResult<Element> down,
    backend::BasicDeviceResidualForwardResult<Element> residual,
    const backend::DeviceRouteEvidence &route) {
  return BasicResidualSwiGluBlockForwardResult<Element>(
      std::make_unique<typename BasicResidualSwiGluBlockForwardResult<
          Element>::OperationResults>(
          std::move(normalization), std::move(up), std::move(gate),
          std::move(gated), std::move(down), std::move(residual), route));
}

template <backend::DeviceComputeElement Element>
BasicResidualSwiGluBlockForwardResult<Element> residual_swiglu_block_forward(
    const backend::BasicDeviceTensorView<Element> &residual_stream,
    const backend::BasicDeviceTensorView<Element> &normalization_scale,
    const backend::BasicDeviceTensorView<Element> &up_projection_weight,
    const backend::BasicDeviceTensorView<Element> &gate_projection_weight,
    const backend::BasicDeviceTensorView<Element> &down_projection_weight,
    double rms_epsilon, backend::DeviceProductWorkspace &workspace) {
  // GRAPH-001: Pre-RMSNorm, independent up/gate projections, SiLU(gate),
  // up * SiLU(gate), down projection, then exactly one residual addition.
  return BasicResidualSwiGluBlockForwardResult<Element>(
      std::make_unique<typename BasicResidualSwiGluBlockForwardResult<
          Element>::OperationResults>(
          residual_stream, normalization_scale, up_projection_weight,
          gate_projection_weight, down_projection_weight, rms_epsilon,
          workspace));
}

template class BasicResidualSwiGluBlockForwardResult<float>;
template class BasicResidualSwiGluBlockForwardResult<backend::DeviceBFloat16>;
template BasicResidualSwiGluBlockForwardResult<float>
residual_swiglu_block_forward(const backend::DeviceTensorView &,
                              const backend::DeviceTensorView &,
                              const backend::DeviceTensorView &,
                              const backend::DeviceTensorView &,
                              const backend::DeviceTensorView &, double,
                              backend::DeviceProductWorkspace &);
template BasicResidualSwiGluBlockForwardResult<float>
ActivationCacheBuilder::block(
    backend::BasicDeviceRmsNormForwardResult<float>,
    backend::BasicDeviceMatrixMultiplicationResult<float>,
    backend::BasicDeviceMatrixMultiplicationResult<float>,
    backend::DeviceStorage<float>,
    backend::BasicDeviceMatrixMultiplicationResult<float>,
    backend::BasicDeviceResidualForwardResult<float>,
    const backend::DeviceRouteEvidence &);
template BasicResidualSwiGluBlockForwardResult<backend::DeviceBFloat16>
residual_swiglu_block_forward(const backend::DeviceBFloat16TensorView &,
                              const backend::DeviceBFloat16TensorView &,
                              const backend::DeviceBFloat16TensorView &,
                              const backend::DeviceBFloat16TensorView &,
                              const backend::DeviceBFloat16TensorView &, double,
                              backend::DeviceProductWorkspace &);
template BasicResidualSwiGluBlockForwardResult<backend::DeviceBFloat16>
ActivationCacheBuilder::block(
    backend::BasicDeviceRmsNormForwardResult<backend::DeviceBFloat16>,
    backend::BasicDeviceMatrixMultiplicationResult<backend::DeviceBFloat16>,
    backend::BasicDeviceMatrixMultiplicationResult<backend::DeviceBFloat16>,
    backend::DeviceStorage<backend::DeviceBFloat16>,
    backend::BasicDeviceMatrixMultiplicationResult<backend::DeviceBFloat16>,
    backend::BasicDeviceResidualForwardResult<backend::DeviceBFloat16>,
    const backend::DeviceRouteEvidence &);

} // namespace kamerton::kokkos::engine::detail
