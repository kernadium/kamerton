#include "kamerton/kokkos/backend/residual_backward.hpp"

#include <cstdint>
#include <utility>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend {
template <DeviceComputeElement Element>
BasicDeviceResidualBackwardResult<Element>::BasicDeviceResidualBackwardResult(
    GradientStorage gradients, GradientShapes shapes,
    contracts::TensorViewClass result_gradient_view_class,
    DeviceRouteEvidence route)
    : residual_stream_gradient_(std::move(gradients.residual_stream)),
      down_projection_gradient_(std::move(gradients.down_projection)),
      residual_stream_gradient_shape_(shapes.residual_stream),
      down_projection_gradient_shape_(shapes.down_projection),
      result_gradient_view_class_(result_gradient_view_class),
      route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceResidualBackwardResult<Element> device_residual_backward(
    const BasicDeviceTensorView<Element> &result_gradient) {
  detail::require_rank(result_gradient, 2U,
                       "residual-backward result-gradient");

  const auto &gradient_shape = result_gradient.descriptor().shape();
  const std::uint64_t element_count = gradient_shape.checked_element_count();
  DeviceStorage<Element> residual_stream_gradient =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          gradient_shape,
          {
              .extent_role = "residual-backward output gradients",
              .allocation_label =
                  "kamerton_kokkos_residual_backward_residual_stream_gradient",
          });
  DeviceStorage<Element> down_projection_gradient =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          gradient_shape,
          {
              .extent_role = "residual-backward output gradients",
              .allocation_label =
                  "kamerton_kokkos_residual_backward_down_projection_gradient",
          });
  const detail::DeviceStatusStorage nonfinite_status =
      detail::resolve_status_storage(
          "kamerton_kokkos_residual_backward_status");
  const auto gradient_view = detail::bind_device_tensor(result_gradient);
  const DeviceExecutionSpace execution_space;

  detail::execute_checked_status_kernel(
      execution_space, nonfinite_status, element_count,
      {
          .kernel_label = "kamerton_device_residual_backward",
          .completion_labels =
              {
                  .launch_error_context = "Kokkos residual-backward launch",
                  .completion_fence_label =
                      "Kamerton ordinary residual-backward completion",
              },
          .validation_operation = "execution Kokkos residual backward",
      },
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        const Element stored_gradient = gradient_view.raw_linear(logical_index);
        detail::check_input(detail::compute_value(stored_gradient),
                            nonfinite_status);
        residual_stream_gradient(logical_index) = stored_gradient;
        down_projection_gradient(logical_index) = stored_gradient;
      });

  return BasicDeviceResidualBackwardResult<Element>(
      typename BasicDeviceResidualBackwardResult<Element>::GradientStorage{
          .residual_stream = std::move(residual_stream_gradient),
          .down_projection = std::move(down_projection_gradient),
      },
      typename BasicDeviceResidualBackwardResult<Element>::GradientShapes{
          .residual_stream = gradient_shape,
          .down_projection = gradient_shape,
      },
      result_gradient.descriptor().view_class(),
      detail::kernel_route_evidence<Element>({
          .fp32_numeric_route = "kokkos_range_policy_residual_backward_fp32",
          .bf16_numeric_route = "kokkos_range_policy_residual_backward_bf16",
          .reduction_route =
              "direct_two_output_copy_no_reduction_no_floating_atomics",
      }));
}

template class BasicDeviceResidualBackwardResult<float>;
template class BasicDeviceResidualBackwardResult<DeviceBFloat16>;
template BasicDeviceResidualBackwardResult<float>
device_residual_backward(const DeviceTensorView &);
template BasicDeviceResidualBackwardResult<DeviceBFloat16>
device_residual_backward(const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
