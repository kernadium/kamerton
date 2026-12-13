#include "kamerton/kokkos/backend/residual_forward.hpp"

#include <utility>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element>
BasicDeviceResidualForwardResult<Element>::BasicDeviceResidualForwardResult(
    DeviceStorage<Element> next_residual_stream,
    ::kamerton::configuration::TensorShape next_residual_stream_shape,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : next_residual_stream_(std::move(next_residual_stream)),
      next_residual_stream_shape_(next_residual_stream_shape),
      residual_stream_view_class_(source_view_classes.residual_stream),
      down_projection_view_class_(source_view_classes.down_projection),
      route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceResidualForwardResult<Element>
device_residual_forward(const BasicDeviceTensorView<Element> &residual_stream,
                        const BasicDeviceTensorView<Element> &down_projection) {
  DeviceStorage<Element> next_residual_stream =
      detail::execute_binary_elementwise_forward(
          residual_stream, down_projection,
          {
              .shape_roles =
                  {
                      .first_role = "residual-forward residual stream",
                      .second_role = "residual-forward down projection",
                      .mismatch_message =
                          "residual-forward tensor dimensions must be "
                          "identical",
                  },
              .output_storage =
                  {
                      .extent_role = "residual-forward next residual stream",
                      .allocation_label =
                          "kamerton_kokkos_residual_forward_result",
                  },
              .status_label = "kamerton_kokkos_residual_forward_status",
              .kernel =
                  {
                      .kernel_label = "kamerton_device_residual_forward",
                      .completion_labels =
                          {
                              .launch_error_context =
                                  "Kokkos residual-forward launch",
                              .completion_fence_label =
                                  "Kamerton ordinary residual-forward "
                                  "completion",
                          },
                      .validation_operation =
                          "execution Kokkos residual forward",
                  },
          },
          KOKKOS_LAMBDA(const detail::BinaryElementValues values,
                        const detail::DeviceStatusStorage & /*unused*/) {
            return values.first + values.second;
          });

  return BasicDeviceResidualForwardResult<Element>(
      std::move(next_residual_stream), residual_stream.descriptor().shape(),
      typename BasicDeviceResidualForwardResult<Element>::SourceViewClasses{
          .residual_stream = residual_stream.descriptor().view_class(),
          .down_projection = down_projection.descriptor().view_class(),
      },
      detail::kernel_route_evidence<Element>({
          .fp32_numeric_route = "kokkos_range_policy_residual_forward_fp32",
          .bf16_numeric_route = "kokkos_range_policy_residual_forward_bf16_rne",
          .reduction_route =
              "direct_elementwise_add_no_reduction_no_floating_atomics",
      }));
}

template class BasicDeviceResidualForwardResult<float>;
template class BasicDeviceResidualForwardResult<DeviceBFloat16>;
template BasicDeviceResidualForwardResult<float>
device_residual_forward(const DeviceTensorView &, const DeviceTensorView &);
template BasicDeviceResidualForwardResult<DeviceBFloat16>
device_residual_forward(const DeviceBFloat16TensorView &,
                        const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
