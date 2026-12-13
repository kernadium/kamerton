#include "kamerton/kokkos/backend/dtype_conversion.hpp"

#include <utility>

#include "backend_execution_internal.hpp"
#include "dtype_conversion_internal.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element>
BasicDeviceDTypeConversionResult<Element>::BasicDeviceDTypeConversionResult(
    DeviceStorage<Element> values, ::kamerton::configuration::TensorShape shape,
    contracts::TensorViewClass source_view_class, DeviceRouteEvidence route)
    : values_(std::move(values)), shape_(shape),
      source_view_class_(source_view_class), route_(std::move(route)) {}

template <DeviceComputeElement Target, DeviceComputeElement Source>
BasicDeviceDTypeConversionResult<Target>
device_dtype_conversion(const BasicDeviceTensorView<Source> &source) {
  DeviceStorage<Target> result =
      detail::make_checked_device_storage<DeviceStorage<Target>>(
          source.descriptor().shape(),
          {
              .extent_role = "logical tensor",
              .allocation_label = "kamerton_kokkos_dtype_conversion_result",
          });
  detail::convert_logical_values(
      source, result,
      {
          .status_label = "kamerton_kokkos_dtype_conversion_status",
          .kernel =
              {
                  .kernel_label = "kamerton_device_dtype_conversion",
                  .completion_labels =
                      {
                          .launch_error_context =
                              "Kokkos dtype-conversion launch",
                          .completion_fence_label =
                              "Kamerton ordinary dtype-conversion completion",
                      },
                  .validation_operation = "execution Kokkos dtype conversion",
              },
      });

  return BasicDeviceDTypeConversionResult<Target>(
      std::move(result), source.descriptor().shape(),
      source.descriptor().view_class(),
      detail::kernel_route_evidence({
          .numeric_route = detail::element_pair_route<Target, Source>({
              .fp32_fp32 = "kokkos_range_policy_dtype_conversion_fp32_to_fp32",
              .fp32_bf16 = "kokkos_range_policy_dtype_conversion_bf16_to_fp32",
              .bf16_fp32 =
                  "kokkos_range_policy_dtype_conversion_fp32_to_bf16_rne",
              .bf16_bf16 = "kokkos_range_policy_dtype_conversion_bf16_to_bf16",
          }),
          .reduction_route =
              "direct_logical_traversal_no_reduction_no_floating_atomics",
      }));
}

template class BasicDeviceDTypeConversionResult<float>;
template class BasicDeviceDTypeConversionResult<DeviceBFloat16>;
template BasicDeviceDTypeConversionResult<float>
device_dtype_conversion<float>(const DeviceTensorView &);
template BasicDeviceDTypeConversionResult<DeviceBFloat16>
device_dtype_conversion<DeviceBFloat16>(const DeviceTensorView &);
template BasicDeviceDTypeConversionResult<float>
device_dtype_conversion<float>(const DeviceBFloat16TensorView &);
template BasicDeviceDTypeConversionResult<DeviceBFloat16>
device_dtype_conversion<DeviceBFloat16>(const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
