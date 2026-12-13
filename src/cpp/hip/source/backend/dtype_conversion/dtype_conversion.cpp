#include "../hip_device/hip_execution_routes.hpp"

#include "../hip_device/hip_device_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../../kernels/numeric_kernel_internal.hpp"
#include "../hip_device/hip_device_resources.hpp"
#include "../hip_device/hip_device_validation.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "dtype_conversion_kernel.hpp"

namespace kamerton::hip::backend {
namespace {

/** The diagnostic names one element-wise device conversion reports. */
struct DeviceConversionLabels final {
  std::string_view result_role;
  std::string_view status_operation;
  std::string_view launch_operation;
};

/** Stages one source in physical storage order, runs one element-wise
 * conversion launch and downloads its results once the non-finite status is
 * complete; the caller admits the downloaded values. */
template <typename Result, typename Source, typename Launch>
[[nodiscard]] std::vector<Result>
convert_on_device(const dtypes::TensorView<Source> &source,
                  const detail::DeviceContext &device_context,
                  const DeviceConversionLabels &labels, const Launch &launch) {
  const auto &shape = source.descriptor().shape();
  const std::size_t element_count = detail::native_extent(
      shape.checked_element_count(), "dtype-conversion element count");
  const auto source_staging = detail::stage_physical_storage(source);
  std::vector<Result> result =
      kernels::detail::allocate<Result>(shape, labels.result_role);

  detail::DeviceBuffer<typename decltype(source_staging)::value_type>
      source_device(source_staging.size());
  detail::DeviceBuffer<Result> result_device(result.size());
  detail::DeviceBuffer<std::uint32_t> nonfinite_status_device(1U);
  nonfinite_status_device.zero(device_context.stream(),
                               labels.status_operation);
  source_device.upload(source_staging, device_context.stream());
  launch(detail::make_device_tensor_view(source_device.data(),
                                         source.descriptor()),
         static_cast<std::uint64_t>(element_count), result_device.data(),
         nonfinite_status_device.data(), device_context.stream());
  detail::DeviceContext::require_successful_launch(labels.launch_operation);
  result_device.download(result, device_context.stream());
  detail::complete_nonfinite_device_status(nonfinite_status_device,
                                           device_context);
  return result;
}

/** One execution bf16-route conversion: admit, stage, launch, download and
 * admit the codes. The caller names the route. */
template <typename Source, typename Launch>
[[nodiscard]] DeviceBf16DTypeConversionResult convert_to_bf16(
    const dtypes::TensorView<Source> &source,
    const configuration::ExecutionConfiguration &execution_configuration,
    detail::DeviceContext &device_context, std::string_view architecture,
    const Launch &launch) {
  detail::require_bf16_execution_configuration(
      execution_configuration, detail::hip_execution_routes.bf16.provider_id);
  detail::require_device_binding(execution_configuration, architecture);
  const std::vector<std::uint16_t> result_codes =
      convert_on_device<std::uint16_t>(
          source, device_context,
          {
              .result_role = "bf16 dtype-conversion result",
              .status_operation =
                  "hipMemsetAsync execution bf16 dtype-conversion status",
              .launch_operation = "execution bf16 dtype-conversion launch",
          },
          launch);

  return {
      .result = dtypes::OwnedTensor<dtypes::BFloat16>(
          detail::admit_finite_bf16(result_codes), source.descriptor().shape()),
      .source_view_class = source.descriptor().view_class(),
  };
}

} // namespace

DeviceBf16DTypeConversionResult HipDeviceExecutor::dtype_conversion_to_bf16(
    const dtypes::TensorView<float> &source,
    const configuration::ExecutionConfiguration &execution_configuration) {
  DeviceBf16DTypeConversionResult result = convert_to_bf16(
      source, execution_configuration, context(), architecture(),
      detail::launch_device_bf16_dtype_conversion);
  result.route = route_evidence(
      execution_configuration, "hip_dtype_conversion_fp32_to_bf16_rne",
      "direct_logical_traversal_no_reduction_no_floating_atomics",
      KAMERTON_FP_CONTRACT);
  return result;
}

DeviceBf16DTypeConversionResult HipDeviceExecutor::dtype_conversion_to_bf16(
    const dtypes::TensorView<dtypes::BFloat16> &source,
    const configuration::ExecutionConfiguration &execution_configuration) {
  DeviceBf16DTypeConversionResult result =
      convert_to_bf16(source, execution_configuration, context(),
                      architecture(), detail::launch_device_bf16_dtype_copy);
  result.route = route_evidence(
      execution_configuration, "hip_dtype_conversion_bf16_to_bf16",
      "direct_logical_traversal_no_reduction_no_floating_atomics",
      KAMERTON_FP_CONTRACT);
  return result;
}

} // namespace kamerton::hip::backend
