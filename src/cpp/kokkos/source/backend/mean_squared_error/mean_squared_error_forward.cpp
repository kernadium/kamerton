#include "kamerton/kokkos/backend/mean_squared_error_forward.hpp"

#include <array>
#include <cstdint>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

template <DeviceComputeElement Element>
void require_matching_shape(const BasicDeviceTensorView<Element> &prediction,
                            const BasicDeviceTensorView<Element> &target) {
  detail::require_same_shape(
      prediction, target, DeviceErrorCode::shape_mismatch,
      "mean-squared-error prediction and target shapes differ");
}

template <DeviceComputeElement Element> struct MseForwardProgram final {
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> prediction;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> target;
  DeviceFloatStorage loss;
  detail::DeviceStatusStorage nonfinite_status;
  std::uint64_t element_count{};
  // GRAPH-001 forward_equations.mean_squared_error, evaluated in fp32 by one
  // device lane in ascending element order (NUMERICS-001
  // operation_table.losses); the loss stays fp32:
  //   loss = sum((prediction - target)^2 over all elements) / element_count
  KOKKOS_INLINE_FUNCTION void operator()(const std::uint64_t /*unused*/) const {
    float squared_error_sum = 0.0F;
    for (std::uint64_t logical_index = 0U; logical_index < element_count;
         ++logical_index) {
      const float prediction_value =
          prediction.load_linear(logical_index, nonfinite_status);
      const float target_value =
          target.load_linear(logical_index, nonfinite_status);
      const float error = detail::check_arithmetic(
          prediction_value - target_value, nonfinite_status);
      const float squared_error =
          detail::check_arithmetic(error * error, nonfinite_status);
      squared_error_sum = detail::check_arithmetic(
          squared_error_sum + squared_error, nonfinite_status);
    }
    loss(0U) = detail::check_arithmetic(squared_error_sum /
                                            static_cast<float>(element_count),
                                        nonfinite_status);
  }
};

template <DeviceComputeElement Element>
DeviceRouteEvidence mse_forward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route =
          "kokkos_range_policy_mean_squared_error_forward_fp32",
      .bf16_numeric_route = "kokkos_range_policy_mean_squared_error_forward_"
                            "bf16_fp32_loss",
      .reduction_route =
          "ascending_full_element_mean_single_device_lane_no_floating_"
          "atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceMeanSquaredErrorForwardResult<Element>
device_mean_squared_error_forward(
    const BasicDeviceTensorView<Element> &prediction,
    const BasicDeviceTensorView<Element> &target) {
  require_matching_shape(prediction, target);

  const auto &input_shape = prediction.descriptor().shape();
  const std::uint64_t element_count = input_shape.checked_element_count();
  static_cast<void>(
      detail::checked_native_extent(input_shape, "mean-squared-error inputs"));
  const DeviceFloatStorage loss("kamerton_kokkos_mean_squared_error_loss", 1U);
  const detail::DeviceStatusStorage nonfinite_status =
      detail::resolve_status_storage(
          "kamerton_kokkos_mean_squared_error_forward_status");
  const DeviceExecutionSpace execution_space;

  detail::execute_checked_status_kernel(
      execution_space, nonfinite_status, 1U,
      {
          .kernel_label = "kamerton_device_mean_squared_error_forward",
          .completion_labels =
              {
                  .launch_error_context =
                      "Kokkos mean-squared-error-forward launch",
                  .completion_fence_label =
                      "Kamerton execution mean-squared-error-forward "
                      "completion",
              },
          .validation_operation = "execution Kokkos mean-squared-error forward",
      },
      MseForwardProgram<Element>{
          .prediction = detail::bind_device_tensor(prediction),
          .target = detail::bind_device_tensor(target),
          .loss = loss,
          .nonfinite_status = nonfinite_status,
          .element_count = element_count,
      });

  const ::kamerton::configuration::TensorShape scalar_shape(
      std::array<std::uint64_t, 0U>{});
  return BasicDeviceMeanSquaredErrorForwardResult<Element>(
      {.loss = loss, .loss_shape = scalar_shape},
      {.prediction = prediction, .target = target},
      "MSE-forward cache is missing or consumed", mse_forward_route<Element>(),
      detail::BackwardCacheAuthorityKey{});
}

template BasicDeviceMeanSquaredErrorForwardResult<float>
device_mean_squared_error_forward(const DeviceTensorView &,
                                  const DeviceTensorView &);
template BasicDeviceMeanSquaredErrorForwardResult<DeviceBFloat16>
device_mean_squared_error_forward(const DeviceBFloat16TensorView &,
                                  const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
