#include "kamerton/kokkos/backend/mean_squared_error_backward.hpp"

#include <cstdint>
#include <utility>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

constexpr detail::BackwardPhaseSpecs mse_backward_phases{
    .preflight = detail::make_status_phase({
        "kamerton_device_mean_squared_error_backward_input_preflight",
        "Kokkos mean-squared-error-backward preflight launch",
        "Kamerton execution mean-squared-error-backward preflight",
        "execution Kokkos mean-squared-error backward input preflight",
    }),
    .differentiate = detail::make_status_phase({
        "kamerton_device_mean_squared_error_backward",
        "Kokkos mean-squared-error-backward launch",
        "Kamerton execution mean-squared-error-backward completion",
        "execution Kokkos mean-squared-error backward",
    }),
};

void require_scalar_loss_gradient(const DeviceTensorView &loss_gradient) {
  if (loss_gradient.descriptor().shape().rank() != 0U) {
    throw DeviceError(DeviceErrorCode::shape_mismatch,
                      "mean-squared-error loss gradient must be scalar");
  }
}

// GRAPH-001 backward_equations.losses.mean_squared_error times the upstream
// loss gradient, evaluated in fp32 (NUMERICS-001 operation_table.losses) and
// rounded once at its store:
//   prediction_gradient = ((2 * (prediction - target)) / element_count)
//                         * loss_gradient
template <DeviceComputeElement Element> struct MseBackwardProgram final {
  DeviceStorage<Element> prediction_gradient;
  detail::DeviceStatusStorage nonfinite_status;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> prediction;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> target;
  detail::DeviceBoundTensor<ConstDeviceFloatStorage> loss_gradient;
  std::uint64_t element_count{};

  KOKKOS_INLINE_FUNCTION void
  preflight(const std::uint64_t logical_index) const {
    static_cast<void>(prediction.load_linear(logical_index, nonfinite_status));
    static_cast<void>(target.load_linear(logical_index, nonfinite_status));
    if (logical_index == 0U) {
      static_cast<void>(
          loss_gradient.load_linear(logical_index, nonfinite_status));
    }
  }

  KOKKOS_INLINE_FUNCTION void
  differentiate(const std::uint64_t logical_index) const {
    const float prediction_value =
        prediction.load_linear(logical_index, nonfinite_status);
    const float target_value =
        target.load_linear(logical_index, nonfinite_status);
    const float upstream = loss_gradient.load_linear(0U, nonfinite_status);
    const float error = detail::check_arithmetic(
        prediction_value - target_value, nonfinite_status);
    const float factor_two_error =
        detail::check_arithmetic(2.0F * error, nonfinite_status);
    const float local_gradient = detail::check_arithmetic(
        factor_two_error / static_cast<float>(element_count), nonfinite_status);
    prediction_gradient(logical_index) = detail::checked_stored_value<Element>(
        local_gradient * upstream, nonfinite_status);
  }
};

template <DeviceComputeElement Element>
DeviceRouteEvidence mse_backward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_mean_squared_"
                            "error_backward_fp32",
      .bf16_numeric_route = "kokkos_range_policy_mean_squared_"
                            "error_backward_bf16_rne_fp32_loss_gradient",
      .reduction_route =
          "direct_factor_two_divide_then_upstream_no_reduction_no_"
          "floating_atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceMeanSquaredErrorBackwardResult<Element>::
    BasicDeviceMeanSquaredErrorBackwardResult(
        DeviceStorage<Element> prediction_gradient,
        ::kamerton::configuration::TensorShape prediction_gradient_shape,
        SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : prediction_gradient_(std::move(prediction_gradient)),
      prediction_gradient_shape_(prediction_gradient_shape),
      source_view_classes_(source_view_classes), route_(std::move(route)) {}

template class BasicDeviceMeanSquaredErrorBackwardResult<float>;
template class BasicDeviceMeanSquaredErrorBackwardResult<DeviceBFloat16>;

template <DeviceComputeElement Element>
BasicDeviceMeanSquaredErrorBackwardResult<Element>
device_mean_squared_error_backward(
    BasicDeviceMeanSquaredErrorForwardResult<Element> &forward_result,
    const DeviceTensorView &loss_gradient) {
  // Structural precedence remains inspectable after the one-use authority is
  // stale because the exact cached descriptors stay privately retained.
  const auto &cached = forward_result.backward_cache().metadata();
  const BasicDeviceTensorView<Element> &prediction = cached.prediction;
  const BasicDeviceTensorView<Element> &target = cached.target;
  require_scalar_loss_gradient(loss_gradient);
  static_cast<void>(forward_result.backward_cache().require());

  const auto allocation = detail::allocate_checked_output_and_status<Element>(
      prediction.descriptor().shape(),
      {
          .extent_role = "mean-squared-error prediction gradient",
          .allocation_label =
              "kamerton_kokkos_mean_squared_error_prediction_gradient",
      },
      "kamerton_kokkos_mean_squared_error_backward_status");
  MseBackwardProgram<Element> program{
      .prediction_gradient = allocation.output,
      .nonfinite_status = allocation.nonfinite_status,
      .prediction = detail::bind_device_tensor(prediction),
      .target = detail::bind_device_tensor(target),
      .loss_gradient = detail::bind_device_tensor(loss_gradient),
      .element_count = allocation.element_count,
  };

  // Input-status refusal is device-only and preserves the exact pair for one
  // corrected retry; consumption commits at arithmetic entry.
  detail::execute_preflight_consume_differentiate(
      program, program.element_count, mse_backward_phases, [&] {
        forward_result.consume_backward_cache(
            detail::BackwardCacheAuthorityKey{});
      });

  using Result = BasicDeviceMeanSquaredErrorBackwardResult<Element>;
  return Result(std::move(program.prediction_gradient),
                prediction.descriptor().shape(),
                typename Result::SourceViewClasses{
                    .prediction = prediction.descriptor().view_class(),
                    .target = target.descriptor().view_class(),
                    .loss_gradient = loss_gradient.descriptor().view_class(),
                },
                mse_backward_route<Element>());
}

template DeviceMeanSquaredErrorBackwardResult
device_mean_squared_error_backward(DeviceMeanSquaredErrorForwardResult &,
                                   const DeviceTensorView &);
template DeviceBFloat16MeanSquaredErrorBackwardResult
device_mean_squared_error_backward(
    DeviceBFloat16MeanSquaredErrorForwardResult &, const DeviceTensorView &);

} // namespace kamerton::kokkos::backend
