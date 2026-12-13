#include "kamerton/kokkos/backend/silu_backward.hpp"

#include <cstdint>
#include <utility>

#include "../backend_execution_internal.hpp"
#include "silu_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

constexpr detail::BackwardPhaseSpecs silu_backward_phases{
    .preflight = detail::make_status_phase({
        "kamerton_device_silu_backward_input_preflight",
        "Kokkos SiLU-backward preflight launch",
        "Kamerton execution SiLU-backward preflight",
        "execution Kokkos SiLU backward input preflight",
    }),
    .differentiate = detail::make_status_phase({
        "kamerton_device_silu_backward",
        "Kokkos SiLU-backward launch",
        "Kamerton execution SiLU-backward completion",
        "execution Kokkos SiLU backward",
    }),
};

template <DeviceComputeElement Element> struct SiluBackwardProgram final {
  DeviceStorage<Element> input_gradient;
  detail::DeviceStatusStorage nonfinite_status;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> gate;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> gradient;
  std::uint64_t element_count{};

  KOKKOS_INLINE_FUNCTION void
  preflight(const std::uint64_t logical_index) const {
    static_cast<void>(gate.load_linear(logical_index, nonfinite_status));
    static_cast<void>(gradient.load_linear(logical_index, nonfinite_status));
  }

  KOKKOS_INLINE_FUNCTION void
  differentiate(const std::uint64_t logical_index) const {
    const float gate_value = gate.load_linear(logical_index, nonfinite_status);
    const float gradient_value =
        gradient.load_linear(logical_index, nonfinite_status);
    const float sigmoid =
        detail::device_stable_sigmoid(gate_value, nonfinite_status);
    // GRAPH-001 backward_equations.swiglu silu_derivative, evaluated as
    // sigmoid + ((gate * sigmoid) * (1 - sigmoid)); input_gradient =
    // result_gradient * silu_derivative, rounded once at its store.
    float correction =
        detail::check_arithmetic(gate_value * sigmoid, nonfinite_status);
    const float one_minus_sigmoid =
        detail::check_arithmetic(1.0F - sigmoid, nonfinite_status);
    correction = detail::check_arithmetic(correction * one_minus_sigmoid,
                                          nonfinite_status);
    const float derivative =
        detail::check_arithmetic(sigmoid + correction, nonfinite_status);
    input_gradient(logical_index) = detail::checked_stored_value<Element>(
        gradient_value * derivative, nonfinite_status);
  }
};

template <DeviceComputeElement Element>
DeviceRouteEvidence silu_backward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_silu_backward_fp32_kokkos_exp",
      .bf16_numeric_route = "kokkos_range_policy_silu_backward_bf16_rne_kokkos_"
                            "exp",
      .reduction_route =
          "direct_sign_selected_derivative_no_reduction_no_floating_"
          "atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceSiluBackwardResult<Element>::BasicDeviceSiluBackwardResult(
    DeviceStorage<Element> input_gradient,
    ::kamerton::configuration::TensorShape input_gradient_shape,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : input_gradient_(std::move(input_gradient)),
      input_gradient_shape_(input_gradient_shape),
      gate_projection_view_class_(source_view_classes.gate_projection),
      result_gradient_view_class_(source_view_classes.result_gradient),
      route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceSiluBackwardResult<Element>
device_silu_backward(BasicDeviceSiluForwardResult<Element> &forward_result,
                     const BasicDeviceTensorView<Element> &result_gradient) {
  const BasicDeviceTensorView<Element> &gate_projection =
      forward_result.backward_cache().metadata();
  detail::require_same_shape(gate_projection, result_gradient,
                             DeviceErrorCode::shape_mismatch,
                             "SiLU-backward tensor shapes must be identical");
  static_cast<void>(forward_result.backward_cache().require());

  const auto &gradient_shape = gate_projection.descriptor().shape();
  const auto allocation = detail::allocate_checked_output_and_status<Element>(
      gradient_shape,
      {
          .extent_role = "SiLU input gradient",
          .allocation_label = "kamerton_kokkos_silu_backward_input_gradient",
      },
      "kamerton_kokkos_silu_backward_status");
  SiluBackwardProgram<Element> program{
      .input_gradient = allocation.output,
      .nonfinite_status = allocation.nonfinite_status,
      .gate = detail::bind_device_tensor(gate_projection),
      .gradient = detail::bind_device_tensor(result_gradient),
      .element_count = allocation.element_count,
  };

  // Input validation is a device-only numerical preflight; consumption commits
  // immediately before arithmetic entry.
  detail::execute_preflight_consume_differentiate(
      program, program.element_count, silu_backward_phases, [&] {
        forward_result.consume_backward_cache(
            detail::BackwardCacheAuthorityKey{});
      });

  return BasicDeviceSiluBackwardResult<Element>(
      std::move(program.input_gradient), gradient_shape,
      typename BasicDeviceSiluBackwardResult<Element>::SourceViewClasses{
          .gate_projection = gate_projection.descriptor().view_class(),
          .result_gradient = result_gradient.descriptor().view_class(),
      },
      silu_backward_route<Element>());
}

template class BasicDeviceSiluBackwardResult<float>;
template class BasicDeviceSiluBackwardResult<DeviceBFloat16>;
template BasicDeviceSiluBackwardResult<float>
device_silu_backward(DeviceSiluForwardResult &, const DeviceTensorView &);
template BasicDeviceSiluBackwardResult<DeviceBFloat16>
device_silu_backward(BasicDeviceSiluForwardResult<DeviceBFloat16> &,
                     const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
