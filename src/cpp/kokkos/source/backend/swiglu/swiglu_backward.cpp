#include "kamerton/kokkos/backend/swiglu_backward.hpp"

#include <cstdint>
#include <utility>

#include "../backend_execution_internal.hpp"
#include "../silu/silu_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

constexpr detail::BackwardPhaseSpecs swiglu_backward_phases{
    .preflight = detail::make_status_phase({
        "kamerton_device_swiglu_backward_input_preflight",
        "Kokkos SwiGLU-backward preflight launch",
        "Kamerton ordinary SwiGLU-backward preflight",
        "execution Kokkos SwiGLU backward input preflight",
    }),
    .differentiate = detail::make_status_phase({
        "kamerton_device_swiglu_backward",
        "Kokkos SwiGLU-backward launch",
        "Kamerton ordinary SwiGLU-backward completion",
        "execution Kokkos SwiGLU backward",
    }),
};

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: Up/gate and result-gradient views have explicit shape-role guards.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_swiglu_backward_shapes(
    const BasicDeviceTensorView<Element> &up_projection,
    const BasicDeviceTensorView<Element> &gate_projection,
    const BasicDeviceTensorView<Element> &result_gradient) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  detail::require_rank(up_projection, 2U, "SwiGLU-backward up projection");
  detail::require_rank(gate_projection, 2U,
                       "SwiGLU-backward raw gate projection");
  detail::require_rank(result_gradient, 2U, "SwiGLU-backward result gradient");
  const auto &up_shape = up_projection.descriptor().shape();
  if (up_shape != gate_projection.descriptor().shape() ||
      up_shape != result_gradient.descriptor().shape()) {
    throw DeviceError(DeviceErrorCode::dimension_mismatch,
                      "SwiGLU-backward tensor dimensions must be identical");
  }
}

template <DeviceComputeElement Element> struct SwiGluBackwardProgram final {
  DeviceStorage<Element> up_projection_gradient;
  DeviceStorage<Element> gate_projection_gradient;
  detail::DeviceStatusStorage nonfinite_status;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> up;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> gate;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> gradient;
  std::uint64_t element_count{};

  KOKKOS_INLINE_FUNCTION void
  preflight(const std::uint64_t logical_index) const {
    static_cast<void>(up.load_linear(logical_index, nonfinite_status));
    static_cast<void>(gate.load_linear(logical_index, nonfinite_status));
    static_cast<void>(gradient.load_linear(logical_index, nonfinite_status));
  }

  KOKKOS_INLINE_FUNCTION void
  differentiate(const std::uint64_t logical_index) const {
    const float up_value = up.load_linear(logical_index, nonfinite_status);
    const float gate_value = gate.load_linear(logical_index, nonfinite_status);
    const float gradient_value =
        gradient.load_linear(logical_index, nonfinite_status);
    // GRAPH-001 backward_equations.swiglu, evaluated as
    //   silu_derivative = sigmoid + gate * (sigmoid * (1 - sigmoid))
    //   up_gradient = gated_gradient * (gate * sigmoid)
    //   gate_gradient = (gated_gradient * up_projection) * silu_derivative
    // with each gradient rounded once at its store.
    const float sigmoid =
        detail::device_stable_sigmoid(gate_value, nonfinite_status);
    const float silu_value =
        detail::check_arithmetic(gate_value * sigmoid, nonfinite_status);
    const float sigmoid_product = sigmoid * (1.0F - sigmoid);
    const float derivative = detail::check_arithmetic(
        sigmoid + (gate_value * sigmoid_product), nonfinite_status);
    up_projection_gradient(logical_index) =
        detail::checked_stored_value<Element>(gradient_value * silu_value,
                                              nonfinite_status);
    const float upstream_product =
        detail::check_arithmetic(gradient_value * up_value, nonfinite_status);
    gate_projection_gradient(logical_index) =
        detail::checked_stored_value<Element>(upstream_product * derivative,
                                              nonfinite_status);
  }
};

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: SwiGLU program retains up, gate and result-gradient roles from the
// admitted operator.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
SwiGluBackwardProgram<Element> make_swiglu_backward_program(
    const BasicDeviceTensorView<Element> &up_projection,
    const BasicDeviceTensorView<Element> &gate_projection,
    const BasicDeviceTensorView<Element> &result_gradient) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto &gradient_shape = up_projection.descriptor().shape();
  const std::uint64_t element_count = gradient_shape.checked_element_count();
  DeviceStorage<Element> const up_projection_gradient =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          gradient_shape,
          {
              .extent_role = "SwiGLU backward gradient",
              .allocation_label =
                  "kamerton_kokkos_swiglu_backward_up_projection_gradient",
          });
  DeviceStorage<Element> const gate_projection_gradient =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          gradient_shape,
          {
              .extent_role = "SwiGLU backward gradient",
              .allocation_label =
                  "kamerton_kokkos_swiglu_backward_gate_projection_gradient",
          });
  const detail::DeviceStatusStorage nonfinite_status =
      detail::resolve_status_storage("kamerton_kokkos_swiglu_backward_status");

  return {
      .up_projection_gradient = up_projection_gradient,
      .gate_projection_gradient = gate_projection_gradient,
      .nonfinite_status = nonfinite_status,
      .up = detail::bind_device_tensor(up_projection),
      .gate = detail::bind_device_tensor(gate_projection),
      .gradient = detail::bind_device_tensor(result_gradient),
      .element_count = element_count,
  };
}

template <DeviceComputeElement Element>
DeviceRouteEvidence swiglu_backward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_swiglu_backward_fp32",
      .bf16_numeric_route = "kokkos_range_policy_swiglu_backward_bf16_rne",
      .reduction_route =
          "direct_two_branch_products_no_reduction_no_floating_atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceSwiGluBackwardResult<Element>::BasicDeviceSwiGluBackwardResult(
    GradientStorage gradients, GradientShapes shapes,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : up_projection_gradient_(std::move(gradients.up_projection)),
      gate_projection_gradient_(std::move(gradients.gate_projection)),
      up_projection_gradient_shape_(shapes.up_projection),
      gate_projection_gradient_shape_(shapes.gate_projection),
      up_projection_view_class_(source_view_classes.up_projection),
      gate_projection_view_class_(source_view_classes.gate_projection),
      result_gradient_view_class_(source_view_classes.result_gradient),
      route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceSwiGluBackwardResult<Element>
device_swiglu_backward(BasicDeviceSwiGluForwardResult<Element> &forward_result,
                       const BasicDeviceTensorView<Element> &result_gradient) {
  // The exact descriptors remain available for the ARCH-001 rank/dimension
  // precedence even after their paired one-use authority becomes stale.
  const auto &cached = forward_result.backward_cache().metadata();
  const BasicDeviceTensorView<Element> &up_projection = cached.up_projection;
  const BasicDeviceTensorView<Element> &gate_projection =
      cached.gate_projection;
  require_swiglu_backward_shapes(up_projection, gate_projection,
                                 result_gradient);
  static_cast<void>(forward_result.backward_cache().require());

  const auto &gradient_shape = up_projection.descriptor().shape();
  auto program = make_swiglu_backward_program<Element>(
      up_projection, gate_projection, result_gradient);

  // Refusal during device-only input preflight leaves the cache pair available
  // for one corrected retry; consumption commits immediately before arithmetic.
  detail::execute_preflight_consume_differentiate(
      program, program.element_count, swiglu_backward_phases, [&] {
        forward_result.consume_backward_cache(
            detail::BackwardCacheAuthorityKey{});
      });

  using Result = BasicDeviceSwiGluBackwardResult<Element>;
  return Result(
      typename Result::GradientStorage{
          .up_projection = std::move(program.up_projection_gradient),
          .gate_projection = std::move(program.gate_projection_gradient),
      },
      typename Result::GradientShapes{
          .up_projection = gradient_shape,
          .gate_projection = gradient_shape,
      },
      typename Result::SourceViewClasses{
          .up_projection = up_projection.descriptor().view_class(),
          .gate_projection = gate_projection.descriptor().view_class(),
          .result_gradient = result_gradient.descriptor().view_class(),
      },
      swiglu_backward_route<Element>());
}

template class BasicDeviceSwiGluBackwardResult<float>;
template class BasicDeviceSwiGluBackwardResult<DeviceBFloat16>;
template DeviceSwiGluBackwardResult
device_swiglu_backward(DeviceSwiGluForwardResult &, const DeviceTensorView &);
template DeviceBFloat16SwiGluBackwardResult
device_swiglu_backward(DeviceBFloat16SwiGluForwardResult &,
                       const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
