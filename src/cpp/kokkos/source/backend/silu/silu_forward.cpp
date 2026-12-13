#include "kamerton/kokkos/backend/silu_forward.hpp"

#include <cstdint>

#include "../backend_execution_internal.hpp"
#include "silu_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

constexpr detail::StatusKernelSpec silu_forward_kernel =
    detail::make_status_phase({
        "kamerton_device_silu_forward",
        "Kokkos SiLU-forward launch",
        "Kamerton execution SiLU-forward completion",
        "execution Kokkos SiLU forward",
    });

} // namespace

template <DeviceComputeElement Element>
BasicDeviceSiluForwardResult<Element>
device_silu_forward(const BasicDeviceTensorView<Element> &gate_projection) {
  const auto &gate_shape = gate_projection.descriptor().shape();
  const std::uint64_t element_count = gate_shape.checked_element_count();
  const DeviceStorage<Element> silu_gate =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          gate_shape, {
                          .extent_role = "SiLU gate output",
                          .allocation_label = "kamerton_kokkos_silu_gate",
                      });
  const detail::DeviceStatusStorage nonfinite_status =
      detail::resolve_status_storage("kamerton_kokkos_silu_forward_status");
  const auto gate_view = detail::bind_device_tensor(gate_projection);
  const DeviceExecutionSpace execution_space;

  detail::execute_checked_status_kernel(
      execution_space, nonfinite_status, element_count, silu_forward_kernel,
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        const float gate_value =
            gate_view.load_linear(logical_index, nonfinite_status);

        // GRAPH-001: silu_gate = gate_projection * sigmoid_gate, rounded once
        // at its store (NUMERICS-001 operation_table.swiglu).
        const float sigmoid =
            detail::device_stable_sigmoid(gate_value, nonfinite_status);
        silu_gate(logical_index) = detail::checked_stored_value<Element>(
            gate_value * sigmoid, nonfinite_status);
      });

  return BasicDeviceSiluForwardResult<Element>(
      {
          .silu_gate = silu_gate,
          .silu_gate_shape = gate_shape,
      },
      gate_projection, "SiLU-forward input cache is missing or consumed",
      detail::kernel_route_evidence<Element>({
          .fp32_numeric_route =
              "kokkos_range_policy_silu_forward_fp32_kokkos_exp",
          .bf16_numeric_route =
              "kokkos_range_policy_silu_forward_bf16_rne_kokkos_"
              "exp",
          .reduction_route =
              "direct_sign_selected_nonpositive_exponential_no_reduction_no_"
              "floating_atomics",
      }),
      detail::BackwardCacheAuthorityKey{});
}

template BasicDeviceSiluForwardResult<float>
device_silu_forward(const DeviceTensorView &);
template BasicDeviceSiluForwardResult<DeviceBFloat16>
device_silu_forward(const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
