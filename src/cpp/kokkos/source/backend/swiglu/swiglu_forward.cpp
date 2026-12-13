#include "kamerton/kokkos/backend/swiglu_forward.hpp"

#include "../backend_execution_internal.hpp"
#include "../silu/silu_internal.hpp"

namespace kamerton::kokkos::backend {

template <DeviceComputeElement Element>
BasicDeviceSwiGluForwardResult<Element>
device_swiglu_forward(const BasicDeviceTensorView<Element> &up_projection,
                      const BasicDeviceTensorView<Element> &gate_projection) {
  const DeviceStorage<Element> gated_activation =
      detail::execute_binary_elementwise_forward(
          up_projection, gate_projection,
          {
              .shape_roles =
                  {
                      .first_role = "SwiGLU up projection",
                      .second_role = "SwiGLU raw gate projection",
                      .mismatch_message =
                          "SwiGLU projection dimensions must be identical",
                  },
              .output_storage =
                  {
                      .extent_role = "SwiGLU gated activation",
                      .allocation_label =
                          "kamerton_kokkos_swiglu_gated_activation",
                  },
              .status_label = "kamerton_kokkos_swiglu_forward_status",
              .kernel =
                  {
                      .kernel_label = "kamerton_device_swiglu_forward",
                      .completion_labels =
                          {
                              .launch_error_context =
                                  "Kokkos SwiGLU-forward launch",
                              .completion_fence_label =
                                  "Kamerton ordinary SwiGLU-forward completion",
                          },
                      .validation_operation = "execution Kokkos SwiGLU forward",
                  },
          },
          KOKKOS_LAMBDA(const detail::BinaryElementValues values,
                        const detail::DeviceStatusStorage &nonfinite_status) {
            const float sigmoid =
                detail::device_stable_sigmoid(values.second, nonfinite_status);
            // GRAPH-001: silu_gate = gate_projection * sigmoid_gate and
            // gated_activation = up_projection * silu_gate; only
            // gated_activation is rounded at its store (NUMERICS-001
            // operation_table.swiglu).
            const float silu_value = detail::check_arithmetic(
                values.second * sigmoid, nonfinite_status);
            return values.first * silu_value;
          });

  return BasicDeviceSwiGluForwardResult<Element>(
      {
          .gated_activation = gated_activation,
          .gated_activation_shape = up_projection.descriptor().shape(),
      },
      {
          .up_projection = up_projection,
          .gate_projection = gate_projection,
      },
      detail::swiglu_backward_cache_refusal,
      detail::kernel_route_evidence<Element>({
          .fp32_numeric_route = "kokkos_range_policy_swiglu_forward_fp32",
          .bf16_numeric_route = "kokkos_range_policy_swiglu_forward_bf16_rne",
          .reduction_route =
              "direct_elementwise_product_no_reduction_no_floating_atomics",
      }),
      detail::BackwardCacheAuthorityKey{});
}

template BasicDeviceSwiGluForwardResult<float>
device_swiglu_forward(const DeviceTensorView &, const DeviceTensorView &);
template BasicDeviceSwiGluForwardResult<DeviceBFloat16>
device_swiglu_forward(const DeviceBFloat16TensorView &,
                      const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
