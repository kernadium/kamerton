#include "kamerton/kokkos/backend/dense_forward.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "../activation_cache_access.hpp"
#include "../backend_execution_internal.hpp"
#include "../device_storage/rank_two_transpose.hpp"
#include "../matrix_multiplication_internal.hpp"
#include "../projection_execution.hpp"
#include "dense_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: Dense input, weight and bias roles each have distinct rank and
// dimension guards.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_dense_shapes(const BasicDeviceTensorView<Element> &input,
                          const BasicDeviceTensorView<Element> &weight,
                          const BasicDeviceTensorView<Element> &bias) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  detail::require_rank(input, 2U, "dense input");
  detail::require_rank(weight, 2U, "dense weight");
  detail::require_rank(bias, 1U, "dense bias");

  const auto &input_shape = input.descriptor().shape();
  const auto &weight_shape = weight.descriptor().shape();
  const auto &bias_shape = bias.descriptor().shape();
  if (input_shape.dimension(1U) != weight_shape.dimension(1U) ||
      bias_shape.dimension(0U) != weight_shape.dimension(0U)) {
    throw DeviceError(
        DeviceErrorCode::dimension_mismatch,
        "dense input, [output,input] weight, and bias dimensions differ");
  }
}

template <DeviceComputeElement Element>
DeviceRouteEvidence dense_forward_route() {
  return detail::library_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_kernels_dense_forward_fp32",
      .bf16_numeric_route = "kokkos_kernels_dense_forward_bf16_widened_rne",
      .reduction_route = "library_fp32_summation_in_library_order_then_bias",
  });
}

using ResultShape = ::kamerton::configuration::TensorShape;

} // namespace

template <DeviceComputeElement Element>
BasicDeviceDenseForwardResult<Element>::BasicDeviceDenseForwardResult(
    DeviceStorage<Element> values, ResultShape shape,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : values_(std::move(values)), shape_(shape),
      input_view_class_(source_view_classes.input),
      weight_view_class_(source_view_classes.weight),
      bias_view_class_(source_view_classes.bias), route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceDenseForwardResult<Element>
device_dense_forward(const BasicDeviceTensorView<Element> &input,
                     const BasicDeviceTensorView<Element> &weight,
                     const BasicDeviceTensorView<Element> &bias) {
  require_dense_shapes(input, weight, bias);
  const auto &input_shape = input.descriptor().shape();
  const auto &weight_shape = weight.descriptor().shape();
  detail::require_library_gemm_bounds(detail::contiguous_library_gemm_extents({
      .rows = input_shape.dimension(0U),
      .shared = input_shape.dimension(1U),
      .columns = weight_shape.dimension(0U),
  }));
  const ::kamerton::configuration::TensorShape result_shape(
      std::array<std::uint64_t, 2U>{
          input_shape.dimension(0U),
          weight_shape.dimension(0U),
      });
  DeviceProductWorkspace workspace({
      .left_elements = input_shape.checked_element_count(),
      .right_elements = weight_shape.checked_element_count(),
      .product_elements = result_shape.checked_element_count(),
  });
  return detail::dense_forward_with_workspace(input, weight, bias, workspace);
}

namespace detail {

template <DeviceComputeElement Element>
BasicDeviceDenseForwardResult<Element>
dense_forward_with_workspace(const BasicDeviceTensorView<Element> &input,
                             const BasicDeviceTensorView<Element> &weight,
                             const BasicDeviceTensorView<Element> &bias,
                             DeviceProductWorkspace &workspace) {
  require_dense_shapes(input, weight, bias);

  // GRAPH-001 biased projection, rounded once at its store: widened FP32
  // KokkosBlas::gemm product plus bias in FP32, then one store in Element.
  std::optional<ScopedDeferredStatusPhase> local_phase;
  if (ScopedDeferredStatusPhase::active() == nullptr) {
    local_phase.emplace("kamerton_kokkos_dense_forward_status");
  }
  const auto transposed_weight =
      DeviceTensorViewAccess::transpose_rank_two(weight);
  const ProductDimensions dimensions =
      execute_widened_library_gemm(input, transposed_weight, workspace);
  const ::kamerton::configuration::TensorShape &result_shape =
      dimensions.result_shape;
  const std::uint64_t output_width = dimensions.columns;
  const std::uint64_t result_count = result_shape.checked_element_count();
  DeviceStorage<Element> result =
      make_checked_device_storage<DeviceStorage<Element>>(
          result_shape,
          {
              .extent_role = "dense result",
              .allocation_label = "kamerton_kokkos_dense_forward_result",
          });
  const DeviceStatusStorage nonfinite_status =
      resolve_status_storage("kamerton_kokkos_dense_forward_status");
  const auto product_storage = workspace.buffers().product;
  const auto bias_view = bind_device_tensor(bias);
  const DeviceExecutionSpace execution_space;
  constexpr StatusKernelSpec bias_store_kernel{
      .kernel_label = "kamerton_device_dense_forward_bias_store",
      .completion_labels =
          {
              .launch_error_context =
                  "Kokkos dense-forward bias-and-store launch",
              .completion_fence_label =
                  "Kamerton ordinary dense-forward completion",
          },
      .validation_operation = "execution Kokkos dense forward",
  };

  execute_checked_status_kernel(
      execution_space, nonfinite_status, result_count, bias_store_kernel,
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        const std::uint64_t output_feature = logical_index % output_width;
        const float sum =
            check_arithmetic(product_storage(logical_index), nonfinite_status);
        const float bias_value =
            bias_view.load_vector(output_feature, nonfinite_status);
        result(logical_index) =
            checked_stored_value<Element>(sum + bias_value, nonfinite_status);
      });
  if (local_phase.has_value()) {
    local_phase->complete_and_validate(bias_store_kernel.completion_labels,
                                       bias_store_kernel.validation_operation);
  }
  ProjectionExecutionWitness::completed(input.descriptor().storage_identity());

  return ActivationCacheAccess::dense_forward(
      std::move(result), result_shape, input.descriptor().view_class(),
      weight.descriptor().view_class(), bias.descriptor().view_class(),
      dense_forward_route<Element>());
}

template BasicDeviceDenseForwardResult<float>
dense_forward_with_workspace(const DeviceTensorView &, const DeviceTensorView &,
                             const DeviceTensorView &,
                             DeviceProductWorkspace &);
template BasicDeviceDenseForwardResult<DeviceBFloat16>
dense_forward_with_workspace(const DeviceBFloat16TensorView &,
                             const DeviceBFloat16TensorView &,
                             const DeviceBFloat16TensorView &,
                             DeviceProductWorkspace &);

} // namespace detail

template class BasicDeviceDenseForwardResult<float>;
template class BasicDeviceDenseForwardResult<DeviceBFloat16>;
template BasicDeviceDenseForwardResult<float>
device_dense_forward(const DeviceTensorView &, const DeviceTensorView &,
                     const DeviceTensorView &);
template BasicDeviceDenseForwardResult<DeviceBFloat16>
device_dense_forward(const DeviceBFloat16TensorView &,
                     const DeviceBFloat16TensorView &,
                     const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
