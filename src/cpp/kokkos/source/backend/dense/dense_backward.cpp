#include "kamerton/kokkos/backend/dense_backward.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "../backend_execution_internal.hpp"
#include "../device_storage/rank_two_transpose.hpp"
#include "../matrix_multiplication_internal.hpp"
#include "dense_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: Dense-backward input, weight and result-gradient roles are
// independently shape-validated.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_dense_backward_shapes(
    const BasicDeviceTensorView<Element> &input,
    const BasicDeviceTensorView<Element> &weight,
    const BasicDeviceTensorView<Element> &result_gradient) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  detail::require_rank(input, 2U, "dense-backward input");
  detail::require_rank(weight, 2U, "dense-backward weight");
  detail::require_rank(result_gradient, 2U, "dense-backward result gradient");
  detail::require_projection_backward_dimensions(
      {
          .input = &input.descriptor().shape(),
          .weight = &weight.descriptor().shape(),
          .result_gradient = &result_gradient.descriptor().shape(),
      },
      "dense-backward input, weight, and gradient dimensions differ");
}

constexpr detail::StatusKernelSpec bias_gradient_kernel{
    .kernel_label = "kamerton_device_dense_backward_bias_gradient",
    .completion_labels =
        {
            .launch_error_context =
                "Kokkos dense-backward bias-gradient launch",
            .completion_fence_label =
                "Kamerton ordinary dense-backward completion",
        },
    .validation_operation = "execution Kokkos dense backward",
};

template <DeviceComputeElement Element>
DeviceRouteEvidence dense_backward_route() {
  return detail::library_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_kernels_dense_backward_fp32",
      .bf16_numeric_route =
          "kokkos_kernels_dense_backward_bf16_widened_activation_"
          "fp32_parameter_gradients",
      .reduction_route =
          "library_fp32_summation_in_library_order_and_batch_bias_sum",
  });
}

} // namespace

namespace detail {

template <DeviceComputeElement Element>
DenseBackwardGradients<Element> dense_backward_with_workspace(
    const BasicDeviceTensorView<Element> &input,
    const BasicDeviceTensorView<Element> &weight,
    const BasicDeviceTensorView<Element> &result_gradient,
    DeviceProductWorkspace &workspace) {
  require_dense_backward_shapes(input, weight, result_gradient);

  const auto &input_shape = input.descriptor().shape();
  const auto &weight_shape = weight.descriptor().shape();
  const std::uint64_t batch_size = input_shape.dimension(0U);
  const std::uint64_t output_width = weight_shape.dimension(0U);
  ::kamerton::configuration::TensorShape bias_shape(
      std::array<std::uint64_t, 1U>{output_width});

  // GRAPH-001 backward_equations.affine_output_head:
  //   input_gradient = result_gradient * weight (one store in Element)
  //   weight_gradient = transpose(result_gradient) * input (fp32)
  //   bias_gradient[o] = sum_b result_gradient[b, o] (fp32)
  std::optional<ScopedDeferredStatusPhase> local_phase;
  if (ScopedDeferredStatusPhase::active() == nullptr) {
    local_phase.emplace("kamerton_kokkos_dense_backward_status");
  }
  const auto input_gradient = device_library_matrix_multiplication<Element>(
      result_gradient, weight, workspace);
  const auto transposed_gradient =
      DeviceTensorViewAccess::transpose_rank_two(result_gradient);
  const auto weight_gradient =
      device_library_matrix_multiplication<Element, float>(transposed_gradient,
                                                           input, workspace);

  const DeviceFloatStorage bias_gradient =
      make_checked_device_storage<DeviceFloatStorage>(
          bias_shape, {
                          .extent_role = "dense bias gradient",
                          .allocation_label =
                              "kamerton_kokkos_dense_backward_bias_gradient",
                      });
  const DeviceStatusStorage nonfinite_status =
      resolve_status_storage("kamerton_kokkos_dense_backward_status");
  const auto gradient_view = bind_device_tensor(result_gradient);
  const DeviceExecutionSpace execution_space;
  execute_checked_status_kernel(
      execution_space, nonfinite_status, output_width, bias_gradient_kernel,
      KOKKOS_LAMBDA(const std::uint64_t output_feature) {
        float sum = 0.0F;
        for (std::uint64_t batch_index = 0U; batch_index < batch_size;
             ++batch_index) {
          const float gradient_value = gradient_view.load_matrix(
              {.row = batch_index, .column = output_feature}, nonfinite_status);
          sum = check_arithmetic(sum + gradient_value, nonfinite_status);
        }
        bias_gradient(output_feature) = check_arithmetic(sum, nonfinite_status);
      });
  if (local_phase.has_value()) {
    local_phase->complete_and_validate(
        bias_gradient_kernel.completion_labels,
        bias_gradient_kernel.validation_operation);
  }

  return {
      .input_gradient = input_gradient.result(),
      .weight_gradient = weight_gradient.result(),
      .bias_gradient = bias_gradient,
      .input_gradient_shape = input_gradient.shape(),
      .weight_gradient_shape = weight_gradient.shape(),
      .bias_gradient_shape = std::move(bias_shape),
      .route = dense_backward_route<Element>(),
  };
}

} // namespace detail

template <DeviceComputeElement Element>
BasicDeviceDenseBackwardResult<Element>::BasicDeviceDenseBackwardResult(
    GradientStorage gradients, GradientShapes shapes,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : input_gradient_(std::move(gradients.input)),
      weight_gradient_(std::move(gradients.weight)),
      bias_gradient_(std::move(gradients.bias)),
      input_gradient_shape_(shapes.input),
      weight_gradient_shape_(shapes.weight), bias_gradient_shape_(shapes.bias),
      input_view_class_(source_view_classes.input),
      weight_view_class_(source_view_classes.weight),
      result_gradient_view_class_(source_view_classes.result_gradient),
      route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceDenseBackwardResult<Element>
device_dense_backward(const BasicDeviceTensorView<Element> &input,
                      const BasicDeviceTensorView<Element> &weight,
                      const BasicDeviceTensorView<Element> &result_gradient) {
  require_dense_backward_shapes(input, weight, result_gradient);
  detail::require_library_gemm_bounds(detail::contiguous_library_gemm_extents({
      .rows = result_gradient.descriptor().shape().dimension(0U),
      .shared = result_gradient.descriptor().shape().dimension(1U),
      .columns = weight.descriptor().shape().dimension(1U),
  }));
  detail::require_library_gemm_bounds(detail::contiguous_library_gemm_extents({
      .rows = result_gradient.descriptor().shape().dimension(1U),
      .shared = result_gradient.descriptor().shape().dimension(0U),
      .columns = input.descriptor().shape().dimension(1U),
  }));
  DeviceProductWorkspace workspace({
      .left_elements =
          result_gradient.descriptor().shape().checked_element_count(),
      .right_elements =
          std::max(weight.descriptor().shape().checked_element_count(),
                   input.descriptor().shape().checked_element_count()),
      .product_elements =
          std::max(input.descriptor().shape().checked_element_count(),
                   weight.descriptor().shape().checked_element_count()),
  });
  auto computed = detail::dense_backward_with_workspace(
      input, weight, result_gradient, workspace);
  return BasicDeviceDenseBackwardResult<Element>(
      typename BasicDeviceDenseBackwardResult<Element>::GradientStorage{
          .input = std::move(computed.input_gradient),
          .weight = std::move(computed.weight_gradient),
          .bias = std::move(computed.bias_gradient),
      },
      typename BasicDeviceDenseBackwardResult<Element>::GradientShapes{
          .input = computed.input_gradient_shape,
          .weight = computed.weight_gradient_shape,
          .bias = computed.bias_gradient_shape,
      },
      typename BasicDeviceDenseBackwardResult<Element>::SourceViewClasses{
          .input = input.descriptor().view_class(),
          .weight = weight.descriptor().view_class(),
          .result_gradient = result_gradient.descriptor().view_class(),
      },
      std::move(computed.route));
}

template detail::DenseBackwardGradients<float>
detail::dense_backward_with_workspace(const DeviceTensorView &,
                                      const DeviceTensorView &,
                                      const DeviceTensorView &,
                                      DeviceProductWorkspace &);
template detail::DenseBackwardGradients<DeviceBFloat16>
detail::dense_backward_with_workspace(const DeviceBFloat16TensorView &,
                                      const DeviceBFloat16TensorView &,
                                      const DeviceBFloat16TensorView &,
                                      DeviceProductWorkspace &);
template class BasicDeviceDenseBackwardResult<float>;
template class BasicDeviceDenseBackwardResult<DeviceBFloat16>;
template BasicDeviceDenseBackwardResult<float>
device_dense_backward(const DeviceTensorView &, const DeviceTensorView &,
                      const DeviceTensorView &);
template BasicDeviceDenseBackwardResult<DeviceBFloat16>
device_dense_backward(const DeviceBFloat16TensorView &,
                      const DeviceBFloat16TensorView &,
                      const DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::backend
