#include "kamerton/kokkos/backend/rms_norm_backward.hpp"

#include <cstdint>
#include <string_view>
#include <utility>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: RMSNorm input, scale and result-gradient roles have independent
// shape guards.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_rms_norm_backward_shapes(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    const BasicDeviceTensorView<Element> &result_gradient,
    const DeviceTensorView &inverse_root_mean_square) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  detail::require_rank(residual_stream, 2U, "RMSNorm-backward residual stream");
  detail::require_rank(normalization_scale, 1U,
                       "RMSNorm-backward normalization scale");
  detail::require_rank(result_gradient, 2U, "RMSNorm-backward result gradient");
  detail::require_rank(inverse_root_mean_square, 1U,
                       "RMSNorm-backward inverse root mean square");

  const auto &residual_shape = residual_stream.descriptor().shape();
  const auto &scale_shape = normalization_scale.descriptor().shape();
  const auto &gradient_shape = result_gradient.descriptor().shape();
  const auto &inverse_shape = inverse_root_mean_square.descriptor().shape();
  if (residual_shape != gradient_shape ||
      residual_shape.dimension(1U) != scale_shape.dimension(0U) ||
      residual_shape.dimension(0U) != inverse_shape.dimension(0U)) {
    throw DeviceError(
        DeviceErrorCode::dimension_mismatch,
        "RMSNorm-backward source, gradient, and cache dimensions differ");
  }
}

// GRAPH-001 backward_equations.rms_norm, evaluated in fp32 (NUMERICS-001
// operation_table.rmsnorm), with r = inverse_root_mean_square, g the result
// gradient and s the normalization scale:
//   projection[b] = sum((g[b,d] * s[d]) * residual_stream[b,d]
//                       over ascending d) / model_width
//   input_gradient[b,d] = (g[b,d] * s[d]) * r[b]
//       - (residual_stream[b,d] * ((r[b] * r[b]) * r[b])) * projection[b]
//   normalization_scale_gradient[d] = sum((g[b,d] * residual_stream[b,d])
//                                         * r[b] over ascending b)
// input_gradient is rounded once at its store; the other results stay fp32.
template <DeviceComputeElement Element> struct RmsNormBackwardProgram final {
  DeviceStorage<Element> input_gradient;
  DeviceFloatStorage normalization_scale_gradient;
  DeviceFloatStorage row_projection;
  detail::DeviceStatusStorage nonfinite_status;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> residual;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> scale;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> gradient;
  detail::DeviceBoundTensor<ConstDeviceFloatStorage> inverse;
  std::uint64_t batch_size{};
  std::uint64_t model_width{};
  std::uint64_t input_gradient_count{};

  KOKKOS_INLINE_FUNCTION void
  project_row(const std::uint64_t batch_index) const {
    float projection_sum = 0.0F;
    for (std::uint64_t model_feature = 0U; model_feature < model_width;
         ++model_feature) {
      const float residual_value = residual.load_matrix(
          {.row = batch_index, .column = model_feature}, nonfinite_status);
      const float scale_value =
          scale.load_vector(model_feature, nonfinite_status);
      const float gradient_value = gradient.load_matrix(
          {.row = batch_index, .column = model_feature}, nonfinite_status);
      const float scaled_gradient = detail::check_arithmetic(
          gradient_value * scale_value, nonfinite_status);
      const float contribution = detail::check_arithmetic(
          scaled_gradient * residual_value, nonfinite_status);
      projection_sum = detail::check_arithmetic(projection_sum + contribution,
                                                nonfinite_status);
    }
    row_projection(batch_index) = detail::check_arithmetic(
        projection_sum / static_cast<float>(model_width), nonfinite_status);
  }

  KOKKOS_INLINE_FUNCTION void
  differentiate_input(const std::uint64_t logical_index) const {
    const detail::DeviceMatrixCoordinate position =
        detail::matrix_coordinate(logical_index, {.columns = model_width});
    const float residual_value =
        residual.load_matrix(position, nonfinite_status);
    const float scale_value =
        scale.load_vector(position.column, nonfinite_status);
    const float gradient_value =
        gradient.load_matrix(position, nonfinite_status);
    const float inverse_value =
        inverse.load_vector(position.row, nonfinite_status);
    const float projection = detail::check_arithmetic(
        row_projection(position.row), nonfinite_status);
    const float inverse_squared = detail::check_arithmetic(
        inverse_value * inverse_value, nonfinite_status);
    const float inverse_cubed = detail::check_arithmetic(
        inverse_squared * inverse_value, nonfinite_status);
    const float scaled_gradient = detail::check_arithmetic(
        gradient_value * scale_value, nonfinite_status);
    const float direct_gradient = detail::check_arithmetic(
        scaled_gradient * inverse_value, nonfinite_status);
    const float inverse_scaled_residual = detail::check_arithmetic(
        residual_value * inverse_cubed, nonfinite_status);
    const float projected_residual = detail::check_arithmetic(
        inverse_scaled_residual * projection, nonfinite_status);
    input_gradient(logical_index) = detail::checked_stored_value<Element>(
        direct_gradient - projected_residual, nonfinite_status);
  }

  KOKKOS_INLINE_FUNCTION void
  differentiate_scale(const std::uint64_t model_feature) const {
    float scale_gradient_sum = 0.0F;
    for (std::uint64_t batch_index = 0U; batch_index < batch_size;
         ++batch_index) {
      const float residual_value = residual.load_matrix(
          {.row = batch_index, .column = model_feature}, nonfinite_status);
      const float gradient_value = gradient.load_matrix(
          {.row = batch_index, .column = model_feature}, nonfinite_status);
      const float inverse_value =
          inverse.load_vector(batch_index, nonfinite_status);
      const float gradient_residual = detail::check_arithmetic(
          gradient_value * residual_value, nonfinite_status);
      const float contribution = detail::check_arithmetic(
          gradient_residual * inverse_value, nonfinite_status);
      scale_gradient_sum = detail::check_arithmetic(
          scale_gradient_sum + contribution, nonfinite_status);
    }
    normalization_scale_gradient(model_feature) =
        detail::check_arithmetic(scale_gradient_sum, nonfinite_status);
  }
};

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: RMSNorm program retains input, scale and result-gradient operator
// order.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
RmsNormBackwardProgram<Element> make_rms_norm_backward_program(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    const BasicDeviceTensorView<Element> &result_gradient,
    const DeviceTensorView &inverse_root_mean_square) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto &residual_shape = residual_stream.descriptor().shape();
  const auto &scale_shape = normalization_scale.descriptor().shape();
  const std::uint64_t batch_size = residual_shape.dimension(0U);
  const std::uint64_t model_width = residual_shape.dimension(1U);
  const std::uint64_t input_gradient_count =
      residual_shape.checked_element_count();

  DeviceStorage<Element> const input_gradient =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          residual_shape,
          {
              .extent_role = "RMSNorm input gradient",
              .allocation_label =
                  "kamerton_kokkos_rms_norm_backward_input_gradient",
          });
  DeviceFloatStorage const normalization_scale_gradient =
      detail::make_checked_device_storage<DeviceFloatStorage>(
          scale_shape,
          {
              .extent_role = "RMSNorm normalization-scale gradient",
              .allocation_label =
                  "kamerton_kokkos_rms_norm_backward_normalization_scale_"
                  "gradient",
          });
  const DeviceFloatStorage row_projection =
      detail::make_checked_device_storage<DeviceFloatStorage>(
          inverse_root_mean_square.descriptor().shape(),
          {
              .extent_role = "RMSNorm backward projection",
              .allocation_label =
                  "kamerton_kokkos_rms_norm_backward_row_projection",
          });
  const detail::DeviceStatusStorage nonfinite_status =
      detail::resolve_status_storage(
          "kamerton_kokkos_rms_norm_backward_status");

  return {
      .input_gradient = input_gradient,
      .normalization_scale_gradient = normalization_scale_gradient,
      .row_projection = row_projection,
      .nonfinite_status = nonfinite_status,
      .residual = detail::bind_device_tensor(residual_stream),
      .scale = detail::bind_device_tensor(normalization_scale),
      .gradient = detail::bind_device_tensor(result_gradient),
      .inverse = detail::bind_device_tensor(inverse_root_mean_square),
      .batch_size = batch_size,
      .model_width = model_width,
      .input_gradient_count = input_gradient_count,
  };
}

template <DeviceComputeElement Element>
DeviceRouteEvidence rms_norm_backward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_rms_norm_backward_fp32",
      .bf16_numeric_route = "kokkos_range_policy_rms_norm_backward_bf16_"
                            "activation_fp32_scale_gradient",
      .reduction_route =
          "ascending_model_width_projection_store_then_batch_scale_"
          "gradient_no_floating_atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceRmsNormBackwardResult<Element>::BasicDeviceRmsNormBackwardResult(
    GradientStorage gradients, GradientShapes shapes,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : gradients_(std::move(gradients)), shapes_(std::move(shapes)),
      source_view_classes_(source_view_classes), route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceRmsNormBackwardResult<Element> device_rms_norm_backward(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    const BasicDeviceTensorView<Element> &result_gradient,
    const DeviceTensorView &inverse_root_mean_square) {
  require_rms_norm_backward_shapes(residual_stream, normalization_scale,
                                   result_gradient, inverse_root_mean_square);

  auto program =
      make_rms_norm_backward_program(residual_stream, normalization_scale,
                                     result_gradient, inverse_root_mean_square);
  const auto &residual_shape = residual_stream.descriptor().shape();
  const auto &scale_shape = normalization_scale.descriptor().shape();
  const DeviceExecutionSpace execution_space;

  detail::reset_status_if_standalone(execution_space, program.nonfinite_status);
  // projection[batch] = ascending_sum((result_gradient *
  // normalization_scale) * residual_stream) / program.model_width.
  detail::launch_status_subphase(
      execution_space, program.batch_size,
      "kamerton_device_rms_norm_backward_projection",
      "Kokkos RMSNorm-backward projection launch",
      KOKKOS_LAMBDA(const std::uint64_t batch_index) {
        program.project_row(batch_index);
      });

  // program.input_gradient = scaled_gradient * inverse - residual_stream *
  // inverse^3
  // * projection, using the exact inverse statistic retained by forward.
  detail::launch_status_subphase(
      execution_space, program.input_gradient_count,
      "kamerton_device_rms_norm_backward_input_gradient",
      "Kokkos RMSNorm-backward input-gradient launch",
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        program.differentiate_input(logical_index);
      });

  // program.normalization_scale_gradient[feature] is an ascending batch
  // reduction of (result_gradient * residual_stream) *
  // inverse_root_mean_square.
  detail::finish_checked_status_phase(
      execution_space, program.nonfinite_status, program.model_width,
      {
          .kernel_label = "kamerton_device_rms_norm_backward_scale_gradient",
          .completion_labels =
              {
                  .launch_error_context =
                      "Kokkos RMSNorm-backward scale-gradient launch",
                  .completion_fence_label =
                      "Kamerton ordinary RMSNorm-backward completion",
              },
          .validation_operation = "execution Kokkos RMSNorm backward",
      },
      KOKKOS_LAMBDA(const std::uint64_t model_feature) {
        program.differentiate_scale(model_feature);
      });

  return BasicDeviceRmsNormBackwardResult<Element>(
      typename BasicDeviceRmsNormBackwardResult<Element>::GradientStorage{
          .input = std::move(program.input_gradient),
          .normalization_scale =
              std::move(program.normalization_scale_gradient),
      },
      typename BasicDeviceRmsNormBackwardResult<Element>::GradientShapes{
          .input = residual_shape,
          .normalization_scale = scale_shape,
      },
      typename BasicDeviceRmsNormBackwardResult<Element>::SourceViewClasses{
          .residual_stream = residual_stream.descriptor().view_class(),
          .normalization_scale = normalization_scale.descriptor().view_class(),
          .result_gradient = result_gradient.descriptor().view_class(),
          .inverse_root_mean_square =
              inverse_root_mean_square.descriptor().view_class(),
      },
      rms_norm_backward_route<Element>());
}

template class BasicDeviceRmsNormBackwardResult<float>;
template class BasicDeviceRmsNormBackwardResult<DeviceBFloat16>;
template BasicDeviceRmsNormBackwardResult<float>
device_rms_norm_backward(const DeviceTensorView &, const DeviceTensorView &,
                         const DeviceTensorView &, const DeviceTensorView &);
template BasicDeviceRmsNormBackwardResult<DeviceBFloat16>
device_rms_norm_backward(const DeviceBFloat16TensorView &,
                         const DeviceBFloat16TensorView &,
                         const DeviceBFloat16TensorView &,
                         const DeviceTensorView &);

} // namespace kamerton::kokkos::backend
