#include "kamerton/kokkos/backend/rms_norm_forward.hpp"

#include <Kokkos_MathematicalFunctions.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <utility>

#include "../backend_execution_internal.hpp"

namespace kamerton::kokkos::backend {
namespace {

template <DeviceComputeElement Element>
void require_rms_norm_shapes(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale) {
  detail::require_rank(residual_stream, 2U, "RMSNorm residual stream");
  detail::require_rank(normalization_scale, 1U, "RMSNorm normalization scale");
  if (residual_stream.descriptor().shape().dimension(1U) !=
      normalization_scale.descriptor().shape().dimension(0U)) {
    throw DeviceError(
        DeviceErrorCode::dimension_mismatch,
        "RMSNorm scale width differs from the residual-stream width");
  }
}

float require_compute_epsilon(double rms_epsilon) {
  const float compute_epsilon = static_cast<float>(rms_epsilon);
  if (!std::isfinite(rms_epsilon) || rms_epsilon <= 0.0 ||
      !std::isfinite(compute_epsilon) || compute_epsilon <= 0.0F) {
    throw DeviceError(
        DeviceErrorCode::invalid_epsilon,
        "RMSNorm epsilon must be finite, positive, and representable in fp32");
  }
  return compute_epsilon;
}

// GRAPH-001 forward_equations.shared, evaluated in fp32 (NUMERICS-001
// operation_table.rmsnorm) in ascending model_feature order:
//   mean_square[b] = sum(residual_stream[b,d]^2) / model_width
//   inverse_root_mean_square[b] = 1 / sqrt(mean_square[b] + rms_epsilon)
//   normalized[b,d] = (residual_stream[b,d] * inverse_root_mean_square[b])
//                     * normalization_scale[d]
// Both statistics stay fp32; normalized is rounded once at its store.
template <DeviceComputeElement Element> struct RmsNormForwardProgram final {
  DeviceStorage<Element> normalized;
  DeviceFloatStorage mean_square;
  DeviceFloatStorage inverse_root_mean_square;
  detail::DeviceStatusStorage nonfinite_status;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> residual;
  detail::DeviceBoundTensor<ConstDeviceStorage<Element>> scale;
  std::uint64_t batch_size{};
  std::uint64_t model_width{};
  std::uint64_t normalized_count{};
  float compute_epsilon{};

  KOKKOS_INLINE_FUNCTION void
  compute_statistics(const std::uint64_t batch_index) const {
    float square_sum = 0.0F;
    for (std::uint64_t model_feature = 0U; model_feature < model_width;
         ++model_feature) {
      const float residual_value = residual.load_matrix(
          {.row = batch_index, .column = model_feature}, nonfinite_status);
      const float square = detail::check_arithmetic(
          residual_value * residual_value, nonfinite_status);
      square_sum =
          detail::check_arithmetic(square_sum + square, nonfinite_status);
    }
    const float row_mean_square = detail::check_arithmetic(
        square_sum / static_cast<float>(model_width), nonfinite_status);
    const float root_argument = detail::check_arithmetic(
        row_mean_square + compute_epsilon, nonfinite_status);
    const float root =
        detail::check_arithmetic(Kokkos::sqrt(root_argument), nonfinite_status);
    const float row_inverse_root_mean_square =
        detail::check_arithmetic(1.0F / root, nonfinite_status);
    mean_square(batch_index) = row_mean_square;
    inverse_root_mean_square(batch_index) = row_inverse_root_mean_square;
  }

  KOKKOS_INLINE_FUNCTION void
  normalize(const std::uint64_t logical_index) const {
    const detail::DeviceMatrixCoordinate position =
        detail::matrix_coordinate(logical_index, {.columns = model_width});
    const float residual_value =
        residual.load_matrix(position, nonfinite_status);
    const float scale_value =
        scale.load_vector(position.column, nonfinite_status);
    const float row_inverse_root_mean_square = detail::check_arithmetic(
        inverse_root_mean_square(position.row), nonfinite_status);
    const float unit_normalized = detail::check_arithmetic(
        residual_value * row_inverse_root_mean_square, nonfinite_status);
    const float normalized_value = unit_normalized * scale_value;
    normalized(logical_index) = detail::checked_stored_value<Element>(
        normalized_value, nonfinite_status);
  }
};

template <DeviceComputeElement Element> struct RmsNormForwardResources final {
  RmsNormForwardProgram<Element> program;
  ::kamerton::configuration::TensorShape statistic_shape;
};

template <DeviceComputeElement Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: RMSNorm input and scale retain their independently shape-admitted
// roles.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
RmsNormForwardResources<Element> make_rms_norm_forward_program(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    float compute_epsilon) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto &residual_shape = residual_stream.descriptor().shape();
  const std::uint64_t batch_size = residual_shape.dimension(0U);
  const std::uint64_t model_width = residual_shape.dimension(1U);
  ::kamerton::configuration::TensorShape statistic_shape(
      std::array<std::uint64_t, 1U>{batch_size});
  const std::uint64_t normalized_count = residual_shape.checked_element_count();

  DeviceStorage<Element> const normalized =
      detail::make_checked_device_storage<DeviceStorage<Element>>(
          residual_shape,
          {
              .extent_role = "RMSNorm normalized output",
              .allocation_label = "kamerton_kokkos_rms_norm_normalized",
          });
  DeviceFloatStorage const mean_square =
      detail::make_checked_device_storage<DeviceFloatStorage>(
          statistic_shape,
          {
              .extent_role = "RMSNorm statistic output",
              .allocation_label = "kamerton_kokkos_rms_norm_mean_square",
          });
  DeviceFloatStorage const inverse_root_mean_square =
      detail::make_checked_device_storage<DeviceFloatStorage>(
          statistic_shape,
          {
              .extent_role = "RMSNorm statistic output",
              .allocation_label =
                  "kamerton_kokkos_rms_norm_inverse_root_mean_square",
          });
  const detail::DeviceStatusStorage nonfinite_status =
      detail::resolve_status_storage("kamerton_kokkos_rms_norm_forward_status");

  return {
      .program =
          {
              .normalized = normalized,
              .mean_square = mean_square,
              .inverse_root_mean_square = inverse_root_mean_square,
              .nonfinite_status = nonfinite_status,
              .residual = detail::bind_device_tensor(residual_stream),
              .scale = detail::bind_device_tensor(normalization_scale),
              .batch_size = batch_size,
              .model_width = model_width,
              .normalized_count = normalized_count,
              .compute_epsilon = compute_epsilon,
          },
      .statistic_shape = std::move(statistic_shape),
  };
}

template <DeviceComputeElement Element>
DeviceRouteEvidence rms_norm_forward_route() {
  return detail::kernel_route_evidence<Element>({
      .fp32_numeric_route = "kokkos_range_policy_rms_norm_forward_fp32",
      .bf16_numeric_route =
          "kokkos_range_policy_rms_norm_forward_bf16_rne_fp32_"
          "statistics",
      .reduction_route =
          "ascending_model_width_statistics_store_then_normalization_no_"
          "floating_atomics",
  });
}

} // namespace

template <DeviceComputeElement Element>
BasicDeviceRmsNormForwardResult<Element>::BasicDeviceRmsNormForwardResult(
    OutputStorage outputs, OutputShapes shapes,
    SourceViewClasses source_view_classes, DeviceRouteEvidence route)
    : outputs_(std::move(outputs)), shapes_(std::move(shapes)),
      source_view_classes_(source_view_classes), route_(std::move(route)) {}

template <DeviceComputeElement Element>
BasicDeviceRmsNormForwardResult<Element> device_rms_norm_forward(
    const BasicDeviceTensorView<Element> &residual_stream,
    const BasicDeviceTensorView<Element> &normalization_scale,
    double rms_epsilon) {
  require_rms_norm_shapes(residual_stream, normalization_scale);
  const float compute_epsilon = require_compute_epsilon(rms_epsilon);

  auto resources = make_rms_norm_forward_program(
      residual_stream, normalization_scale, compute_epsilon);
  auto &program = resources.program;
  const auto &residual_shape = residual_stream.descriptor().shape();
  const DeviceExecutionSpace execution_space;

  detail::reset_status_if_standalone(execution_space, program.nonfinite_status);
  // RMSNorm contract: program.mean_square is the ascending fp32 sum of
  // residual^2 divided by program.model_width, and
  // program.inverse_root_mean_square is 1/sqrt(program.mean_square +
  // rms_epsilon).
  detail::launch_status_subphase(
      execution_space, program.batch_size,
      "kamerton_device_rms_norm_forward_statistics",
      "Kokkos RMSNorm statistics launch",
      KOKKOS_LAMBDA(const std::uint64_t batch_index) {
        program.compute_statistics(batch_index);
      });

  // program.normalized = (residual_stream * program.inverse_root_mean_square) *
  // normalization_scale, with the retained inverse read after its device store.
  detail::finish_checked_status_phase(
      execution_space, program.nonfinite_status, program.normalized_count,
      {
          .kernel_label = "kamerton_device_rms_norm_forward_normalization",
          .completion_labels =
              {
                  .launch_error_context = "Kokkos RMSNorm normalization launch",
                  .completion_fence_label =
                      "Kamerton ordinary RMSNorm-forward completion",
              },
          .validation_operation = "execution Kokkos RMSNorm forward",
      },
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        program.normalize(logical_index);
      });

  return BasicDeviceRmsNormForwardResult<Element>(
      typename BasicDeviceRmsNormForwardResult<Element>::OutputStorage{
          .normalized = std::move(program.normalized),
          .mean_square = std::move(program.mean_square),
          .inverse_root_mean_square =
              std::move(program.inverse_root_mean_square),
      },
      typename BasicDeviceRmsNormForwardResult<Element>::OutputShapes{
          .normalized = residual_shape,
          .mean_square = resources.statistic_shape,
          .inverse_root_mean_square = resources.statistic_shape,
      },
      typename BasicDeviceRmsNormForwardResult<Element>::SourceViewClasses{
          .residual_stream = residual_stream.descriptor().view_class(),
          .normalization_scale = normalization_scale.descriptor().view_class(),
      },
      rms_norm_forward_route<Element>());
}

template class BasicDeviceRmsNormForwardResult<float>;
template class BasicDeviceRmsNormForwardResult<DeviceBFloat16>;
template BasicDeviceRmsNormForwardResult<float>
device_rms_norm_forward(const DeviceTensorView &, const DeviceTensorView &,
                        double);
template BasicDeviceRmsNormForwardResult<DeviceBFloat16>
device_rms_norm_forward(const DeviceBFloat16TensorView &,
                        const DeviceBFloat16TensorView &, double);

} // namespace kamerton::kokkos::backend
