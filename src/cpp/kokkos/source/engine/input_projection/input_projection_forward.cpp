#include "input_projection_forward.hpp"

#include <string>
#include <string_view>
#include <utility>

#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../../backend/device_storage/rank_two_transpose.hpp"

namespace kamerton::kokkos::engine::detail {
namespace {

template <backend::DeviceComputeElement Element>
void require_rank_two(const backend::BasicDeviceTensorView<Element> &tensor,
                      std::string_view role) {
  if (tensor.descriptor().shape().rank() != 2U) {
    throw backend::DeviceError(backend::DeviceErrorCode::rank_mismatch,
                               std::string(role) + " must have rank two");
  }
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceMatrixMultiplicationResult<Element>
// Rule: bugprone-easily-swappable-parameters
// Reason: Bias-free projection preserves input then weight, dimensions are
// independently guarded.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
execute_bias_free_projection(
    const backend::BasicDeviceTensorView<Element> &input,
    const backend::BasicDeviceTensorView<Element> &weight,
    backend::DeviceProductWorkspace &workspace) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto transposed_weight =
      backend::detail::DeviceTensorViewAccess::transpose_rank_two(weight);
  return backend::device_library_matrix_multiplication(input, transposed_weight,
                                                       workspace);
}

template <backend::DeviceComputeElement Element>
struct ProjectionOperands final {
  const backend::BasicDeviceTensorView<Element> *input = nullptr;
  const backend::BasicDeviceTensorView<Element> *weight = nullptr;
};

struct ProjectionRoleLabels final {
  std::string_view input;
  std::string_view weight;
};

template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::BasicDeviceMatrixMultiplicationResult<Element>
validate_and_execute_projection(ProjectionOperands<Element> operands,
                                ProjectionRoleLabels roles,
                                backend::DeviceProductWorkspace &workspace) {
  require_rank_two(*operands.input, roles.input);
  require_rank_two(*operands.weight, roles.weight);
  return execute_bias_free_projection(*operands.input, *operands.weight,
                                      workspace);
}

} // namespace

template <backend::DeviceComputeElement Element>
BasicBiasFreeProjectionBackwardResult<Element>::
    BasicBiasFreeProjectionBackwardResult(
        backend::BasicDeviceMatrixMultiplicationResult<Element>
            input_gradient_result,
        backend::DeviceMatrixMultiplicationResult weight_gradient_result)
    : input_gradient_result_(std::move(input_gradient_result)),
      weight_gradient_result_(std::move(weight_gradient_result)) {}

template <backend::DeviceComputeElement Element>
backend::BasicDeviceMatrixMultiplicationResult<Element>
bias_free_projection_forward(
    const backend::BasicDeviceTensorView<Element> &input,
    const backend::BasicDeviceTensorView<Element> &weight,
    backend::DeviceProductWorkspace &workspace) {
  // result[batch,output] = sum_input input[batch,input] *
  // weight[output,input]; GRAPH-001 selects matrix_multiplication.
  return validate_and_execute_projection(
      ProjectionOperands<Element>{.input = &input, .weight = &weight},
      {
          .input = "bias-free projection input",
          .weight = "bias-free projection weight",
      },
      workspace);
}

template <backend::DeviceComputeElement Element>
BasicBiasFreeProjectionBackwardResult<Element> bias_free_projection_backward(
    const backend::BasicDeviceTensorView<Element> &input,
    const backend::BasicDeviceTensorView<Element> &weight,
    const backend::BasicDeviceTensorView<Element> &result_gradient,
    backend::DeviceProductWorkspace &workspace) {
  require_rank_two(input, "bias-free projection backward input");
  require_rank_two(weight, "bias-free projection backward weight");
  require_rank_two(result_gradient,
                   "bias-free projection backward result gradient");
  backend::detail::require_projection_backward_dimensions(
      {
          .input = &input.descriptor().shape(),
          .weight = &weight.descriptor().shape(),
          .result_gradient = &result_gradient.descriptor().shape(),
      },
      "bias-free projection input, weight, and gradient dimensions differ");

  const auto transposed_result_gradient =
      backend::detail::DeviceTensorViewAccess::transpose_rank_two(
          result_gradient);
  // input_gradient = result_gradient * weight; GRAPH-001 requires the
  // matrix_multiplication operator for every trunk gradient GEMM.
  auto input_gradient = backend::device_library_matrix_multiplication(
      result_gradient, weight, workspace);
  // weight_gradient = transpose(result_gradient) * input.
  auto weight_gradient =
      backend::device_library_matrix_multiplication<Element, float>(
          transposed_result_gradient, input, workspace);
  return BasicBiasFreeProjectionBackwardResult<Element>(
      std::move(input_gradient), std::move(weight_gradient));
}

template <backend::DeviceComputeElement Element>
backend::BasicDeviceMatrixMultiplicationResult<Element>
input_projection_forward(const backend::BasicDeviceTensorView<Element> &input,
                         const backend::BasicDeviceTensorView<Element> &weight,
                         backend::DeviceProductWorkspace &workspace) {
  // projected[batch,model] = sum_input input[batch,input] *
  // weight[model,input]; GRAPH-001 selects matrix_multiplication.
  return validate_and_execute_projection(
      ProjectionOperands<Element>{.input = &input, .weight = &weight},
      {.input = "input-projection input", .weight = "input-projection weight"},
      workspace);
}

template class BasicBiasFreeProjectionBackwardResult<float>;
template class BasicBiasFreeProjectionBackwardResult<backend::DeviceBFloat16>;
template backend::BasicDeviceMatrixMultiplicationResult<float>
bias_free_projection_forward(const backend::DeviceTensorView &,
                             const backend::DeviceTensorView &,
                             backend::DeviceProductWorkspace &);
template backend::BasicDeviceMatrixMultiplicationResult<float>
input_projection_forward(const backend::DeviceTensorView &,
                         const backend::DeviceTensorView &,
                         backend::DeviceProductWorkspace &);
template BasicBiasFreeProjectionBackwardResult<float>
bias_free_projection_backward(const backend::DeviceTensorView &,
                              const backend::DeviceTensorView &,
                              const backend::DeviceTensorView &,
                              backend::DeviceProductWorkspace &);
template backend::BasicDeviceMatrixMultiplicationResult<backend::DeviceBFloat16>
bias_free_projection_forward(const backend::DeviceBFloat16TensorView &,
                             const backend::DeviceBFloat16TensorView &,
                             backend::DeviceProductWorkspace &);
template backend::BasicDeviceMatrixMultiplicationResult<backend::DeviceBFloat16>
input_projection_forward(const backend::DeviceBFloat16TensorView &,
                         const backend::DeviceBFloat16TensorView &,
                         backend::DeviceProductWorkspace &);
template BasicBiasFreeProjectionBackwardResult<backend::DeviceBFloat16>
bias_free_projection_backward(const backend::DeviceBFloat16TensorView &,
                              const backend::DeviceBFloat16TensorView &,
                              const backend::DeviceBFloat16TensorView &,
                              backend::DeviceProductWorkspace &);

} // namespace kamerton::kokkos::engine::detail
