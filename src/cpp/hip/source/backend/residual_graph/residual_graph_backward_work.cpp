#include "residual_graph_backward_internal.hpp"

#include <cstddef>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hip::backend::detail::inline graph_backward_internal {

[[nodiscard]] std::size_t
element_count(const ::kamerton::configuration::TensorShape &shape,
              std::string_view role) {
  return native_element_count(shape, role);
}

void require_gradient_shape(
    const dtypes::TensorView<float> &result_gradient,
    const ::kamerton::configuration::TensorShape &expected_shape) {
  kernels::detail::require_rank(result_gradient.descriptor(), 2U,
                                "graph result gradient");
  if (!kernels::detail::same_shape(result_gradient.descriptor().shape(),
                                   expected_shape)) {
    throw kernels::KernelError(kernels::KernelErrorCode::dimension_mismatch,
                               "graph result-gradient dimensions differ");
  }
}

[[nodiscard]] HostBlockGradients
allocate_host_gradients(const ResidualBlockDimensions &dimensions) {
  const auto shapes = block_parameter_shapes(dimensions);
  return {
      .normalization_scale = std::vector<float>(
          element_count(shapes.scale, "graph scale gradient")),
      .up_projection_weight = std::vector<float>(
          element_count(shapes.expansion, "graph up weight gradient")),
      .gate_projection_weight = std::vector<float>(
          element_count(shapes.expansion, "graph gate weight gradient")),
      .down_projection_weight = std::vector<float>(
          element_count(shapes.contraction, "graph down weight gradient")),
      .scale_shape = shapes.scale,
      .up_weight_shape = shapes.expansion,
      .gate_weight_shape = shapes.expansion,
      .down_weight_shape = shapes.contraction,
  };
}

void require_finite_block_gradients(const HostBlockGradients &gradients) {
  require_finite(std::span<const float>(gradients.normalization_scale));
  require_finite(std::span<const float>(gradients.up_projection_weight));
  require_finite(std::span<const float>(gradients.gate_projection_weight));
  require_finite(std::span<const float>(gradients.down_projection_weight));
}

[[nodiscard]] DeviceResidualBlockGradients
publish_gradients(HostBlockGradients gradients) {
  return {
      .normalization_scale_gradient = dtypes::OwnedTensor<float>(
          std::move(gradients.normalization_scale), gradients.scale_shape),
      .up_projection_weight_gradient = dtypes::OwnedTensor<float>(
          std::move(gradients.up_projection_weight), gradients.up_weight_shape),
      .gate_projection_weight_gradient = dtypes::OwnedTensor<float>(
          std::move(gradients.gate_projection_weight),
          gradients.gate_weight_shape),
      .down_projection_weight_gradient = dtypes::OwnedTensor<float>(
          std::move(gradients.down_projection_weight),
          gradients.down_weight_shape),
  };
}

} // namespace kamerton::hip::backend::detail::inline graph_backward_internal
